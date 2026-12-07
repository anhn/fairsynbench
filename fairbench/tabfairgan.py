"""Compact re-implementation of TabFairGAN (Rajabi & Garibay, 2022).

Phase I : WGAN-GP on one-hot / quantile-normalised tabular data.
Phase II: continue training the generator with an extra demographic-parity
          penalty on the generated label.

Extension used here (documented in the paper text): the original penalty
contrasts one protected vs one privileged group. For intersectional groups we
use the soft rate of y=1 in every intersectional group of the *generated*
batch and penalise max_g rate_g - min_g rate_g. With a single binary
sensitive attribute this reduces to the original formulation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import QuantileTransformer


class _Transformer:
    def __init__(self, df: pd.DataFrame, cat_cols: list):
        self.cols = list(df.columns)
        self.cat_cols = [c for c in self.cols if c in cat_cols]
        self.num_cols = [c for c in self.cols if c not in cat_cols]
        self.qt = None
        if self.num_cols:
            self.qt = QuantileTransformer(output_distribution="normal",
                                          n_quantiles=min(1000, len(df)), random_state=0)
            self.qt.fit(df[self.num_cols].astype(float).values)
        self.cats = {c: sorted(df[c].astype(str).unique().tolist()) for c in self.cat_cols}
        # layout: numeric block first, then each categorical block
        self.blocks = []
        pos = len(self.num_cols)
        for c in self.cat_cols:
            k = len(self.cats[c])
            self.blocks.append((c, pos, pos + k))
            pos += k
        self.dim = pos
        self.num_dtypes = {c: df[c].dtype for c in self.num_cols}

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.num_cols:
            parts.append(self.qt.transform(df[self.num_cols].astype(float).values) / 3.0)
        for c, a, b in self.blocks:
            oh = np.zeros((len(df), b - a), dtype=np.float32)
            idx = df[c].astype(str).map({v: i for i, v in enumerate(self.cats[c])}).values
            oh[np.arange(len(df)), idx] = 1
            parts.append(oh)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def inverse(self, x: np.ndarray) -> pd.DataFrame:
        out = {}
        n = len(self.num_cols)
        if n:
            vals = self.qt.inverse_transform(np.clip(x[:, :n] * 3.0, -5.2, 5.2))
            for i, c in enumerate(self.num_cols):
                v = vals[:, i]
                if np.issubdtype(self.num_dtypes[c], np.integer):
                    v = np.round(v).astype(int)
                out[c] = v
        for c, a, b in self.blocks:
            out[c] = np.array(self.cats[c])[x[:, a:b].argmax(1)]
        return pd.DataFrame(out)[self.cols]


class _Gen(nn.Module):
    def __init__(self, zdim, dim, blocks, n_num, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zdim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, dim))
        self.blocks, self.n_num = blocks, n_num

    def forward(self, z, tau=0.2, hard=False):
        h = self.net(z)
        parts = [torch.tanh(h[:, : self.n_num]) * 1.7] if self.n_num else []
        for _, a, b in self.blocks:
            parts.append(nn.functional.gumbel_softmax(h[:, a:b], tau=tau, hard=hard))
        return torch.cat(parts, 1)


class _Critic(nn.Module):
    def __init__(self, dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)


class TabFairGAN:
    def __init__(self, cat_cols, epochs=200, fair_epochs=0, lamda=0.5, batch_size=256,
                 sensitive=None, target="y", device="cpu", seed=0):
        self.cat_cols = list(cat_cols)
        self.epochs, self.fair_epochs, self.lamda = epochs, fair_epochs, lamda
        self.bs, self.sensitive, self.target = batch_size, sensitive or [], target
        self.device, self.seed = device, seed
        self.fairness_note = ""

    def fit(self, df: pd.DataFrame):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        cats = list(dict.fromkeys(self.cat_cols + [self.target]))
        self.tf = _Transformer(df, cats)
        X = torch.tensor(self.tf.transform(df), device=self.device)
        self.zdim = 128
        n_num = len(self.tf.num_cols)
        self.G = _Gen(self.zdim, self.tf.dim, self.tf.blocks, n_num).to(self.device)
        D = _Critic(self.tf.dim).to(self.device)
        oG = torch.optim.Adam(self.G.parameters(), 2e-4, betas=(0.5, 0.9))
        oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.9))
        blocks = {c: (a, b) for c, a, b in self.tf.blocks}
        sens = [c for c in self.sensitive if c in blocks]
        if self.fair_epochs and len(sens) < len(self.sensitive):
            missing = [c for c in self.sensitive if c not in blocks]
            self.fairness_note = f"penalty uses {sens}; derived/numeric sensitive {missing} not in generator space"
        ya, yb = blocks[self.target]
        pos_idx = self.tf.cats[self.target].index("1") if "1" in self.tf.cats[self.target] else -1

        def fair_penalty(xg):
            if not sens:
                return torch.tensor(0.0, device=self.device)
            yhat = xg[:, ya:yb][:, pos_idx]
            # soft membership of every intersectional cell = product of soft one-hots
            memb = None
            for c in sens:
                a, b = blocks[c]
                p = xg[:, a:b]
                memb = p if memb is None else (memb.unsqueeze(2) * p.unsqueeze(1)).flatten(1)
            w = memb.sum(0)
            rates = (memb * yhat.unsqueeze(1)).sum(0) / (w + 1e-6)
            valid = w > 1.0  # ignore cells (almost) absent from the batch
            if valid.sum() < 2:
                return torch.tensor(0.0, device=self.device)
            r = rates[valid]
            return r.max() - r.min()

        n = len(X)
        total = self.epochs + self.fair_epochs
        for ep in range(total):
            fair_phase = ep >= self.epochs
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, self.bs):
                real = X[perm[i:i + self.bs]]
                m = len(real)
                if m < 2:
                    continue
                z = torch.randn(m, self.zdim, device=self.device)
                fake = self.G(z).detach()
                eps = torch.rand(m, 1, device=self.device)
                inter = (eps * real + (1 - eps) * fake).requires_grad_(True)
                grad = torch.autograd.grad(D(inter).sum(), inter, create_graph=True)[0]
                gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
                lossD = D(fake).mean() - D(real).mean() + 10 * gp
                oD.zero_grad(); lossD.backward(); oD.step()
                z = torch.randn(m, self.zdim, device=self.device)
                g = self.G(z)
                lossG = -D(g).mean()
                if fair_phase:
                    lossG = lossG + self.lamda * fair_penalty(g)
                oG.zero_grad(); lossG.backward(); oG.step()
        return self

    @torch.no_grad()
    def sample(self, n: int) -> pd.DataFrame:
        self.G.eval()
        out = []
        for i in range(0, n, 4096):
            z = torch.randn(min(4096, n - i), self.zdim, device=self.device)
            out.append(self.G(z, hard=True).cpu().numpy())
        return self.tf.inverse(np.concatenate(out))
