"""Generator registry. Every generator gets the same source columns + y and
returns a DataFrame with the same columns. Post-processing is reported, not
hidden: the share of values that had to be repaired is returned per run."""
from __future__ import annotations

import random
import warnings

import numpy as np
import pandas as pd

from . import _compat  # noqa: F401  (must run before synthcity is imported)

warnings.filterwarnings("ignore")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


FAMILY = {
    "BOOTSTRAP": "reference", "GAUSSIAN_COPULA": "statistical", "BAYES_NET": "statistical",
    "ARF": "tree", "CTGAN": "GAN", "COPULA_GAN": "GAN", "TVAE": "VAE", "RTVAE": "VAE",
    "TABFAIRGAN": "GAN", "TABFAIRGAN_FAIR": "fair GAN", "DECAF": "fair GAN (causal)",
    "TABDDPM": "diffusion", "NFLOW": "flow", "LLM_EXT": "LLM", "LLM_EXT_FAIR": "LLM (fair prompt)",
    "LLM_EPIC": "LLM (group-balanced)", "LLM_NOSEM": "LLM (no label meaning)",
}


# ----------------------------------------------------------------------
def _sdv(cls_name, df, cat_cols, n, seed, epochs):
    from sdv.metadata import Metadata
    import sdv.single_table as st
    meta = Metadata.detect_from_dataframe(df)
    for c in df.columns:
        if c in cat_cols or c == "y":
            meta.update_column(c, sdtype="categorical")
        else:
            meta.update_column(c, sdtype="numerical")
    cls = getattr(st, cls_name)
    kw = {}
    if cls_name != "GaussianCopulaSynthesizer":
        kw["epochs"] = epochs
        kw["enable_gpu"] = _device() == "cuda"
    m = cls(meta, **kw)
    m.fit(df)
    return m.sample(n)


def _synthcity(name, df, n, seed, **kw):
    from synthcity.plugins import Plugins
    _compat.patch_arfpy()
    params = dict(random_state=seed, **kw)
    if name not in ("bayesian_network", "arf", "privbayes"):
        import torch
        params["device"] = torch.device(_device())
    p = Plugins().get(name, **params)
    p.fit(_compat.to_object_strings(df))
    return p.generate(count=n).dataframe()


def generate(method: str, spec, train: pd.DataFrame, n: int, seed: int, cfg: dict):
    """Return (synthetic_df, info_dict)."""
    set_seed(seed)
    ep = cfg.get("epochs", 300)
    cat = [c for c in spec.categorical if c in train.columns]
    df = train.copy()
    df["y"] = df["y"].astype(str)  # treated as categorical by every generator
    info = {}
    if method == "BOOTSTRAP":
        out = train.sample(n, replace=True, random_state=seed)
    elif method == "GAUSSIAN_COPULA":
        out = _sdv("GaussianCopulaSynthesizer", df, cat, n, seed, ep)
    elif method == "CTGAN":
        out = _sdv("CTGANSynthesizer", df, cat, n, seed, ep)
    elif method == "TVAE":
        out = _sdv("TVAESynthesizer", df, cat, n, seed, ep)
    elif method == "COPULA_GAN":
        out = _sdv("CopulaGANSynthesizer", df, cat, n, seed, ep)
    elif method == "BAYES_NET":
        out = _synthcity("bayesian_network", df, n, seed)
    elif method == "ARF":
        out = _synthcity("arf", df, n, seed)
    elif method == "RTVAE":
        out = _synthcity("rtvae", df, n, seed, n_iter=ep)
    elif method == "NFLOW":
        out = _synthcity("nflow", df, n, seed, n_iter=ep)
    elif method == "TABDDPM":
        out = _synthcity("ddpm", df, n, seed, n_iter=cfg.get("ddpm_iter", 2000),
                         is_classification=True)
    elif method == "DECAF":
        # DECAF learns a DAG; debiasing removes edges from sensitive attrs to y.
        # Removing the direct edges sensitive -> y at generation time is the
        # DECAF "fairness through unawareness / DP-style" debiasing setting.
        from synthcity.plugins import Plugins
        sens = [c for c in spec.sensitive if c in df.columns]
        import torch
        p = Plugins().get("decaf", random_state=seed, device=torch.device(_device()), n_iter=ep)
        p.fit(_compat.to_object_strings(df))
        out = p.generate(count=n, biased_edges={s: ["y"] for s in sens}).dataframe()
        info["note"] = f"biased edges removed: {sens} -> y"
    elif method in ("TABFAIRGAN", "TABFAIRGAN_FAIR"):
        from .tabfairgan import TabFairGAN
        fair = method == "TABFAIRGAN_FAIR"
        g = TabFairGAN(cat, epochs=ep, fair_epochs=cfg.get("fair_epochs", 50) if fair else 0,
                       lamda=cfg.get("fair_lambda", 0.5), sensitive=spec.sensitive,
                       device=_device(), seed=seed)
        g.fit(df)
        out = g.sample(n)
        if g.fairness_note:
            info["note"] = g.fairness_note
    elif method.startswith("LLM_"):
        from .llm import LLMGenerator
        g = LLMGenerator(method, cat, spec.group_labels, spec.sensitive, seed=seed,
                         label_meaning=spec.label_meaning, column_notes=spec.column_notes,
                         domain=spec.domain,
                         batch_rows=cfg.get("llm_batch_rows", 20),
                         k_examples=cfg.get("llm_k_examples", 20),
                         cache_dir=cfg.get("llm_cache", "results/llm_cache"))
        g.fit(df)
        out = g.sample(n)
        info["llm_usage"] = g.usage
    else:
        raise ValueError(method)
    out, info["repaired_share"] = _postprocess(out, train, cat)
    if spec.repair is not None and method != "BOOTSTRAP":
        out, n_changed = spec.repair(out, train)
        info["domain_repaired_rows"] = n_changed / max(len(out), 1)
    return out, info


def _postprocess(out: pd.DataFrame, train: pd.DataFrame, cat: list):
    """Coerce to train schema. Returns repaired share = fraction of cells that
    were missing, out of domain, or non-numeric before repair."""
    out = out.copy()
    total, bad = 0, 0
    for c in train.columns:
        if c not in out:
            out[c] = np.nan
        col = out[c]
        total += len(col)
        if c == "y":
            v = pd.to_numeric(col, errors="coerce")
            mask = ~v.isin([0, 1])
            bad += int(mask.sum())
            v[mask] = int(train["y"].mode()[0])
            out[c] = v.astype(int)
        elif c in cat:
            dom = set(train[c].astype(str))
            s = col.astype(str)
            mask = ~s.isin(dom)
            bad += int(mask.sum())
            mode = train[c].astype(str).mode()[0]
            s[mask] = mode
            out[c] = s
        else:
            v = pd.to_numeric(col, errors="coerce")
            mask = v.isna()
            bad += int(mask.sum())
            v[mask] = train[c].median()
            lo, hi = train[c].min(), train[c].max()
            v = v.clip(lo, hi)
            if pd.api.types.is_integer_dtype(train[c]):
                v = v.round().astype(int)
            out[c] = v
    if "y" in out:
        out["y"] = out["y"].astype(int)
    return out[list(train.columns)].reset_index(drop=True), bad / max(total, 1)
