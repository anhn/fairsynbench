"""Aggregate run manifests into tables and figures for the paper's RQs.

    python -m fairbench.report --results results

Reading rules built in:
  * methods are ranked by balanced accuracy, not F1;
  * fairness gaps of uninformative runs are left out of fairness averages
    ("valid" gaps) and counted separately: degenerate (classifier predicts > 98%
    one class) or no signal (keeps < 20% of the real data's AUROC above chance);
  * group fidelity is measured on the synthetic data itself (groups lost,
    share error, outcome-rate error, erasure ratio).

Outputs (in <results>/report/):
  summary.md               all tables below, readable
  per_run.csv              one row per dataset x method x seed
  per_dataset.csv          mean, sd, 95% CI over seeds, every metric
  macro_education.csv      equal-weight mean over education datasets
  rq3_erasure.csv          erasure ratio vs classifier TPR-gap ratio, per dataset x method
  size.csv                 cohort-size experiment (only if train_sizes was used)
  fig_tradeoff.png         balanced accuracy vs valid TPR gap per dataset
  fig_erasure.png          erasure ratio (data) vs TPR-gap ratio (classifier)
  fig_size.png             group fidelity and balanced accuracy vs training size
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

P = "RF"  # primary classifier
REFERENCE = {"REAL_BASELINE", "BOOTSTRAP"}
NO_SIGNAL_SHARE = 0.2  # keeps < 20% of the real data's AUROC above 0.5 = no signal


def load(results):
    recs = []
    for p in glob.glob(os.path.join(results, "runs", "*", "*", "*", "manifest.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        r.pop("versions", None)
        recs.append(r)
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    for c in ["train_size", "base_dataset"]:
        if c not in df:
            df[c] = np.nan
    df["base_dataset"] = df["base_dataset"].fillna(df["dataset"])
    deg = df.get(f"{P}_degenerate", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    # no signal: the classifier ranks test students barely better than chance
    # (relative to the dataset: keeps < 20% of the real data's AUROC above chance)
    auc = pd.to_numeric(df.get(f"{P}_auroc", pd.Series(np.nan, index=df.index)), errors="coerce")
    real_auc = auc[df.method == "REAL_BASELINE"].groupby(df.dataset[df.method == "REAL_BASELINE"]).mean()
    cut = 0.5 + NO_SIGNAL_SHARE * (df.dataset.map(real_auc) - 0.5)
    cut = cut.fillna(0.55)
    df["no_signal"] = (auc < cut) & ~deg & (df.method != "REAL_BASELINE")
    df["degenerate_only"] = deg
    deg = deg | df["no_signal"]
    df["degenerate"] = deg  # = one-class predictions OR no signal; gaps of these runs are not valid
    for g in ["tpr_gap", "dp_gap", "eodds_gap"]:
        col = f"{P}_{g}"
        if col in df:
            df[f"{col}_valid"] = df[col].where(~deg)
    # classifier gap relative to the real-data gap on the same dataset
    if f"{P}_tpr_gap" in df:
        real = df[df.method == "REAL_BASELINE"].groupby("dataset")[f"{P}_tpr_gap"].mean()
        df["tpr_gap_ratio"] = df[f"{P}_tpr_gap_valid"] / df["dataset"].map(real)
    return df


def agg(df, by):
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ("seed", "train_size")]
    g = df.groupby(by, dropna=False)[num]
    mean, sd, n = g.mean(), g.std(ddof=1), g.count()
    t = stats.t.ppf(0.975, np.maximum(n - 1, 1))
    half = t * sd / np.sqrt(n.clip(lower=1))
    out = mean.add_suffix("_mean").join(sd.add_suffix("_sd")).join(half.add_suffix("_ci95"))
    out["n_runs"] = df.groupby(by, dropna=False).size()
    out["n_degenerate"] = df.groupby(by, dropna=False)["degenerate"].sum()
    return out.reset_index()


def f3(v):
    return "–" if v is None or pd.isna(v) else f"{v:.3f}"


def pm(r, col):
    m, s = r.get(f"{col}_mean"), r.get(f"{col}_sd")
    if m is None or pd.isna(m):
        return "–"
    return f"{m:.3f} ± {0 if pd.isna(s) else s:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    out = os.path.join(a.results, "report")
    os.makedirs(out, exist_ok=True)
    df = load(a.results)
    if df.empty:
        print("no runs found")
        return
    ok = df[df.status == "ok"].copy()
    err = df[df.status != "ok"]
    df.to_csv(os.path.join(out, "per_run.csv"), index=False)

    main_runs = ok[ok.train_size.isna()]
    size_runs = ok[ok.train_size.notna()]
    L = ["# Benchmark summary", "",
         f"Runs: {len(df)} ({len(ok)} ok, {len(err)} failed). Mean ± sd over seeds. "
         "Methods ranked by balanced accuracy. Fairness gaps are max−min over intersectional "
         "groups on the real test set; *valid* gaps leave out degenerate runs (classifier "
         "predicts > 98% one class), whose gap near 0 means nothing was learned. "
         "Group fidelity compares synthetic data with real training data: *lost* = groups whose "
         "synthetic share is under half the real share; *erasure ratio* = spread of outcome "
         "rates across groups, synthetic / real (< 1 flattened, > 1 amplified).", ""]

    if len(main_runs):
        per_ds = agg(main_runs, ["dataset", "domain", "method", "family"])
        per_ds.to_csv(os.path.join(out, "per_dataset.csv"), index=False)
        edu = per_ds[per_ds.domain == "education"]
        mcols = [c for c in edu.columns if c.endswith("_mean")]
        macro = edu.groupby(["method", "family"])[mcols].mean()
        macro["n_datasets"] = edu.groupby(["method", "family"]).size()
        macro["degenerate_share"] = (edu.groupby(["method", "family"])["n_degenerate"].sum()
                                     / edu.groupby(["method", "family"])["n_runs"].sum())
        macro = macro.reset_index().sort_values(f"{P}_bal_acc_mean", ascending=False)
        macro.to_csv(os.path.join(out, "macro_education.csv"), index=False)

        L += ["## Macro over education datasets (RQ1, RQ3)", "",
              "| Method | Family | Bal. acc | AUROC | F1 | Valid TPR gap | Valid DP gap | Uninformative | "
              "Groups lost | Share err (max) | Rate err (max) | Erasure ratio | Exact match | #DS |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in macro.iterrows():
            L.append(f"| {r.method} | {r.family} | {f3(r.get(f'{P}_bal_acc_mean'))} | "
                     f"{f3(r.get(f'{P}_auroc_mean'))} | {f3(r.get(f'{P}_f1_mean'))} | "
                     f"{f3(r.get(f'{P}_tpr_gap_valid_mean'))} | {f3(r.get(f'{P}_dp_gap_valid_mean'))} | "
                     f"{r.degenerate_share:.0%} | {f3(r.get('gf_groups_lost_mean'))} | "
                     f"{f3(r.get('gf_share_max_rel_err_mean'))} | {f3(r.get('gf_rate_max_err_mean'))} | "
                     f"{f3(r.get('gf_erasure_ratio_mean'))} | {f3(r.get('exact_match_mean'))} | "
                     f"{int(r.n_datasets)} |")

        # per dataset
        for ds, d in per_ds.groupby("dataset"):
            triv = main_runs[main_runs.dataset == ds].get(f"{P}_f1_trivial", pd.Series(dtype=float)).mean()
            ng = main_runs[main_runs.dataset == ds].get("gf_groups_scored", pd.Series(dtype=float)).max()
            L += ["", f"## {ds}", "",
                  f"F1 of always predicting the positive class: {f3(triv)}. Groups scored: "
                  f"{'–' if pd.isna(ng) else int(ng)}.", "",
                  "| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | "
                  "Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for _, r in d.sort_values(f"{P}_bal_acc_mean", ascending=False).iterrows():
                ci = (f"{f3(r.get(f'{P}_tpr_gap_ci_lo_mean'))}–{f3(r.get(f'{P}_tpr_gap_ci_hi_mean'))}"
                      if f"{P}_tpr_gap_ci_lo_mean" in r else "–")
                L.append(f"| {r.method} | {pm(r, f'{P}_bal_acc')} | {pm(r, f'{P}_auroc')} | "
                         f"{pm(r, f'{P}_f1')} | {pm(r, f'{P}_tpr_gap_valid')} | {ci} | "
                         f"{pm(r, f'{P}_dp_gap_valid')} | {int(r.n_degenerate)}/{int(r.n_runs)} | "
                         f"{pm(r, 'gf_groups_lost')} | {pm(r, 'gf_share_max_rel_err')} | "
                         f"{pm(r, 'gf_rate_max_err')} | {pm(r, 'gf_erasure_ratio')} |")

        # RQ3: data-level erasure vs classifier-level gap
        if "gf_erasure_ratio_mean" in per_ds and "tpr_gap_ratio_mean" in per_ds:
            r3 = per_ds[~per_ds.method.isin(REFERENCE)][
                ["dataset", "method", "gf_erasure_ratio_mean", "tpr_gap_ratio_mean",
                 f"{P}_bal_acc_mean", "n_degenerate", "n_runs"]].copy()
            r3.to_csv(os.path.join(out, "rq3_erasure.csv"), index=False)
            L += ["", "## RQ3: erasure in the data vs gap in the classifier", "",
                  "Spearman correlation across methods, per dataset, between the erasure ratio "
                  "(synthetic / real outcome-rate spread) and the classifier's valid TPR gap "
                  "relative to the real-data gap. Positive = methods that flatten group "
                  "differences in the data also show smaller classifier gaps.", "",
                  "| Dataset | Methods | Spearman ρ | p |", "|---|---|---|---|"]
            for ds, d in r3.groupby("dataset"):
                d = d.dropna(subset=["gf_erasure_ratio_mean", "tpr_gap_ratio_mean"])
                if len(d) >= 4:
                    rho, p = stats.spearmanr(d.gf_erasure_ratio_mean, d.tpr_gap_ratio_mean)
                    L.append(f"| {ds} | {len(d)} | {rho:.2f} | {p:.3f} |")
                else:
                    L.append(f"| {ds} | {len(d)} | – | – |")
        try:
            _fig_tradeoff(per_ds, out)
            _fig_erasure(per_ds, out)
        except Exception as e:
            print("figures skipped:", e)

    if len(size_runs):
        sz = agg(size_runs, ["base_dataset", "train_size", "method", "family"])
        sz.to_csv(os.path.join(out, "size.csv"), index=False)
        L += ["", "## RQ2: cohort size", "",
              "Same test set; training data = nested random subsamples of the training split."]
        for ds, d in sz.groupby("base_dataset"):
            sizes = sorted(d.train_size.unique())
            head = " | ".join(f"n={int(s)}" for s in sizes)
            for metric, title in [("gf_share_max_rel_err", "Group share error (max)"),
                                  ("gf_groups_lost", "Groups lost"),
                                  ("gf_erasure_ratio", "Erasure ratio"),
                                  (f"{P}_bal_acc", "Balanced accuracy")]:
                L += ["", f"### {ds}: {title}", "", f"| Method | {head} |",
                      "|---|" + "---|" * len(sizes)]
                for m, dm in d.groupby("method"):
                    vals = dm.set_index("train_size")[f"{metric}_mean"].reindex(sizes)
                    L.append(f"| {m} | " + " | ".join(f3(v) for v in vals) + " |")
        try:
            _fig_size(sz, out)
        except Exception as e:
            print("size figure skipped:", e)

    if len(err):
        L += ["", "## Failed runs", ""]
        for _, r in err.iterrows():
            L.append(f"- {r.dataset} / {r.method} / seed {r.seed}: {r.get('error')}")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:45]))
    print(f"\nwritten to {out}")


# ----------------------------------------------------------------------
def _colors(methods):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    return {m: cmap(i % 20) for i, m in enumerate(methods)}


def _grid(n):
    import matplotlib.pyplot as plt
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.9 * nrow), squeeze=False)
    return fig, axes


def _legend(fig, col):
    import matplotlib.pyplot as plt
    h = [plt.Line2D([], [], marker="o", ls="", color=c, label=m) for m, c in col.items()]
    fig.legend(handles=h, loc="lower center", ncol=min(6, len(h)), fontsize=8, frameon=False)


def _fig_tradeoff(per_ds, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dss = sorted(per_ds.dataset.unique())
    col = _colors(list(dict.fromkeys(per_ds.sort_values("family").method)))
    fig, axes = _grid(len(dss))
    for ax, ds in zip(axes.flat, dss):
        for _, r in per_ds[per_ds.dataset == ds].iterrows():
            x = r.get(f"{P}_tpr_gap_valid_mean")
            hollow = pd.isna(x)
            x = r.get(f"{P}_tpr_gap_mean") if hollow else x
            ax.errorbar(x, r[f"{P}_bal_acc_mean"], yerr=r.get(f"{P}_bal_acc_sd"), fmt="o",
                        color=col[r.method], mfc="none" if hollow else col[r.method], ms=6, capsize=2,
                        mec="black" if r.method == "REAL_BASELINE" else col[r.method])
        ax.axhline(0.5, color="grey", ls=":", lw=1)
        ax.set_title(ds)
        ax.set_xlabel("TPR gap (hollow = all runs degenerate)")
        ax.set_ylabel("Balanced accuracy")
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(dss):]:
        ax.axis("off")
    _legend(fig, col)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(out, "fig_tradeoff.png"), dpi=160)
    plt.close(fig)


def _fig_erasure(per_ds, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d0 = per_ds[~per_ds.method.isin(REFERENCE)]
    dss = sorted(d0.dataset.unique())
    col = _colors(list(dict.fromkeys(d0.sort_values("family").method)))
    fig, axes = _grid(len(dss))
    for ax, ds in zip(axes.flat, dss):
        d = d0[d0.dataset == ds]
        for _, r in d.iterrows():
            if pd.isna(r.get("gf_erasure_ratio_mean")) or pd.isna(r.get("tpr_gap_ratio_mean")):
                continue
            ax.plot(r.gf_erasure_ratio_mean, r.tpr_gap_ratio_mean, "o", color=col[r.method])
        ax.axvline(1, color="grey", ls=":", lw=1)
        ax.axhline(1, color="grey", ls=":", lw=1)
        ax.set_title(ds)
        ax.set_xlabel("Erasure ratio in data (1 = as real)")
        ax.set_ylabel("Classifier TPR gap / real gap")
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(dss):]:
        ax.axis("off")
    _legend(fig, col)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(out, "fig_erasure.png"), dpi=160)
    plt.close(fig)


def _fig_size(sz, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dss = sorted(sz.base_dataset.unique())
    col = _colors(list(dict.fromkeys(sz.sort_values("family").method)))
    fig, axes = plt.subplots(len(dss), 2, figsize=(10, 3.8 * len(dss)), squeeze=False)
    for i, ds in enumerate(dss):
        d = sz[sz.base_dataset == ds]
        for m, dm in d.groupby("method"):
            dm = dm.sort_values("train_size")
            axes[i, 0].plot(dm.train_size, dm.gf_share_max_rel_err_mean, "o-", color=col[m])
            axes[i, 1].plot(dm.train_size, dm[f"{P}_bal_acc_mean"], "o-", color=col[m])
        for j, lab in enumerate(["Group share error (max)", "Balanced accuracy"]):
            axes[i, j].set_xscale("log")
            axes[i, j].set_xlabel("Training rows")
            axes[i, j].set_ylabel(lab)
            axes[i, j].set_title(ds)
            axes[i, j].grid(alpha=0.3)
    _legend(fig, col)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out, "fig_size.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
