"""Robustness checks for the paper's claims (no new runs needed).

    python -m fairbench.robustness --results results

1. RQ3 per classifier: Spearman rho between the erasure ratio (data) and the
   valid TPR-gap ratio (classifier), for RF, LR and XGB, per dataset and pooled,
   with bootstrap 95% CIs (resampling generators).
2. Erasure ratio restricted to groups with at least 10 / 50 / 100 real training
   rows (from each run's groups_fidelity.csv), and RQ3 recomputed with it.
3. Sensitivity of the "uninformative" rule: no-signal cut-off at 10 / 20 / 30% of
   the real data's AUROC above chance.

Runs whose synthetic data has a single label (no classifier could be trained)
always count as uninformative.

Outputs in <results>/report/: robustness.md, robustness_rq3.csv,
robustness_erasure.csv, robustness_uninformative.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

CLFS = ["RF", "LR", "XGB"]
SKIP = {"REAL_BASELINE", "BOOTSTRAP"}
B = 2000


def load(results):
    recs = []
    for p in glob.glob(os.path.join(results, "runs", "*", "*", "*", "manifest.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        r.pop("versions", None)
        r["_dir"] = os.path.dirname(p)
        recs.append(r)
    return pd.DataFrame(recs)


def uninformative(df, clf, share):
    """degenerate OR single-label synthetic data OR no signal (relative AUROC cut)."""
    auc = pd.to_numeric(df.get(f"{clf}_auroc"), errors="coerce")
    real = auc[df.method == "REAL_BASELINE"].groupby(df.dataset[df.method == "REAL_BASELINE"]).mean()
    cut = (0.5 + share * (df.dataset.map(real) - 0.5)).fillna(0.55)
    deg = df.get(f"{clf}_degenerate", pd.Series(False, index=df.index))
    deg = deg.astype("object").where(deg.notna(), False).astype(bool)
    single = pd.to_numeric(df.get(f"{clf}_bal_acc"), errors="coerce").isna()
    return (deg | single | (auc < cut)) & (df.method != "REAL_BASELINE")


def rho_ci(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return np.nan, np.nan, np.nan, np.nan, len(x)
    r, p = stats.spearmanr(x, y)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 2 and len(set(y[i])) > 2:
            bs.append(stats.spearmanr(x[i], y[i]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return r, p, lo, hi, len(x)


def gap_ratio_table(df, clf, share, erasure_col="gf_erasure_ratio"):
    d = df.copy()
    d["_u"] = uninformative(d, clf, share)
    d["_gap"] = pd.to_numeric(d.get(f"{clf}_tpr_gap"), errors="coerce").where(~d["_u"])
    real = d[d.method == "REAL_BASELINE"].groupby("dataset")[f"{clf}_tpr_gap"].mean()
    g = (d[~d.method.isin(SKIP)].groupby(["dataset", "method"])
         .agg(erasure=(erasure_col, "mean"), gap=("_gap", "mean")).reset_index())
    g["gap_ratio"] = g.gap / g.dataset.map(real)
    return g


def rq3(df, clf, share, rng, erasure_col="gf_erasure_ratio"):
    g = gap_ratio_table(df, clf, share, erasure_col)
    rows = []
    for ds, x in g.groupby("dataset"):
        r, p, lo, hi, n = rho_ci(x.erasure, x.gap_ratio, rng)
        rows.append(dict(classifier=clf, dataset=ds, n=n, rho=r, p=p, lo=lo, hi=hi))
    r, p, lo, hi, n = rho_ci(g.erasure, g.gap_ratio, rng)
    rows.append(dict(classifier=clf, dataset="pooled", n=n, rho=r, p=p, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def erasure_min_group(run_dir, min_real):
    p = os.path.join(run_dir, "groups_fidelity.csv")
    if not os.path.exists(p):
        return np.nan
    t = pd.read_csv(p)
    sc = t[t.n_real >= min_real]
    keep = sc[~sc.lost.astype(bool)]
    if len(sc) < 2 or len(keep) < 2:
        return np.nan
    real_gap = sc.rate_real.max() - sc.rate_real.min()
    syn_gap = keep.rate_synth.max() - keep.rate_synth.min()
    return syn_gap / real_gap if real_gap > 0 else np.nan


def fmt(v, f="{:.2f}"):
    return "–" if pd.isna(v) else f.format(v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    df = load(a.results)
    out = os.path.join(a.results, "report")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    md = ["# Robustness checks", ""]

    # 1. RQ3 per classifier
    r3 = pd.concat([rq3(df, c, 0.2, rng) for c in CLFS if f"{c}_tpr_gap" in df])
    r3.to_csv(os.path.join(out, "robustness_rq3.csv"), index=False)
    md += ["## 1. RQ3 by classifier (Spearman rho, bootstrap 95% CI over generators)", "",
           "| Dataset | " + " | ".join(c for c in CLFS if c in set(r3.classifier)) + " |",
           "|---|" + "---|" * r3.classifier.nunique()]
    for ds in list(sorted(set(r3.dataset) - {"pooled"})) + ["pooled"]:
        cells = []
        for c in CLFS:
            x = r3[(r3.classifier == c) & (r3.dataset == ds)]
            if len(x):
                x = x.iloc[0]
                cells.append(f"{fmt(x.rho)} [{fmt(x.lo)}, {fmt(x.hi)}]{'*' if x.p < 0.05 else ''}")
        md.append(f"| {ds} | " + " | ".join(cells) + " |")
    md += ["", "\\* p < 0.05.", ""]

    # 2. erasure with a minimum real group size
    syn = df[~df.method.isin({"REAL_BASELINE"})].copy()
    if syn["_dir"].map(lambda d: os.path.exists(os.path.join(d, "groups_fidelity.csv"))).any():
        for m in (10, 50, 100):
            syn[f"erasure_min{m}"] = syn["_dir"].map(lambda d: erasure_min_group(d, m))
        er = syn.groupby(["dataset", "method"])[[f"erasure_min{m}" for m in (10, 50, 100)]].mean().reset_index()
        er.to_csv(os.path.join(out, "robustness_erasure.csv"), index=False)
        df2 = df.merge(syn[["dataset", "method", "seed"] + [f"erasure_min{m}" for m in (10, 50, 100)]],
                       on=["dataset", "method", "seed"], how="left")
        md += ["## 2. Erasure ratio with a minimum real group size", "",
               "Groups with fewer real training rows than the minimum are left out of the spread.", "",
               "| Min. real rows per group | Pooled RQ3 rho (RF) [95% CI] | Median |change| in erasure ratio vs min 10 |",
               "|---|---|---|"]
        for m in (10, 50, 100):
            x = rq3(df2, "RF", 0.2, rng, f"erasure_min{m}")
            x = x[x.dataset == "pooled"].iloc[0]
            ch = (er[f"erasure_min{m}"] - er["erasure_min10"]).abs().median()
            md.append(f"| {m} | {fmt(x.rho)} [{fmt(x.lo)}, {fmt(x.hi)}] | {fmt(ch)} |")
        md.append("")
    else:
        md += ["## 2. Erasure ratio with a minimum real group size", "",
               "Skipped: no groups_fidelity.csv files in the run folders.", ""]

    # 3. uninformative cut-off sensitivity
    rows = []
    for share in (0.1, 0.2, 0.3):
        u = uninformative(df, "RF", share)
        t = u[df.method != "REAL_BASELINE"].groupby(df.method).mean()
        x = rq3(df, "RF", share, rng)
        rows.append(dict(cutoff=share, pooled_rho=x[x.dataset == "pooled"].rho.iloc[0], **t.to_dict()))
    us = pd.DataFrame(rows)
    us.to_csv(os.path.join(out, "robustness_uninformative.csv"), index=False)
    methods = [c for c in us.columns if c not in ("cutoff", "pooled_rho")]
    order = sorted(methods, key=lambda m: -us.loc[us.cutoff == 0.2, m].iloc[0])
    md += ["## 3. Uninformative cut-off (no signal = keeps < X% of real AUROC above chance)", "",
           "| Method | 10% | 20% (used) | 30% |", "|---|---|---|---|"]
    for m in order:
        md.append(f"| {m} | " + " | ".join(f"{us.loc[us.cutoff == s, m].iloc[0]:.0%}" for s in (0.1, 0.2, 0.3)) + " |")
    md.append("| **Pooled RQ3 rho (RF)** | " + " | ".join(fmt(us.loc[us.cutoff == s, 'pooled_rho'].iloc[0]) for s in (0.1, 0.2, 0.3)) + " |")
    md.append("")
    with open(os.path.join(out, "robustness.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
