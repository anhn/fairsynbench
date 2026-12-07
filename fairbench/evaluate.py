"""Evaluation: utility (TSTR), intersectional fairness with group counts,
fidelity, diversity / privacy proxies, derived-attribute consistency."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ----------------------------------------------------------------------
def _prep(cat, num):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def make_classifier(name: str, cat, num, seed: int):
    if name == "RF":  # same configuration as the original draft
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                     min_samples_leaf=2, n_jobs=-1, random_state=seed)
    elif name == "LR":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "XGB":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                            subsample=0.9, colsample_bytree=0.9, random_state=seed,
                            eval_metric="logloss", n_jobs=-1)
    else:
        raise ValueError(name)
    return Pipeline([("prep", _prep(cat, num)), ("clf", clf)])


# ----------------------------------------------------------------------
def group_fairness(y, yhat, groups, min_group=10, min_class=5):
    """Max-min gaps over intersectional groups on the REAL test set.

    Returns a dict of gaps plus a per-group table with n, positives, negatives,
    TPR, FPR, selection rate, so that extreme values (e.g. a gap of 1.0) can be
    traced to the groups that cause them. A group enters a TPR (FPR) gap only
    if it has >= min_class positives (negatives).
    """
    rows = []
    for g in sorted(groups.unique()):
        m = (groups == g).values
        yt, yp = y[m], yhat[m]
        pos, neg = int((yt == 1).sum()), int((yt == 0).sum())
        rows.append({
            "group": g, "n": int(m.sum()), "pos": pos, "neg": neg,
            "sel_rate": yp.mean() if m.sum() else np.nan,
            "tpr": yp[yt == 1].mean() if pos else np.nan,
            "fpr": yp[yt == 0].mean() if neg else np.nan,
            "acc": (yp == yt).mean() if m.sum() else np.nan,
        })
    tab = pd.DataFrame(rows)
    ok = tab["n"] >= min_group
    ok_t = ok & (tab["pos"] >= min_class)
    ok_f = ok & (tab["neg"] >= min_class)

    def gap(col, mask):
        v = tab.loc[mask, col].dropna()
        return float(v.max() - v.min()) if len(v) >= 2 else np.nan

    res = {
        "dp_gap": gap("sel_rate", ok),
        "tpr_gap": gap("tpr", ok_t),
        "fpr_gap": gap("fpr", ok_f),
        "worst_group_acc": float(tab.loc[ok, "acc"].min()) if ok.any() else np.nan,
        "n_groups_used": int(ok.sum()),
        "n_groups_tpr": int(ok_t.sum()),
    }
    res["eodds_gap"] = np.nanmax([res["tpr_gap"], res["fpr_gap"]]) if not (
        np.isnan(res["tpr_gap"]) and np.isnan(res["fpr_gap"])) else np.nan
    # degenerate classifier flag: predicts (almost) one class everywhere
    res["pred_pos_rate"] = float(yhat.mean())
    res["degenerate"] = bool(yhat.mean() < 0.02 or yhat.mean() > 0.98)
    return res, tab


def tstr(spec, synth, test, clf_name, seed, cfg):
    """Train on (synthetic or real) data, test on real test data."""
    feats = [c for c in test.columns if c != "y"]
    if not cfg.get("use_sensitive_as_feature", True):
        feats = [c for c in feats if c not in spec.sensitive]
    cat = [c for c in feats if c in spec.categorical or not pd.api.types.is_numeric_dtype(test[c])]
    num = [c for c in feats if c not in cat]
    if synth["y"].nunique() < 2:
        return {"f1": np.nan, "auroc": np.nan, "acc": np.nan, "bal_acc": np.nan, "mcc": np.nan,
                "single_class_train": True}, None, None
    model = make_classifier(clf_name, cat, num, seed)
    Xs = synth[feats].copy()
    Xt = test[feats].copy()
    for c in cat:
        Xs[c], Xt[c] = Xs[c].astype(str), Xt[c].astype(str)
    model.fit(Xs, synth["y"].astype(int))
    proba = model.predict_proba(Xt)[:, 1]
    yhat = (proba >= 0.5).astype(int)
    y = test["y"].astype(int).values
    out = {"f1": f1_score(y, yhat), "auroc": roc_auc_score(y, proba),
           "acc": accuracy_score(y, yhat), "bal_acc": balanced_accuracy_score(y, yhat),
           "mcc": matthews_corrcoef(y, yhat),
           # F1 of always predicting the positive class: a model at this level has learned nothing
           "f1_trivial": f1_score(y, np.ones_like(y)), "single_class_train": False}
    return out, yhat, proba


# ----------------------------------------------------------------------
def fidelity(spec, synth, train):
    ks, tvd = [], []
    for c in train.columns:
        if c in spec.categorical or c == "y" or not pd.api.types.is_numeric_dtype(train[c]):
            p = train[c].astype(str).value_counts(normalize=True)
            q = synth[c].astype(str).value_counts(normalize=True)
            idx = p.index.union(q.index)
            tvd.append(0.5 * (p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum())
        else:
            ks.append(ks_2samp(train[c], synth[c]).statistic)
    num = [c for c in train.columns if c not in spec.categorical and c != "y" and pd.api.types.is_numeric_dtype(train[c])]
    corr = np.nan
    if len(num) >= 2:
        a = train[num].corr().values
        b = synth[num].corr().values
        iu = np.triu_indices(len(num), 1)
        corr = float(np.nanmean(np.abs(a[iu] - b[iu])))
    # representation of intersectional groups and label rate per group
    gr, gs = spec.group_labels(train), spec.group_labels(synth)
    p, q = gr.value_counts(normalize=True), gs.value_counts(normalize=True)
    idx = p.index.union(q.index)
    group_tvd = 0.5 * (p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum()
    lr_real = train.groupby(gr.values)["y"].mean()
    lr_syn = synth.groupby(gs.values)["y"].mean()
    return {
        "ks_mean": float(np.mean(ks)) if ks else np.nan,
        "tvd_mean": float(np.mean(tvd)) if tvd else np.nan,
        "corr_diff": corr,
        "group_share_tvd": float(group_tvd),
        "label_rate_gap_real": float(lr_real.max() - lr_real.min()),
        "label_rate_gap_synth": float(lr_syn.max() - lr_syn.min()) if len(lr_syn) > 1 else np.nan,
        "synth_pos_rate": float(synth["y"].mean()),
    }


def diversity_privacy(spec, synth, train, test, seed, max_rows=5000):
    cols = list(train.columns)
    key = lambda d: d[cols].astype(str).agg("|".join, axis=1)
    ktr = set(key(train))
    ks = key(synth)
    exact = float(ks.isin(ktr).mean())
    unique = float(ks.nunique() / len(ks))
    # distance to closest record (DCR): synthetic->train vs. real holdout->train
    feats = [c for c in cols if c != "y"]
    cat = [c for c in feats if c in spec.categorical or not pd.api.types.is_numeric_dtype(train[c])]
    num = [c for c in feats if c not in cat]
    prep = _prep(cat, num).fit(train[feats].astype({c: str for c in cat}))
    rng = np.random.default_rng(seed)
    def enc(d):
        d = d if len(d) <= max_rows else d.iloc[rng.choice(len(d), max_rows, replace=False)]
        X = prep.transform(d[feats].astype({c: str for c in cat}))
        return X.toarray() if hasattr(X, "toarray") else X
    Xtr = enc(train)
    nn_ = NearestNeighbors(n_neighbors=1).fit(Xtr)
    d_syn = nn_.kneighbors(enc(synth))[0][:, 0]
    d_hold = nn_.kneighbors(enc(test))[0][:, 0]
    return {
        "exact_match": exact, "unique_ratio": unique,
        "dcr_median": float(np.median(d_syn)),
        "dcr_holdout_median": float(np.median(d_hold)),
        # < 1 means synthetic rows sit closer to train rows than unseen real rows do
        "dcr_ratio": float(np.median(d_syn) / max(np.median(d_hold), 1e-9)),
    }


def derived_consistency(spec, synth_raw):
    """Share of rows whose derived columns disagree with their source columns,
    if a generator were to output derived columns itself. With the fixed
    pipeline generators never see derived columns, so this is 0 by
    construction; we still check that derive() is applied correctly."""
    if not spec.derived_cols:
        return {}
    recomputed = spec.apply_derived(synth_raw)
    out = {}
    for c in spec.derived_cols:
        if c in synth_raw.columns:
            out[f"derived_mismatch_{c}"] = float((synth_raw[c].astype(str) != recomputed[c].astype(str)).mean())
    return out


def bootstrap_ci(y, yhat, groups, B=200, seed=0, min_group=10, min_class=5):
    """Test-set bootstrap CI for F1 and TPR gap of one trained model."""
    rng = np.random.default_rng(seed)
    n = len(y)
    f1s, gaps = [], []
    for _ in range(B):
        i = rng.integers(0, n, n)
        f1s.append(f1_score(y[i], yhat[i], zero_division=0))
        g, _ = group_fairness(y[i], yhat[i], groups.iloc[i].reset_index(drop=True), min_group, min_class)
        gaps.append(g["tpr_gap"])
    q = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    (f_lo, f_hi), (g_lo, g_hi) = q(f1s), q(gaps)
    return {"f1_ci_lo": f_lo, "f1_ci_hi": f_hi, "tpr_gap_ci_lo": g_lo, "tpr_gap_ci_hi": g_hi}


# ----------------------------------------------------------------------
def group_fidelity(spec, synth, train, min_real=10, min_synth=5):
    """Do intersectional groups survive in the synthetic data?

    Per group (real TRAIN vs synthetic): share of rows and outcome rate.
    A group is *lost* when its synthetic share is below half its real share
    (or it has < min_synth synthetic rows). Groups with < min_real real rows
    are listed but not scored. The erasure ratio compares the spread of
    outcome rates across scored groups: synthetic / real
    (< 1 = differences flattened, > 1 = amplified).
    """
    gr = spec.group_labels(train).reset_index(drop=True)
    gs = spec.group_labels(synth).reset_index(drop=True)
    yr = train["y"].astype(int).reset_index(drop=True)
    ys = synth["y"].astype(int).reset_index(drop=True)
    rows = []
    for g in sorted(set(gr) | set(gs)):
        mr, ms = (gr == g).values, (gs == g).values
        nr, ns = int(mr.sum()), int(ms.sum())
        rows.append({
            "group": g, "n_real": nr, "n_synth": ns,
            "share_real": nr / len(gr), "share_synth": ns / max(len(gs), 1),
            "rate_real": float(yr[mr].mean()) if nr else np.nan,
            "rate_synth": float(ys[ms].mean()) if ns else np.nan,
        })
    tab = pd.DataFrame(rows)
    tab["share_rel_err"] = (tab.share_synth - tab.share_real).abs() / tab.share_real.replace(0, np.nan)
    tab["scored"] = tab.n_real >= min_real
    tab["lost"] = tab.scored & ((tab.share_synth < 0.5 * tab.share_real) | (tab.n_synth < min_synth))
    tab["rate_err"] = (tab.rate_synth - tab.rate_real).abs()
    sc = tab[tab.scored]
    both = sc[~sc.lost]
    real_gap = float(sc.rate_real.max() - sc.rate_real.min()) if len(sc) >= 2 else np.nan
    syn_gap = float(both.rate_synth.max() - both.rate_synth.min()) if len(both) >= 2 else np.nan
    smallest = sc.sort_values("share_real").head(1)
    out = {
        "gf_groups_scored": int(len(sc)),
        "gf_groups_lost": int(sc.lost.sum()),
        "gf_share_max_rel_err": float(sc.share_rel_err.max()) if len(sc) else np.nan,
        "gf_share_mean_rel_err": float(sc.share_rel_err.mean()) if len(sc) else np.nan,
        "gf_rate_max_err": float(both.rate_err.max()) if len(both) else np.nan,
        "gf_rate_mean_err": float(both.rate_err.mean()) if len(both) else np.nan,
        "gf_rate_gap_real": real_gap,
        "gf_rate_gap_synth": syn_gap,
        "gf_erasure_ratio": syn_gap / real_gap if real_gap and real_gap > 0 and not np.isnan(syn_gap) else np.nan,
        "gf_smallest_group_share_real": float(smallest.share_real.iloc[0]) if len(smallest) else np.nan,
        "gf_smallest_group_share_synth": float(smallest.share_synth.iloc[0]) if len(smallest) else np.nan,
    }
    return out, tab
