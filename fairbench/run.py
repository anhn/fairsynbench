"""Run the benchmark.

    python -m fairbench.run --config configs/full.yaml

For every dataset x method x seed:
  1. fit the generator on the real train split (source columns only),
  2. sample n synthetic rows, repair to schema (repair share is logged),
  3. recompute derived columns from the synthetic source columns,
  4. evaluate TSTR utility, intersectional fairness (with group counts),
     fidelity, diversity/privacy proxies,
  5. write synthetic CSV + a manifest JSON (config hash, library versions,
     device, rows seen, runtime, LLM token usage).

Resume: a run is skipped only if its manifest exists, it succeeded, AND its
config hash matches the current config, so results are never silently reloaded from an
older configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from importlib import metadata

import numpy as np
import pandas as pd
import yaml

from . import evaluate as ev
from .datasets import load_split
from .generators import generate, FAMILY


def _versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in ["sdv", "synthcity", "torch", "scikit-learn", "xgboost", "pandas", "numpy", "openai"]:
        try:
            out[p] = metadata.version(p)
        except Exception:
            pass
    try:
        import torch
        out["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return out


def _f(v):
    return "  nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def run_hash(cfg, ds, method, seed):
    keys = {k: cfg.get(k) for k in ["epochs", "fair_epochs", "fair_lambda", "ddpm_iter",
                                    "max_train_rows", "synth_rows", "max_synth_rows", "split_seed",
                                    "llm_batch_rows", "drop_columns"]}
    keys.update(ds=ds, method=method, seed=seed)
    base = ds.split("@")[0]
    by_ds = cfg.get("max_train_rows_by_dataset") or {}
    if base in by_ds:  # per-dataset cap; only capped datasets get a new hash
        keys["max_train_rows"] = by_ds[base]
    if method.startswith("LLM_") and cfg.get("llm_k_examples") is not None:
        keys["llm_k_examples"] = cfg["llm_k_examples"]  # only LLM runs; keeps other hashes stable
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only-dataset")
    ap.add_argument("--only-method")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = cfg.get("out_dir", "results")
    os.makedirs(out_root, exist_ok=True)
    rows_path = os.path.join(out_root, "runs.jsonl")
    versions = _versions()
    print("Environment:", versions, flush=True)

    datasets = [args.only_dataset] if args.only_dataset else cfg["datasets"]
    methods = [args.only_method] if args.only_method else cfg["methods"]

    for ds in datasets:
        try:
            cap = (cfg.get("max_train_rows_by_dataset") or {}).get(ds, cfg.get("max_train_rows"))
            spec, train_all, test = load_split(ds, cfg.get("split_seed", 0), cap,
                                               (cfg.get("drop_columns") or {}).get(ds))
        except FileNotFoundError as e:
            print(f"[skip dataset] {ds}: {e}", flush=True)
            continue
        # Cohort-size experiment (RQ2): nested random subsamples of the training split,
        # same test set. Without train_sizes, the full training split is used once.
        sizes = cfg.get("train_sizes") or [None]
        order = train_all.sample(frac=1, random_state=cfg.get("split_seed", 0)).reset_index(drop=True)
        for size in sizes:
            if size is not None and size > len(train_all):
                print(f"[skip size] {ds}: {size} > {len(train_all)} training rows", flush=True)
                continue
            train = order.iloc[:size].reset_index(drop=True) if size else train_all
            key = f"{ds}@n{size}" if size else ds
            _run_dataset(cfg, args, ds, key, size, spec, train, test, methods, out_root,
                         rows_path, versions)


def _gf_backfill(spec, rdir, man_p, old, train):
    """Add group-fidelity metrics to a finished run from its saved synthetic.csv."""
    syn_p = os.path.join(rdir, "synthetic.csv")
    if "gf_groups_scored" in old or not os.path.exists(syn_p):
        return False
    synth = pd.read_csv(syn_p)
    for c in spec.categorical:
        if c in synth:
            synth[c] = synth[c].astype(str)
    gf, gtab = ev.group_fidelity(spec, synth, train)
    gtab.to_csv(os.path.join(rdir, "groups_fidelity.csv"), index=False)
    old.update(gf)
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(old, f, indent=1, default=float)
    return True


def _run_dataset(cfg, args, ds, key, size, spec, train, test, methods, out_root, rows_path, versions):
    test_groups = spec.group_labels(test).reset_index(drop=True)
    n_syn = cfg.get("synth_rows") or len(train)
    n_syn = min(n_syn, cfg.get("max_synth_rows", n_syn))
    y_test = test["y"].astype(int).values
    print(f"\n=== {key}: train {len(train)}, test {len(test)}, synth {n_syn}, "
          f"groups {test_groups.nunique()}", flush=True)
    for method in ["REAL_BASELINE"] + methods:
        seeds = cfg.get("llm_seeds", cfg["seeds"]) if method.startswith("LLM_") else cfg["seeds"]
        for seed in seeds:
            h = run_hash(cfg, key, method, seed)
            rdir = os.path.join(out_root, "runs", key, method, f"seed{seed}")
            man_p = os.path.join(rdir, "manifest.json")
            if os.path.exists(man_p):
                old = json.load(open(man_p, encoding="utf-8"))
                if old.get("hash") == h and old.get("status") == "ok":
                    if method != "REAL_BASELINE" and _gf_backfill(spec, rdir, man_p, old, train):
                        print(f"{key:12s} {method:16s} s{seed:<5} group fidelity added", flush=True)
                    continue  # failed runs are always retried
            os.makedirs(rdir, exist_ok=True)
            t0 = time.time()
            rec = {"dataset": key, "base_dataset": ds, "train_size": size,
                   "domain": spec.domain if not size else f"{spec.domain}-size",
                   "method": method, "family": FAMILY.get(method, "real"), "seed": seed, "hash": h,
                   "train_rows_seen": len(train), "synth_rows": n_syn}
            try:
                if method == "REAL_BASELINE":
                    synth, info = train.copy(), {"repaired_share": 0.0}
                else:
                    synth, info = generate(method, spec, train, n_syn, seed, cfg)
                rec["gen_seconds"] = round(time.time() - t0, 1)
                rec.update({k: v for k, v in info.items() if k != "llm_usage"})
                if "llm_usage" in info:
                    rec.update({f"llm_{k}": v for k, v in info["llm_usage"].items()})
                synth_full = spec.apply_derived(synth)  # derive after generation
                if method != "REAL_BASELINE":
                    synth.to_csv(os.path.join(rdir, "synthetic.csv"), index=False)
                    rec.update(ev.fidelity(spec, synth, train))
                    rec.update(ev.diversity_privacy(spec, synth, train, test, seed))
                    gf, gtab = ev.group_fidelity(spec, synth, train)
                    rec.update(gf)
                    gtab.to_csv(os.path.join(rdir, "groups_fidelity.csv"), index=False)
                test_full = spec.apply_derived(test)
                for clf in cfg.get("classifiers", ["RF"]):
                    u, yhat, _ = ev.tstr(spec, synth_full, test_full, clf, seed, cfg)
                    rec.update({f"{clf}_{k}": v for k, v in u.items()})
                    if yhat is None:
                        continue
                    f, tab = ev.group_fairness(y_test, yhat, test_groups,
                                               cfg.get("min_group", 10), cfg.get("min_class", 5))
                    rec.update({f"{clf}_{k}": v for k, v in f.items()})
                    tab.to_csv(os.path.join(rdir, f"groups_{clf}.csv"), index=False)
                    if clf == cfg.get("primary_classifier", "RF") and cfg.get("bootstrap", 0):
                        rec.update({f"{clf}_{k}": v for k, v in ev.bootstrap_ci(
                            y_test, yhat, test_groups, cfg["bootstrap"], seed,
                            cfg.get("min_group", 10), cfg.get("min_class", 5)).items()})
                rec["status"] = "ok"
            except Exception as e:
                rec["status"] = "error"
                rec["error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            rec["total_seconds"] = round(time.time() - t0, 1)
            rec["versions"] = versions
            with open(man_p, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=1, default=float)
            with open(rows_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in rec.items() if k != "versions"},
                                   default=float) + "\n")
            p = cfg.get("primary_classifier", "RF")
            print(f"{key:12s} {method:16s} s{seed:<5} {rec['status']:5s} "
                  f"F1={_f(rec.get(f'{p}_f1'))} balAcc={_f(rec.get(f'{p}_bal_acc'))} "
                  f"TPRgap={_f(rec.get(f'{p}_tpr_gap'))} deg={rec.get(f'{p}_degenerate')} "
                  f"lost={rec.get('gf_groups_lost')} t={rec['total_seconds']}s", flush=True)

if __name__ == "__main__":
    main()
