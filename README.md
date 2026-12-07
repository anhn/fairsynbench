# FairSynBench (FairEdu-Bench): synthetic data generators for fair learning analytics

Reproducibility package for the paper

> **FairEdu-Bench: a benchmark of synthetic data generators for fair learning analytics.**
> Manuscript in preparation for *Computers and Education: Artificial Intelligence* (draft in [`paper/`](paper/)).

The benchmark asks whether synthetic student data can be trusted for fairness analysis. Every generator is trained on real student records; its synthetic data are (1) compared with the real data group by group (*group fidelity*) and (2) used to train classifiers that are tested on real students (*utility* and *fairness*). Fairness gaps count only for classifiers that learned something (*validity rules*).

| | |
|---|---|
| Methods | 17: Bootstrap, Gaussian copula, Bayesian network, ARF, CTGAN, CopulaGAN, TVAE, RTVAE, normalizing flow, TabDDPM, TabFairGAN, TabFairGAN fair, DECAF, and 4 LLM prompt variants (Claude Haiku 5.5) |
| Datasets | Student Performance, Dropout, OULAD, Law School (education); Adult, COMPAS (reference) |
| Groups | Intersectional: two sensitive attributes per dataset (4–20 groups) |
| Classifiers | Random forest (primary), logistic regression, XGBoost |
| Runs | 1,715 (main 780, cohort size 750, LLM 125, DECAF 60) |
| Compute | ~102 h; LLM: 111.4 M input + 61.7 M output tokens (~$42) |

---

## Key results

Full tables: [`results/key_tables.md`](results/key_tables.md). Per-run metrics: `results/*/report/per_run.csv`.

**RQ1 – Utility.** TabDDPM and ARF come within 0.03 balanced accuracy of real data on the education datasets (0.67 vs 0.70) and never produce an uninformative run; ARF uses 1/30 of TabDDPM's compute. Friedman χ² = 41.8, p < 0.001 (Nemenyi CD = 6.8). GAN-based generators collapse on the smallest dataset (70–80% uninformative runs on Student Performance).

| Balanced accuracy (RF) | Perf. | Dropout | OULAD | Law | Adult | COMPAS | Edu. mean |
|---|---|---|---|---|---|---|---|
| Real data | 0.70 | 0.86 | 0.56 | 0.68 | 0.82 | 0.64 | 0.70 |
| Bootstrap | 0.68 | 0.86 | 0.55 | 0.67 | 0.81 | 0.63 | 0.69 |
| TabDDPM | 0.63 | 0.84 | 0.55 | 0.68 | 0.80 | 0.65 | 0.67 |
| ARF | 0.64 | 0.81 | 0.55 | 0.66 | 0.79 | 0.64 | 0.67 |
| LLM EXT | 0.62 | 0.80 | 0.56 | 0.73 | – | 0.67 | 0.68 |
| TabFairGAN fair | 0.51 | 0.63 | 0.53 | 0.56 | 0.50 | 0.50 | 0.56 |
| DECAF | 0.53 | 0.69 | 0.51 | 0.51 | 0.67 | 0.48 | 0.56 |

**RQ2 – Group fidelity and cohort size.** Only Bootstrap, TabDDPM and ARF keep every group and the real spread of group outcome rates (erasure ratio 0.68–1.03). Other generators flatten group differences (Gaussian copula, Bayesian network, normalizing flow, TabFairGAN fair) or amplify them / lose groups (TVAE, CTGAN, CopulaGAN). Below ~2,000 training rows only simple generators (ARF, Bayesian network) remain reliable.

**RQ3 – Fairness through erasure.** Smaller classifier fairness gaps track flattened group differences in the data: pooled Spearman ρ(erasure ratio, gap ratio) = 0.66 [0.44, 0.80] (RF), 0.61 (XGBoost), 0.33 (LR); 0.75–0.93 on the three FairEdu datasets. Exception: Law School (89% positive base rate).

**RQ4 – Fairness-aware generators.** TabFairGAN fair is uninformative in 65% of runs and DECAF in 57%; their small gaps come with collapse or erasure (erasure ratio 0.00–0.58).

**RQ5 – LLM generators.** With column meanings, LLM data are as useful as TabDDPM's, but group differences are exaggerated in 18 of 20 dataset × prompt cells (up to 3.66× on OULAD). A fairness instruction (EXT_FAIR) barely helps; group-balanced examples (EPIC) reduce amplification to 0.97–2.57×. Without label meanings, the LLM inverts the COMPAS label (AUROC 0.30).

| Erasure ratio (1 = real spread kept) | Perf. | Dropout | OULAD | Law | COMPAS |
|---|---|---|---|---|---|
| LLM NOSEM | 2.36 | 1.47 | 0.57 | 2.04 | 3.27 |
| LLM EXT | 2.49 | 1.49 | 3.66 | 2.34 | 3.05 |
| LLM EXT_FAIR | 2.48 | 1.26 | 3.46 | 1.79 | 2.65 |
| LLM EPIC | 1.48 | 1.17 | 2.57 | 0.97 | 1.34 |

**Robustness.** Rankings hold across RF, LR and XGBoost; uninformative-run cut-offs of 10/20/30% change the pooled RQ3 ρ only between 0.64 and 0.66 (`results/main/report/robustness.md`).

**Reporting checklist** proposed in the paper: report utility next to every fairness gap; exclude uninformative classifiers and state the rule; report groups lost and erasure ratio; report results for the cohort sizes the data will be used with; use at least two classifiers, one of them flexible.

---

## Repository layout

```
fairbench/            benchmark code (python -m fairbench.run / .report / .robustness)
  datasets.py         loading, groups, fixed splits
  generators.py       SDV / synthcity / own generators (+ tabfairgan.py, llm.py)
  evaluate.py         utility, fairness, group fidelity, validity rules
  run.py              experiment runner (resumable; one manifest per run)
  report.py           summary tables, RQ3 correlations, figures
  robustness.py       classifier and cut-off robustness checks
configs/              one YAML per experiment (see table below)
data/raw/             public source datasets (see Data)
results/
  main/  size/  llm/  decaf/      per experiment:
      runs/<dataset>/<method>/seed<k>/manifest.json   all metrics of one run
      report/                     per_run.csv, per_dataset.csv, summary.md, rq3_erasure.csv, figures
  key_tables.md       the paper's key tables
analysis/             scripts that rebuild key tables and paper figures from results/
paper/                draft PDF and figures
```

Synthetic datasets and model checkpoints are not stored (size); they are regenerated exactly from the configs and seeds.

---

## How to reproduce

### 1. Install

Python 3.10–3.13, Linux or Windows. Install PyTorch first (CPU or the CUDA build for your GPU, see pytorch.org), then:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # synthcity 0.2.12, sdv 1.32.1, scikit-learn, xgboost, ...
```

Other environments: `requirements-gpu.txt` (pinned Linux GPU set), `requirements-win-arm64.txt` (Windows on ARM, used for the main run), `requirements-llm.txt` (LLM-only runs; no PyTorch needed).

### 2. API key (LLM experiments only)

```bash
cp .env.example .env                 # then set ANTHROPIC_API_KEY=... in .env
```

`.env` is git-ignored. Never commit it.

### 3. Quick check (minutes)

```bash
python -m fairbench.run --config configs/smoke.yaml
python -m fairbench.report --results results_smoke
```

### 4. Paper experiments

| Config | RQ | Runs | Output folder | In this repo |
|---|---|---|---|---|
| `configs/full.yaml` | RQ1–RQ4 | 6 datasets × 12 methods + real × 10 seeds = 780 | `results` | `results/main` |
| `configs/size.yaml` | RQ2 | 3 datasets × 5 sizes × 9 methods + real × 5 seeds = 750 | `results_size` | `results/size` |
| `configs/llm_ablation.yaml` + `configs/llm_external.yaml` | RQ5 | 5 datasets × 4 prompts + real × 5 seeds = 125 | `results_llm` | `results/llm` |
| `configs/decaf.yaml` | RQ4 | 6 datasets × (DECAF + real) × 5 seeds = 60 | `results_decaf` | `results/decaf` |

```bash
python -m fairbench.run --config configs/full.yaml        # resumable: rerun to continue
python -m fairbench.report --results results
python -m fairbench.robustness --results results          # classifier + cut-off robustness
```

Useful flags: `--only-dataset <name>`, `--only-method <METHOD>`. Every run is keyed by a hash of its configuration, so interrupted experiments resume without recomputation. `configs/medium.yaml` is a cheaper first pass (5 seeds, 150 epochs).

Approximate cost: main 50 h (GPU workstation), size 13 h, DECAF 29 h, LLM 9.5 h and ~$42.

### 5. Rebuild the paper's tables and figures from the stored results

```bash
python analysis/key_tables.py        # -> results/key_tables.md
python analysis/paper_figures.py     # -> paper/fig/fig_size, fig_erasure, fig_llm
python analysis/paper_figures2.py    # -> paper/fig/fig_cd, fig_tradeoff, fig_heatmap
```

These need only pandas, numpy and matplotlib.

---

## Measures (short)

* **Utility**: balanced accuracy and AUROC on real test data (train on synthetic, test on real).
* **Fairness**: TPR gap (primary), DP gap, equalised-odds gap over intersectional groups (max − min); groups need ≥ 10 test rows and ≥ 5 positives. Gap ratio = gap / real-data gap.
* **Group fidelity**: *groups lost* = groups whose synthetic share is below half their real share; *erasure ratio* E = (max − min group outcome rate in synthetic data) / (same in real data). E < 1 flattened, E > 1 amplified.
* **Validity rules**: a run is uninformative if the synthetic data have a single label, > 98% of test predictions fall in one class, or AUROC < 0.5 + 0.2·(AUROC_real − 0.5). Uninformative runs are reported separately and excluded from fairness averages.

## Data

All datasets are public; files in `data/raw/` are cleaned versions used in prior fairness work.

| Dataset | Source | Groups |
|---|---|---|
| Student Performance | Cortez & Silva (2008), UCI; FairEdu version | sex × parental education (6) |
| Dropout | Realinho et al. (2022), UCI; FairEdu version | gender × scholarship (4) |
| OULAD | Kuzilek et al. (2017), Open University; FairEdu version | gender × deprivation decile (20) |
| Law School | LSAC (Wightman, 1998) | race × sex (4) |
| Adult | Becker & Kohavi (1996), UCI | race × gender (4) |
| COMPAS | ProPublica (Angwin et al., 2016) | race × sex (4) |

`data/raw/trung/` holds the fixed train/test files of the FairEdu repository (see `SOURCE.txt`). Please cite the original sources when using the data.

## Known limitations

* Generators use library defaults (no tuning); one fixed train/test split per dataset.
* LLM results use one model (Claude Haiku 5.5); LLM runs were evaluated with the random forest only and not run on Adult.
* The cached LLM requests/responses (`results_llm/llm_cache/`, ~20k files) are not included here; they will be archived with the paper's data DOI. Without them, LLM runs regenerate new samples through the API (results are expected to differ slightly).

## Citation

```
@misc{fairedubench2026,
  title  = {FairEdu-Bench: a benchmark of synthetic data generators for fair learning analytics},
  year   = {2026},
  note   = {Manuscript in preparation. Code and data: https://github.com/anhn/fairsynbench}
}
```
