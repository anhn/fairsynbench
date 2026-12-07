"""Dataset specifications and loading.

Every dataset is reduced to:
  * a DataFrame with a binary integer target column ``y`` (1 = positive outcome),
  * a list of *source* columns that generators are allowed to model,
  * a list of *derived* columns that are recomputed from source columns
    AFTER generation (fix for the derived-attribute inconsistency found in the
    original draft: generators never see derived columns),
  * the sensitive attributes whose cross product forms the intersectional groups.

Train/test splits are created once per dataset with a fixed split seed and
written to ``data/splits/<name>/{train,test}.csv`` so every generator and every
seed sees exactly the same real data.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
SPLITS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "splits")


@dataclass
class DatasetSpec:
    name: str
    domain: str  # "education" or "external"
    loader: Callable[[], pd.DataFrame]  # returns source columns + y
    sensitive: list  # columns (source or derived) crossed into groups
    categorical: list  # categorical source columns (y is handled separately)
    derive: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None
    derived_cols: list = field(default_factory=list)
    test_size: float = 0.15
    note: str = ""
    # fixed (train_file, test_file) under data/raw; if set, no new split is made
    fixed_split: Optional[tuple] = None
    # dataset-specific repair of generated rows: f(out, train) -> (out, n_rows_changed)
    repair: Optional[Callable] = None
    # plain-language meaning of y=1 and short column notes, used in LLM prompts
    label_meaning: str = ""
    column_notes: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def apply_derived(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.derive is None:
            return df
        return self.derive(df.copy())

    def group_labels(self, df: pd.DataFrame) -> pd.Series:
        """Intersectional group label, e.g. 'F|low'."""
        full = self.apply_derived(df) if any(c not in df for c in self.sensitive) else df
        return full[self.sensitive].astype(str).agg("|".join, axis=1)


# ----------------------------------------------------------------------
# Loaders. Each returns a DataFrame of source columns + integer y.
# ----------------------------------------------------------------------

def _read(fname: str) -> pd.DataFrame:
    path = os.path.join(RAW, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. See README section 'Datasets' for where to get it."
        )
    return pd.read_csv(path)


def _student(fname: str) -> pd.DataFrame:
    d = _read(fname)
    d["y"] = (d.pop("class") == "High").astype(int)
    return d


def _student_derive(d: pd.DataFrame) -> pd.DataFrame:
    # Same rules as the original pipeline, but applied after generation.
    pe = pd.to_numeric(d["Medu"], errors="coerce").fillna(0) + pd.to_numeric(
        d["Fedu"], errors="coerce"
    ).fillna(0)
    d["parent_edu_group"] = np.where(pe <= 4, "low", np.where(pe <= 6, "mid", "high"))
    age = pd.to_numeric(d["age"], errors="coerce")
    d["age_group"] = np.where(age <= 16, "<=16", np.where(age <= 18, "17-18", "19+"))
    return d


STUDENT_CAT = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic",
]


def _oulad() -> pd.DataFrame:
    d = _read("oulad_clean.csv").drop(columns=["id_student"])
    d["y"] = (d.pop("final_result") == "Pass").astype(int)
    return d


def _oulad_derive(d: pd.DataFrame) -> pd.DataFrame:
    # 10 IMD deciles x 2 genders gives 20 groups, several tiny on test.
    # Coarsen to terciles of deprivation for the fairness groups.
    band = d["imd_band"].astype(str).str.extract(r"^(\d+)")[0].astype(float)
    d["imd_group"] = np.where(band < 30, "most_deprived", np.where(band < 70, "middle", "least_deprived"))
    return d


def _law() -> pd.DataFrame:
    d = _read("law_school_clean.csv")
    d["y"] = d.pop("pass_bar").astype(int)
    d["male"] = d["male"].astype(int).map({1: "M", 0: "F"})
    d["fulltime"] = d["fulltime"].astype(int).astype(str)
    d["tier"] = d["tier"].astype(int).astype(str)
    return d


def _adult() -> pd.DataFrame:
    d = _read("adult-clean.csv").drop(columns=["fnlwgt", "education"])
    d["y"] = d.pop("Class-label").astype(int)
    d["race"] = np.where(d["race"] == "White", "White", "Non-White")
    return d


def _compas() -> pd.DataFrame:
    d = _read("compas-scores-two-years_clean.csv")
    keep = ["sex", "age", "race", "juv_fel_count", "juv_misd_count", "juv_other_count",
            "priors_count", "c_charge_degree", "two_year_recid"]
    d = d[keep].copy()
    d = d[d["race"].isin(["African-American", "Caucasian"])]
    d["y"] = (1 - d.pop("two_year_recid")).astype(int)  # positive = no recidivism
    return d


def _dropout() -> pd.DataFrame:
    """Predict Students' Dropout and Academic Success (Realinho et al., 2022).

    Not redistributable from here: put the UCI/Kaggle CSV at data/raw/dropout.csv
    (semicolon-separated original is accepted).
    """
    path = os.path.join(RAW, "dropout.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    d = pd.read_csv(path, sep=None, engine="python")
    d.columns = [c.strip().replace("\t", " ") for c in d.columns]
    tcol = "Target" if "Target" in d else d.columns[-1]
    d = d[d[tcol] != "Enrolled"].copy()
    d["y"] = (d.pop(tcol) == "Graduate").astype(int)
    for c in ["Gender", "Scholarship holder", "Debtor", "Displaced", "International"]:
        if c in d:
            d[c] = d[c].astype(str)
    return d



# ----------------------------------------------------------------------
# Trung's processed datasets (github.com/trungdq25/FairEdu_Benchmark, data/).
# Fixed train/test files; label column "Probability" renamed to y.
# Column typing follows his NOMINAL_INT_COLUMNS / NUMERIC_INT_COLUMNS rules:
# integer codes are categories unless listed as genuine quantities.
# ----------------------------------------------------------------------

TRUNG_PERF_CAT = ["sex", "health", "Medu", "Fedu", "traveltime", "studytime", "failures",
                  "famrel", "freetime", "goout", "Dalc", "Walc", "schoolsup", "famsup", "paid",
                  "activities", "nursery", "higher", "internet", "romantic"]
TRUNG_OULAD_CAT = ["gender", "disability", "region", "imd_band", "age_band"]
TRUNG_DROP_NUMERIC = {"Application order", "Age at enrollment", "Unemployment rate",
                      "Inflation rate", "GDP"} | {
    f"Curricular units {sem} sem ({fld})" for sem in ("1st", "2nd")
    for fld in ("credited", "enrolled", "evaluations", "approved", "without evaluations", "grade")}


def _trung_columns(fname):
    d = pd.read_csv(os.path.join(RAW, "trung", fname), nrows=1)
    return [c for c in d.columns if c != "Probability"]


def _trung_perf_derive(d: pd.DataFrame) -> pd.DataFrame:
    # Trung's thresholds: Medu+Fedu <=3 low, 4-6 mid, >=7 high; age <=16, 17, >=18
    pe = pd.to_numeric(d["Medu"], errors="coerce") + pd.to_numeric(d["Fedu"], errors="coerce")
    d["parent_edu_group"] = np.where(pe <= 3, "low", np.where(pe <= 6, "mid", "high"))
    age = pd.to_numeric(d["age"], errors="coerce")
    d["age_group"] = np.where(age <= 16, "<=16", np.where(age == 17, "17", ">=18"))
    return d


MACRO_TRIPLE = ["Unemployment rate", "Inflation rate", "GDP"]


def _trung_dropout_repair(out: pd.DataFrame, train: pd.DataFrame):
    """Trung's domain rules for Dropout, applied to generated rows:
    (1) the macro-economic triple must be one observed in TRAIN (nearest, scaled);
    (2) approved and credited units <= enrolled; grade = 0 when nothing approved."""
    out = out.copy()
    before = out.copy()
    known = train[MACRO_TRIPLE].drop_duplicates().to_numpy(float)
    vals = out[MACRO_TRIPLE].to_numpy(float)
    scale = np.array(train[MACRO_TRIPLE].std(ddof=0).to_numpy(float), copy=True)
    scale[~np.isfinite(scale) | (scale < 1e-9)] = 1.0
    dist = (((vals[:, None, :] - known[None, :, :]) / scale) ** 2).sum(axis=2)
    out[MACRO_TRIPLE] = known[dist.argmin(axis=1)]
    for sem in ("1st", "2nd"):
        pre = f"Curricular units {sem} sem"
        en = out[f"{pre} (enrolled)"].to_numpy()
        for fld in ("approved", "credited"):
            c = f"{pre} ({fld})"
            out[c] = np.minimum(out[c].to_numpy(), en).astype(out[c].dtype)
        out.loc[out[f"{pre} (approved)"] == 0, f"{pre} (grade)"] = 0.0
    changed = ~np.isclose(before.select_dtypes("number").to_numpy(float),
                          out.select_dtypes("number").to_numpy(float)).all(axis=1)
    return out, int(changed.sum())

DATASETS: dict[str, DatasetSpec] = {
    "trung_performance": DatasetSpec(
        "trung_performance", "education", None,
        sensitive=["sex", "parent_edu_group"], categorical=TRUNG_PERF_CAT,
        derive=_trung_perf_derive, derived_cols=["parent_edu_group", "age_group"],
        fixed_split=("train_student_performance.csv", "test_student_performance.csv"),
        label_meaning="1 = high final grade in the course (better outcome); 0 = low final grade",
        column_notes={"sex": "binary code 0/1 (mapping undocumented)",
                      "Medu": "mother's education 0-4", "Fedu": "father's education 0-4",
                      "failures": "number of past class failures", "absences": "number of absences",
                      "G1": "first-period grade 0-20", "G2": "second-period grade 0-20",
                      "health": "binary code 0/1 (meaning undocumented)"},
        note="Trung's processed UCI Student Performance, Math + Portuguese merged (1,044 rows). "
             "Same students can appear in both courses.",
    ),
    "trung_oulad": DatasetSpec(
        "trung_oulad", "education", None,
        sensitive=["gender", "imd_band"], categorical=TRUNG_OULAD_CAT,
        fixed_split=("train_student_oulad.csv", "test_student_oulad.csv"),
        label_meaning="1 = passed the module (Pass or Distinction); 0 = Fail or Withdrawn",
        column_notes={"gender": "binary code 0/1", "disability": "binary code 0/1",
                      "imd_band": "deprivation decile of home area (0-10% = most deprived)",
                      "studied_credits": "credits studied"},
        note="Trung's processed OULAD studentInfo: only 6 features, 76% duplicate train rows, "
             "91% of test rows identical to a train row. Weak task; read gaps with care.",
    ),
    "trung_dropout": DatasetSpec(
        "trung_dropout", "education", None,
        sensitive=["Gender", "Scholarship holder"], categorical=[],  # filled below
        fixed_split=("train_student_dropout.csv", "test_student_dropout.csv"),
        repair=_trung_dropout_repair,
        label_meaning="1 = graduated (better outcome); 0 = dropped out or still enrolled",
        column_notes={"Gender": "binary code 0/1", "Scholarship holder": "1 = yes",
                      "Debtor": "1 = yes", "Tuition fees up to date": "1 = yes",
                      "Curricular units 2nd sem (approved)": "units passed in 2nd semester",
                      "Course": "programme code", "Unemployment rate": "national rate at enrolment, %"},
        note="Trung's processed UCI Dropout (4,424 rows, Enrolled kept as 0).",
    ),
    "student_por": DatasetSpec(
        "student_por", "education", lambda: _student("student_por_new.csv"),
        sensitive=["sex", "parent_edu_group"], categorical=STUDENT_CAT,
        derive=_student_derive, derived_cols=["parent_edu_group", "age_group"],
        note="UCI Student Performance, Portuguese course (Cortez & Silva 2008).",
    ),
    "student_mat": DatasetSpec(
        "student_mat", "education", lambda: _student("student_mat_new.csv"),
        sensitive=["sex", "parent_edu_group"], categorical=STUDENT_CAT,
        derive=_student_derive, derived_cols=["parent_edu_group", "age_group"],
        note="UCI Student Performance, Math course.",
    ),
    "oulad": DatasetSpec(
        "oulad", "education", _oulad,
        sensitive=["gender", "imd_group"],
        categorical=["code_module", "code_presentation", "gender", "region",
                     "highest_education", "imd_band", "age_band", "disability"],
        derive=_oulad_derive, derived_cols=["imd_group"],
        note="Open University Learning Analytics (Kuzilek et al. 2017), Le Quy et al. cleaned version.",
    ),
    "law_school": DatasetSpec(
        "law_school", "education", _law,
        sensitive=["race", "male"], categorical=["race", "male", "fulltime", "tier"],
        note="LSAC bar passage study.",
        label_meaning="1 = passed the bar exam, 0 = did not pass",
        column_notes={"decile1b": "law-school class-rank decile after year 1 (1 = lowest, 10 = highest)",
                      "decile3": "law-school class-rank decile after year 3",
                      "lsat": "LSAT admission test score",
                      "ugpa": "undergraduate GPA (0-4)",
                      "zfygpa": "standardised first-year law-school GPA",
                      "zgpa": "standardised cumulative law-school GPA",
                      "fulltime": "1 = full-time student, 2 = part-time",
                      "fam_inc": "family income quintile (1 = lowest, 5 = highest)",
                      "male": "sex (F or M)",
                      "tier": "law-school tier (1 = lowest, 6 = highest)",
                      "race": "White or Non-White"},
    ),
    "dropout": DatasetSpec(
        "dropout", "education", _dropout,
        sensitive=["Gender", "Scholarship holder"],
        categorical=["Gender", "Scholarship holder", "Debtor", "Displaced", "International"],
        note="Realinho et al. 2022; graduate vs dropout, 'Enrolled' removed.",
    ),
    "adult": DatasetSpec(
        "adult", "external", _adult, sensitive=["race", "gender"],
        categorical=["workclass", "marital-status", "occupation", "relationship",
                     "race", "gender", "native-country"],
        note="UCI Adult, external anchor.",
    ),
    "compas": DatasetSpec(
        "compas", "external", _compas, sensitive=["race", "sex"],
        categorical=["sex", "race", "c_charge_degree"],
        note="ProPublica COMPAS, two races, external anchor.",
        label_meaning="1 = did not reoffend within two years, 0 = reoffended",
        column_notes={"sex": "Male or Female", "age": "age in years",
                      "race": "African-American or Caucasian",
                      "juv_fel_count": "number of juvenile felonies",
                      "juv_misd_count": "number of juvenile misdemeanours",
                      "juv_other_count": "number of other juvenile offences",
                      "priors_count": "number of prior adult offences",
                      "c_charge_degree": "current charge: F = felony, M = misdemeanour"},
    ),
}


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_split(name: str, split_seed: int = 0, max_train_rows: Optional[int] = None,
               drop_columns: Optional[list] = None):
    """Return (spec, train, test). Splits are cached on disk and reused.

    ``max_train_rows`` subsamples the training set *identically for every method*
    (the original pipeline capped only some generators at 5,000 rows).
    """
    spec = DATASETS[name]
    out = os.path.join(SPLITS, name)
    tr_p, te_p = os.path.join(out, "train.csv"), os.path.join(out, "test.csv")
    if spec.fixed_split and not (os.path.exists(tr_p) and os.path.exists(te_p)):
        os.makedirs(out, exist_ok=True)
        for src, dst in zip(spec.fixed_split, (tr_p, te_p)):
            path = os.path.join(RAW, "trung", src)
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            d = pd.read_csv(path).rename(columns={"Probability": "y"})
            d["y"] = d["y"].astype(int)
            d.to_csv(dst, index=False)
    if not (os.path.exists(tr_p) and os.path.exists(te_p)):
        d = spec.loader()
        d = d.dropna().reset_index(drop=True)
        strat = d["y"].astype(str) + "|" + spec.group_labels(d)
        # rare strata cannot be stratified; fall back to label only
        if strat.value_counts().min() < 2:
            strat = d["y"]
        tr, te = train_test_split(d, test_size=spec.test_size, random_state=split_seed, stratify=strat)
        os.makedirs(out, exist_ok=True)
        tr.to_csv(tr_p, index=False)
        te.to_csv(te_p, index=False)
    tr = pd.read_csv(tr_p)
    te = pd.read_csv(te_p)
    if drop_columns:  # e.g. G1, G2 for Student Performance; same rows, fewer features
        tr = tr.drop(columns=[c for c in drop_columns if c in tr])
        te = te.drop(columns=[c for c in drop_columns if c in te])
    for c in spec.categorical:
        if c in tr:
            tr[c] = tr[c].astype(str)
            te[c] = te[c].astype(str)
    if max_train_rows and len(tr) > max_train_rows:
        tr = tr.sample(max_train_rows, random_state=split_seed).reset_index(drop=True)
    return spec, tr, te


def source_columns(spec: DatasetSpec, df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in spec.derived_cols]


# Dropout: every integer column is a category code unless it is a quantity
DATASETS["trung_dropout"].categorical = [
    c for c in (_trung_columns("train_student_dropout.csv")
                if os.path.exists(os.path.join(RAW, "trung", "train_student_dropout.csv")) else [])
    if c not in TRUNG_DROP_NUMERIC]
