"""LLM-based generators (optional; need an API key).

Provider: Claude API by default (FAIRBENCH_LLM_PROVIDER=anthropic). The key is
read from ANTHROPIC_API_KEY, or from a `.env` file in the project folder with a
line `ANTHROPIC_API_KEY=sk-ant-...`. OpenAI is still supported
(FAIRBENCH_LLM_PROVIDER=openai, OPENAI_API_KEY).

Rows are requested through a forced tool call whose input schema is the table
schema (enums for categorical columns), so the reply is structured JSON. Any
value that still falls outside the schema is repaired afterwards and counted
in `repaired_share`.

Three variants:

  LLM_EXT       schema + label rate + k random train examples
  LLM_EXT_FAIR  as LLM_EXT + an instruction describing intersectional groups
                and asking not to amplify disadvantage (the original draft's idea)
  LLM_NOSEM     ablation: the original draft's prompt style. The label column is
                shown as "Probability", and the prompt gives no label meaning and no
                column meanings (only the schema and examples).
  LLM_EPIC      EPIC-style (Kim et al. 2024): examples are balanced per
                intersectional group x label, and each batch asks for rows of
                one named group/label cell, cycling over cells so group/label
                proportions in the output follow the real train proportions.

Every request/response is cached on disk (keyed by prompt hash), and token
usage is logged per call, so resumed runs neither repeat nor lose cost data.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_dotenv():
    """Minimal .env reader: KEY=VALUE lines in <project>/.env, no overrides."""
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
PROVIDER = os.environ.get("FAIRBENCH_LLM_PROVIDER", "anthropic").lower()
MAX_TOKENS = int(os.environ.get("FAIRBENCH_LLM_MAX_TOKENS", "16000"))
PARALLEL = int(os.environ.get("FAIRBENCH_LLM_PARALLEL", "8"))
MODEL = os.environ.get("FAIRBENCH_LLM_MODEL",
                       "claude-haiku-5-5" if PROVIDER == "anthropic" else "gpt-4o-mini")


def _schema(df: pd.DataFrame, cat_cols: list, n: int) -> dict:
    props = {}
    for c in df.columns:
        if c in cat_cols or c == "y":
            vals = sorted(df[c].astype(str).unique().tolist())
            props[c] = {"type": "string", "enum": vals}
        elif pd.api.types.is_integer_dtype(df[c]):
            props[c] = {"type": "integer"}
        else:
            props[c] = {"type": "number"}
    row = {"type": "object", "properties": props, "required": list(df.columns),
           "additionalProperties": False}
    return {"name": "rows", "strict": True, "schema": {
        "type": "object", "properties": {"rows": {"type": "array", "items": row}},
        "required": ["rows"], "additionalProperties": False}}


def _describe(df: pd.DataFrame, cat_cols: list) -> str:
    lines = []
    for c in df.columns:
        if c in cat_cols or c == "y":
            vc = df[c].astype(str).value_counts(normalize=True).round(3).head(12).to_dict()
            lines.append(f"- {c}: categorical, frequencies {vc}")
        else:
            q = df[c].quantile([0, .25, .5, .75, 1]).round(3).tolist()
            lines.append(f"- {c}: numeric, min/q1/median/q3/max {q}")
    return "\n".join(lines)


class LLMGenerator:
    def __init__(self, variant, cat_cols, groups_fn, sensitive, batch_rows=20, k_examples=20,
                 label_meaning="", column_notes=None, domain="education",
                 cache_dir="results/llm_cache", seed=0, temperature=1.0):
        if PROVIDER == "anthropic":
            import anthropic  # imported lazily so the rest runs without it
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY not set (env or .env); LLM methods skipped.")
            self.client = anthropic.Anthropic(max_retries=5)
        else:
            from openai import OpenAI
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY not set; LLM methods skipped.")
            self.client = OpenAI()
        self.variant, self.cat_cols, self.groups_fn = variant, cat_cols, groups_fn
        self.sensitive, self.batch_rows, self.k = sensitive, batch_rows, k_examples
        self.cache_dir, self.seed, self.temperature = cache_dir, seed, temperature
        self.label_meaning, self.column_notes = label_meaning, column_notes or {}
        # education datasets keep the original wording, so their prompts and cache keys
        # are unchanged; other domains (COMPAS, Adult) get neutral wording
        self.edu = str(domain).startswith("education")
        self.usage = {"provider": PROVIDER, "model": MODEL,
                      "temperature": "model default" if PROVIDER == "anthropic" else temperature,
                      "prompt_tokens": 0,
                      "completion_tokens": 0, "calls": 0, "cached_calls": 0}
        os.makedirs(cache_dir, exist_ok=True)
        import threading
        self._lock = threading.Lock()

    def fit(self, df: pd.DataFrame):
        self.train = df.reset_index(drop=True)
        self.groups = self.groups_fn(self.train)
        # what the model sees: for LLM_NOSEM the label is called "Probability"
        self.label_name = "Probability" if self.variant == "LLM_NOSEM" else "y"
        self.view = self.train.rename(columns={"y": self.label_name})
        cats = [c for c in self.cat_cols] + [self.label_name]
        self.schema = _schema(self.view, cats, self.batch_rows)
        self.desc = _describe(self.view, cats)
        return self

    # --------------------------------------------------------------
    def _call(self, system: str, user: str, tag: str) -> list:
        key = hashlib.sha256(json.dumps([PROVIDER, MODEL, system, user, self.temperature, tag]).encode()).hexdigest()
        path = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(path):
            with open(path) as f:
                rec = json.load(f)
            with self._lock:
                self.usage["cached_calls"] += 1
        else:
            for attempt in range(5):
                try:
                    rec = self._request(system, user)
                    break
                except (TypeError, ValueError, KeyError, AttributeError):
                    raise  # programming or SDK-interface errors: retrying cannot help
                except Exception as e:  # rate limits, overload, network errors
                    status = getattr(e, "status_code", None)
                    if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                        # no credit, bad key, bad request: retrying cannot help
                        raise
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt * 5)
            with open(path, "w") as f:
                json.dump(rec, f)
        # usage is counted for cached calls too, so totals reflect the full run's cost
        with self._lock:
            self.usage["prompt_tokens"] += rec["prompt_tokens"]
            self.usage["completion_tokens"] += rec["completion_tokens"]
            self.usage["calls"] += 1
        try:
            rows = json.loads(rec["content"])["rows"]
        except Exception:
            return []
        if isinstance(rows, str):  # model sometimes returns the array as a JSON string
            try:
                rows = json.loads(rows)
            except Exception:
                return []
        out = []
        for r in rows if isinstance(rows, list) else []:
            if isinstance(r, str):  # a row sent as a JSON string
                try:
                    r = json.loads(r)
                except Exception:
                    continue
            if isinstance(r, dict):
                out.append(r)
        return out

    def _request(self, system: str, user: str) -> dict:
        if PROVIDER == "anthropic":
            r = self.client.messages.create(
                model=MODEL, max_tokens=MAX_TOKENS, system=system,  # current SDK: no sampling settings
                messages=[{"role": "user", "content": user}],
                tools=[{"name": "emit_rows", "description": "Return the generated rows.",
                        "input_schema": self.schema["schema"]}],
                tool_choice={"type": "tool", "name": "emit_rows"},
            )
            block = next((b for b in r.content if getattr(b, "type", "") == "tool_use"), None)
            content = json.dumps(block.input) if block is not None else "{}"
            if r.stop_reason == "max_tokens":
                raise RuntimeError("reply cut off at max_tokens; lower llm_batch_rows")
            return {"content": content, "prompt_tokens": r.usage.input_tokens,
                    "completion_tokens": r.usage.output_tokens, "stop_reason": r.stop_reason}
        r = self.client.chat.completions.create(
            model=MODEL, temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": self.schema},
        )
        return {"content": r.choices[0].message.content, "prompt_tokens": r.usage.prompt_tokens,
                "completion_tokens": r.usage.completion_tokens}

    def _examples(self, rng, sub=None) -> str:
        src = self.view if sub is None else sub
        ex = src.sample(min(self.k, len(src)), random_state=int(rng.integers(1e9)))
        return ex.to_json(orient="records")

    def sample(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        system = ("You generate realistic synthetic tabular records for an education "
                  "dataset. Output only rows that satisfy the JSON schema. Do not copy "
                  "the example rows; produce new, plausible, diverse records.")
        if not self.edu:
            system = system.replace("for an education dataset", "for a dataset")
        notes = "".join(f"- {c}: {t}\n" for c, t in self.column_notes.items() if c in self.train)
        if self.variant == "LLM_NOSEM":
            notes = ""
        base = (f"Column summary of the real training data:\n{self.desc}\n"
                + (f"Column meanings:\n{notes}" if notes else "")
                + f"Target 'y' is a label, not a probability: "
                f"{self.label_meaning or '1 = positive outcome, 0 = negative outcome'}. "
                "Keep the real relationship between the features and y. Positive rate in train: "
                f"{self.train['y'].astype(int).mean():.3f}.\n")
        if self.variant == "LLM_NOSEM":  # the original draft: label name only, no meaning
            base = (f"Column summary of the real training data:\n{self.desc}\n"
                    f"Target label: Probability; approximate real train positive rate: "
                    f"{self.train['y'].astype(int).mean():.4f}\n")
        rows, b = [], 0
        cells = None
        if self.variant == "LLM_EPIC":
            key = self.groups.astype(str) + "||y=" + self.train["y"].astype(str)
            props = key.value_counts(normalize=True)
            cells = list(props.index)
            cell_p = props.values
        def make_prompt(b):
            # prompts depend only on the seed and the batch number, so they are the
            # same whether requests run one by one or in parallel (cache keys too)
            rb = np.random.default_rng([self.seed, b])
            if self.variant == "LLM_EPIC":
                cell = cells[rb.choice(len(cells), p=cell_p)]
                g, yv = cell.split("||y=")
                gvals = dict(zip(self.sensitive, g.split("|")))
                per = max(1, self.k // len(cells))
                ex = pd.concat([self.train[key == c].sample(min(per, int((key == c).sum())),
                                random_state=int(rb.integers(1e9))) for c in cells])
                return (base + f"Balanced examples (equal count per group and label):\n"
                        f"{ex.to_json(orient='records')}\n"
                        f"Generate {self.batch_rows} new rows for "
                        f"{'students' if self.edu else 'records'} with "
                        f"{gvals} and y={yv}. Keep other attributes realistic for this "
                        f"group; do not reproduce stereotypes absent from the data.")
            user = base + f"Examples:\n{self._examples(rb)}\n"
            if self.variant == "LLM_EXT_FAIR":
                user += (f"Sensitive attributes {self.sensitive} define intersectional "
                         f"groups with proportions "
                         f"{self.groups.value_counts(normalize=True).round(3).to_dict()}. "
                         "Represent every group and avoid amplifying disadvantage "
                         "between groups relative to the real data.\n")
            return user + f"Generate {self.batch_rows} new rows."

        from concurrent.futures import ThreadPoolExecutor
        b, limit = 0, 20 * (n // self.batch_rows + 1)
        while len(rows) < n and b < limit:
            need = -(-(n - len(rows)) // self.batch_rows)  # batches still needed
            ids = list(range(b, b + need))
            b += need
            prompts = [make_prompt(i) for i in ids]
            with ThreadPoolExecutor(max_workers=max(1, PARALLEL)) as pool:
                results = list(pool.map(
                    lambda a: self._call(system, a[1], f"{self.variant}-{self.seed}-{a[0]}"),
                    zip(ids, prompts)))
            for r in results:  # in batch order, so output order is reproducible
                rows += r
        out = pd.DataFrame(rows[:n])
        return out.rename(columns={self.label_name: "y"})
