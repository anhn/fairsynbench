"""Compatibility shims so synthcity 0.2.12 imports on new PyTorch/torchvision.

synthcity loads tsai -> fastai at import time (for time-series models that
FairEdu-Bench never uses). Old fastai imports `torchvision.models.utils`,
which newer torchvision removed. We provide that tiny module from torch.hub.
Harmless on the pinned (old) environment: the real module exists there.
"""
import sys
import types

try:
    import torchvision.models.utils  # noqa: F401  (old torchvision: nothing to do)
except Exception:
    try:
        import torch.hub
        mod = types.ModuleType("torchvision.models.utils")
        mod.load_state_dict_from_url = torch.hub.load_state_dict_from_url
        sys.modules["torchvision.models.utils"] = mod
    except Exception:
        pass

# numpy 2 removed a few aliases that synthcity 0.2.12 still imports
# (needed on Windows ARM64, where only numpy >= 2.3 has ready-made builds).
import numpy as _np

for _old, _new in [("trapz", "trapezoid"), ("product", "prod"), ("cumproduct", "cumprod"),
                   ("sometrue", "any"), ("alltrue", "all"), ("in1d", "isin"),
                   ("row_stack", "vstack")]:
    if not hasattr(_np, _old) and hasattr(_np, _new):
        setattr(_np, _old, getattr(_np, _new))
for _old, _new in [("NaN", "nan"), ("NAN", "nan"), ("Inf", "inf"), ("Infinity", "inf"),
                   ("PINF", "inf"), ("NINF", None), ("float_", "float64"), ("complex_", "complex128"),
                   ("unicode_", "str_"), ("string_", "bytes_")]:
    if not hasattr(_np, _old):
        if _new is None:
            setattr(_np, _old, -_np.inf)
        elif hasattr(_np, _new):
            setattr(_np, _old, getattr(_np, _new))

# pgmpy (Bayesian network) imports google.generativeai at start-up for an
# optional LLM feature we never call. Where that package cannot load (no
# grpcio build on Windows ARM64), provide an empty stand-in.
try:
    import google.generativeai  # noqa: F401
except Exception:
    for _k in [k for k in sys.modules if k == "google.generativeai" or k.startswith("google.generativeai.")]:
        del sys.modules[_k]
    _genai = types.ModuleType("google.generativeai")
    def _unavailable(*a, **k):
        raise RuntimeError("google.generativeai is not available in this environment")
    _genai.configure = _unavailable
    _genai.GenerativeModel = _unavailable
    sys.modules["google.generativeai"] = _genai


def to_object_strings(df):
    """pandas 3 stores text as the new 'str' dtype, which synthcity 0.2.12
    rejects. Convert text columns to plain object dtype before synthcity."""
    import pandas as pd
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_string_dtype(out[c]) and not pd.api.types.is_object_dtype(out[c]):
            out[c] = out[c].astype(object)
    return out

# numpy >= 2.4 no longer sums generators; synthcity 0.2.12 does
# np.sum(x for x in ...) when counting features (RTVAE, DECAF).
if not getattr(_np.sum, "_fairbench_patched", False):
    _orig_sum = _np.sum

    def _sum(a, *args, **kwargs):
        if isinstance(a, types.GeneratorType):
            a = list(a)
        return _orig_sum(a, *args, **kwargs)

    _sum._fairbench_patched = True
    _np.sum = _sum


def patch_arfpy():
    """pandas 3 dropped integer *position* fallback on a labelled Series;
    arfpy reads self.factor_cols[j] by position. Restore that for arfpy only."""
    try:
        import pandas as pd
        import arfpy.arf as _arf
    except Exception:
        return
    if getattr(_arf.arf.__init__, "_fairbench_patched", False):
        return

    class _PosSeries(pd.Series):
        @property
        def _constructor(self):
            return _PosSeries

        def __getitem__(self, key):
            try:
                return super().__getitem__(key)
            except KeyError:
                if isinstance(key, (int, _np.integer)):
                    return self.iloc[int(key)]
                raise

    _orig_init = _arf.arf.__init__

    def _init(self, *a, **k):
        _orig_init(self, *a, **k)
        self.factor_cols = _PosSeries(self.factor_cols)

    _init._fairbench_patched = True
    _arf.arf.__init__ = _init
