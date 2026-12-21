"""Multiple-comparison corrections, implemented directly (no statsmodels).

A NaN p-value (an untestable row) is left out of the family: the correction runs over the
finite p-values with m = their count, and the NaN row keeps a NaN q. `correct` also returns
how many rows were left out, so callers can write it next to the q-values.
"""

from __future__ import annotations

import numpy as np


def _over_finite(p, adjust) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = adjust(p[ok])
    return out


def _bh(p: np.ndarray) -> np.ndarray:
    m = p.size
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def _holm(p: np.ndarray) -> np.ndarray:
    m = p.size
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def benjamini_hochberg(p) -> np.ndarray:
    """BH step-up FDR-adjusted p-values (q-values), valid under independence / PRDS."""
    return _over_finite(p, _bh)


def holm(p) -> np.ndarray:
    """Holm step-down FWER-adjusted p-values."""
    return _over_finite(p, _holm)


def n_dropped(p) -> int:
    """Rows of a family left out of the correction because their p-value is not finite."""
    return int((~np.isfinite(np.asarray(p, dtype=float))).sum())


def correct(p) -> tuple[np.ndarray, np.ndarray, int]:
    """(BH q, Holm p, number of NaN p-values left out) for one family."""
    return benjamini_hochberg(p), holm(p), n_dropped(p)
