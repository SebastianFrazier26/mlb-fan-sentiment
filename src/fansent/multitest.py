"""Multiple-comparison corrections, implemented directly (no statsmodels).

An untestable row (NaN p-value) stays in its family, which keeps its planned size m, and is
scored as p = 1 (owner ruling 2026-12-21; dropping it would shrink m and loosen the
correction). `correct` also returns how many rows were untestable, so callers can write it
next to the q-values.
"""

from __future__ import annotations

import numpy as np


def _untestable_as_one(p, adjust) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.size == 0:
        return p.copy()
    return adjust(np.where(np.isfinite(p), p, 1.0))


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
    return _untestable_as_one(p, _bh)


def holm(p) -> np.ndarray:
    """Holm step-down FWER-adjusted p-values."""
    return _untestable_as_one(p, _holm)


def n_untestable(p) -> int:
    """Rows of a family scored as p = 1 because their p-value is not finite."""
    return int((~np.isfinite(np.asarray(p, dtype=float))).sum())


def correct(p) -> tuple[np.ndarray, np.ndarray, int]:
    """(BH q, Holm p, number of untestable rows scored as p = 1) for one family."""
    return benjamini_hochberg(p), holm(p), n_untestable(p)
