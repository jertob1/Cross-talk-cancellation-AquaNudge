"""Small analysis helpers shared by the result scripts."""
import numpy as np


def smooth_power(f, P, octaves=1 / 6, weight=None):
    """Fractional-octave average of a power spectrum P (nf,). weight (0/1) skips masked bins."""
    w = np.ones_like(P) if weight is None else weight.astype(float)
    cs = np.concatenate([[0], np.cumsum(np.nan_to_num(P) * w)])
    cw = np.concatenate([[0], np.cumsum(w)])
    lo = np.searchsorted(f, f * 2 ** (-octaves / 2))
    hi = np.maximum(np.searchsorted(f, f * 2 ** (octaves / 2), side="right"), lo + 1)
    n = cw[hi] - cw[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)
