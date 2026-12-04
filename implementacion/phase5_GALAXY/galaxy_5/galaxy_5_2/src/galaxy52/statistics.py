"""Integer paired counts before division: zero stays zero."""
import numpy as np
from .common import seed, settings

def interval(counts, denominator, *, tag, replicates=None):
    a = np.asarray(counts)
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError('exact integer counts required')
    if len(a) == 0 or denominator <= 0:
        raise ValueError('empty interval')
    rng = np.random.default_rng(seed('bootstrap', tag))
    ids = rng.integers(len(a), size=(replicates or settings()['bootstrap_replicates'], len(a)))
    sums = a[ids].sum(1)
    lo, hi = np.quantile(sums, [.025, .975]) / (len(a)*denominator)
    return dict(mean=float(a.sum()/(len(a)*denominator)), ci95=[float(lo), float(hi)],
                n=len(a), denominator_per_context=denominator, draws=len(ids),
                draws_at_or_below_zero=int((sums <= 0).sum()))
