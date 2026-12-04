import numpy as np
from galaxy46r2.learning import features as old_features, scores as old_scores
from .experiment import result, value

def matrix(parent, aa, enriched=False):
    loader = lambda a: result(parent['query'], a, 'probe')
    x = np.asarray([old_features(parent, a, aa[0], loader) for a in aa], dtype=np.float32)
    if not enriched: return x
    v = np.asarray([value(parent['query'], a, 'probe') for a in aa])
    sp = np.asarray([[0.]*6 if a['program'] is None else a['spatial']['mean'] for a in aa])
    sp = sp/(1+abs(sp))
    rank = np.asarray([np.mean(v < z)+.5*np.mean(v == z) for z in v])
    relative = np.stack([v, v-v.mean(), v-v.max(), v-v[0], rank], axis=1)
    out = np.concatenate([x, sp, relative], axis=1).astype(np.float32)
    if out.shape != (len(aa), 333) or not np.isfinite(out).all():
        raise ValueError('enriched feature contract')
    return out

def legacy_scores(parent, aa, kind):
    return old_scores(parent, aa, aa[0], kind, lambda a: result(parent['query'], a, 'probe'))
