import numpy as np


def normalizer(train):
    values = np.asarray(train, dtype=np.float64)
    if values.ndim != 2 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("normalization requires a finite nonempty training matrix")
    constant = np.ptp(values, axis=0) == 0
    center = values.mean(axis=0, dtype=np.float64)
    center[constant] = values[0, constant]
    variance = np.square(values - center).mean(axis=0, dtype=np.float64)
    scale = np.sqrt(variance)
    scale = np.where((~constant) & (scale > 1e-6), scale, 1.0)
    return center.astype(np.float32), scale.astype(np.float32)


def validate_effects(predictions_pp):
    values = np.asarray(predictions_pp, dtype=np.float64)
    if values.ndim < 2 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("finite three-head effect predictions required")
    invalid = (
        (abs(values[..., 0]) > 100)
        | (abs(values[..., 1]) > 200)
        | (abs(values[..., 2]) > 100)
        | (abs(values[..., 0] + values[..., 1]) > 100)
    )
    if invalid.any():
        raise ValueError(
            "physically impossible accuracy effect; abstain, never clip or deploy"
        )
    return values
