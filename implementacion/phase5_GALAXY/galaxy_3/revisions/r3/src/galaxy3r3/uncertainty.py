import math

import numpy as np


def grouped_radius(group_residuals, coverage=0.9):
    """Finite-sample rank without silently clipping an unattainable quantile."""
    if not 0 < coverage < 1:
        raise ValueError("coverage must be in (0, 1)")
    maxima = []
    for residuals in group_residuals:
        values = np.asarray(residuals, dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("calibration requires nonempty finite groups")
        maxima.append(float(np.abs(values).max()))
    rank = math.ceil((len(maxima) + 1) * coverage)
    if rank > len(maxima):
        return {"radius": None, "groups": len(maxima), "reason": "INSUFFICIENT_FINITE_QUANTILE"}
    return {"radius": sorted(maxima)[rank - 1], "groups": len(maxima), "reason": None}


def support_distance(features, names, center, scale):
    if any(n.startswith("d_") for n in names):
        raise ValueError("future lesion cannot inform acquisition support")
    values = np.asarray([features[n] for n in names], dtype=float)
    center, scale = np.asarray(center), np.asarray(scale)
    if values.shape != center.shape or values.shape != scale.shape:
        raise ValueError("support geometry shape mismatch")
    if not all(np.isfinite(v).all() for v in (values, center, scale)) or (scale <= 0).any():
        raise ValueError("invalid support geometry")
    return float(np.max(np.abs((values - center) / scale)))


class SupportGeometry:
    """Separate unseen constants from continuous distances; no universal OOD guarantee."""

    def __init__(self, names, center, scale, calibration_features):
        self.names, self.center, self.scale = names, np.asarray(center), np.asarray(scale)
        if not names or not calibration_features or any(n.startswith("d_") for n in names):
            raise ValueError("predecision names and calibration support required")
        support_distance(calibration_features[0], names, center, scale)
        self.varying = self.scale > 1.000001e-6
        self.constant_tolerance = 1e-5
        scores = [self.score(f) for f in calibration_features]
        self.limit = max(5.0, float(np.quantile([s["distance"] for s in scores], 0.95)))
        self.calibration_novel_rows = sum(bool(s["novel_constant_features"]) for s in scores)

    def score(self, features):
        support_distance(features, self.names, self.center, self.scale)  # Shape/finite checks.
        x = np.asarray([features[n] for n in self.names])
        changes = np.abs(x - self.center)
        novelty = [
            self.names[i]
            for i in np.flatnonzero((~self.varying) & (changes > self.constant_tolerance))
        ]
        distance = (
            float(np.max(changes[self.varying] / self.scale[self.varying]))
            if self.varying.any()
            else 0.0
        )
        return {"distance": distance, "novel_constant_features": novelty}

    def status(self, features):
        value = self.score(features)
        return {
            **value,
            "limit": self.limit,
            "ood": bool(value["novel_constant_features"]) or value["distance"] > self.limit,
        }
