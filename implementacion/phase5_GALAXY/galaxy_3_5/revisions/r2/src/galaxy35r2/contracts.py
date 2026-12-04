"""Predecision-only interfaces, with explicit missingness and bounded metering."""

from dataclasses import dataclass

import numpy as np

FEATURE_VERSION = "established-dual-v1"


@dataclass
class ProbeMeter:
    organism_example_calls: int = 0
    piece_example_calls: int = 0
    backwards: int = 0

    def validate(self):
        if not (
            0 <= self.organism_example_calls <= 640
            and 0 <= self.piece_example_calls <= 1920
            and 0 <= self.backwards <= 16
        ):
            raise ValueError("predecision probe budget exceeded")
        return dict(vars(self))


def validate_features(value):
    if value["version"] != FEATURE_VERSION or len(value["candidates"]) != 4:
        raise ValueError("unknown feature schema")
    for row in value["candidates"]:
        for name, mask_name, count in (
            ("functional", "functional_mask", 16),
            ("receiver", "receiver_mask", 4),
        ):
            a, mask = np.asarray(row[name]), np.asarray(row[mask_name])
            if a.ndim != 2 or len(a) != count or mask.shape != (count,):
                raise ValueError("token shape mismatch")
            if not np.isfinite(a).all() or not np.isin(mask, [0, 1]).all():
                raise ValueError("nonfinite token or missingness mask")
        if not np.isfinite(row["gradients"]).all():
            raise ValueError("invalid gradient descriptor")
    ProbeMeter(**value["meter"]).validate()
    if value["optimizer_steps"] != 0 or value["outer_panels_used"]:
        raise ValueError("postdecision information in probe contract")


def validate_effects(predictions_pp):
    values = np.asarray(predictions_pp, dtype=np.float64)
    if values.ndim < 2 or values.shape[-1] != 2 or not np.isfinite(values).all():
        raise ValueError("finite E margins B/A required")
    if (abs(values) > 100).any():
        raise ValueError("physically impossible E accuracy effect; abstain")
    return values
