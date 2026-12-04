import numpy as np
from galaxy2_r14.core import verified_from

from galaxy3.catalog import structural_signature


def compare_programs(left, right):
    a, b = verified_from(left), verified_from(right)
    exact = (a.canonical.canonical_json, a.verification_policy_sha256) == (
        b.canonical.canonical_json,
        b.verification_policy_sha256,
    )
    return {
        "exact_canonical_program_match": exact,
        "same_operation_signature": structural_signature(left["genome"])
        == structural_signature(right["genome"]),
        "safe_to_merge_trained_instances": False,
        "interpretation": "PROGRAM_IDENTITY_NOT_WEIGHTS_STATE_OR_LINEAGE_IDENTITY",
    }


class FunctionalIndex:
    """Descriptive neighbors, never semantic deduplication or a learned selector."""

    def __init__(self, references):
        if not references or len({r["id"] for r in references}) != len(references):
            raise ValueError("nonempty references with unique occurrence IDs required")
        if any(r["partition"] != "development" for r in references):
            raise ValueError("index normalization must use development only")
        self.references = references
        self.names = sorted(references[0]["features"])
        if not self.names or any(not n.startswith(("p_", "s_")) for n in self.names):
            raise ValueError("only structural and universal functional descriptors allowed")
        if any(set(r["features"]) != set(self.names) for r in references):
            raise ValueError("inconsistent descriptor schema")
        x = np.asarray([[r["features"][n] for n in self.names] for r in references])
        if not np.isfinite(x).all():
            raise ValueError("nonfinite descriptor")
        self.center, self.scale = x.mean(0), x.std(0).clip(1e-6)
        self.embedding = (x - self.center) / self.scale

    def neighbors(self, features, k=5):
        if set(features) != set(self.names) or not isinstance(k, int) or k < 1:
            raise ValueError("invalid query schema or neighbor count")
        x = np.asarray([features[n] for n in self.names])
        if not np.isfinite(x).all():
            raise ValueError("nonfinite query")
        distances = np.linalg.norm(self.embedding - (x - self.center) / self.scale, axis=1)
        order = sorted(
            range(len(distances)), key=lambda i: (distances[i], self.references[i]["id"])
        )[:k]
        return [
            {
                "id": self.references[i]["id"],
                "distance": float(distances[i]),
                "approximate_only": True,
                "delete_or_merge_allowed": False,
            }
            for i in order
        ]
