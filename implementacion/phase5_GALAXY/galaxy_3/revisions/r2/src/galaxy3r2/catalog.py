from collections import Counter

import torch
from galaxy3r1.common import verify_sources
from neurodev_galaxy2.arena import Mechanism
from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.generation import GeneKind, mutate_genome, random_genome
from neurodev_galaxy2.r2_api import Layout, verify_program
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter

from galaxy3.catalog import structural_signature
from galaxy3.common import SOURCE

from .common import ART, R1, put


@torch.inference_mode()
def fingerprint(genome):
    verified = verify_program(genome.to_program())
    samples = []
    with torch.random.fork_rng(devices=[]):
        for seed in (912701, 912702):
            rng = torch.Generator().manual_seed(seed)
            x = torch.randn(16, 8, 48, generator=rng)
            block = BatchedCheckInterpreter(verified, initialization_seed=seed)
            first = block(x, {})
            second = block(x.roll(1, 1), first.next_state)
            # The verifier canonicalizes slot names and may eliminate unused slots.
            random_state = {
                name: torch.randn(value.shape, generator=rng, dtype=value.dtype)
                for name, value in first.next_state.items()
            }
            third = block(x, random_state)
            samples += [r.output.flatten() for r in (first, second, third)]
    result = torch.cat(samples)
    if not torch.isfinite(result).all():
        raise FloatingPointError("invalid universal probe")
    return result


def distance(a, b):
    return float(
        (a.double() - b.double()).norm()
        / max(1.0, float(a.double().norm()), float(b.double().norm()))
    )


def prepare():
    verify_sources()
    path = ART / "catalog.json"
    if path.exists():
        return load_json(path)
    shapes, hashes = set(), set()
    for folder in sorted((SOURCE / "runs").iterdir()):
        if (folder / "run.json").exists():
            for event in AtlasStore(folder / "atlas").read_events():
                p = event.payload
                if event.kind == "PROPOSAL" and p.get("accepted"):
                    shapes.add(structural_signature(p["genome"]))
                    hashes.add(p["canonical_program_sha256"])
    for pieces in load_json(R1 / "artifacts/catalog.json")["selected"].values():
        for p in pieces:
            shapes.add(structural_signature(p["genome"]))
            hashes.add(p["program_sha256"])
    rejected, selected = Counter(), []
    for layout_i, layout in enumerate((Layout.SET, Layout.SEQUENCE, Layout.GRID)):
        for fold in range(4):
            prior_shapes = set(shapes)
            stratum_i = (fold + layout_i) % 4
            stateful, trainable = stratum_i >= 2, stratum_i % 2 == 1
            stratum = SearchStratum.CROSS_CALL_STATE if stateful else SearchStratum.STATELESS
            rng = torch.Generator().manual_seed(
                derived_seed("G3R2_NEIGHBORHOODS", layout.value, fold)
            )
            root = None
            for attempt in range(50000):
                g = random_genome(rng, layout=layout, stratum=stratum)
                if len(g.genes) < 4 or any(x.kind is GeneKind.LINEAR for x in g.genes) != trainable:
                    rejected["root_stratum"] += 1
                    continue
                if stateful and not any(
                    x.kind in (GeneKind.ADD_STATE, GeneKind.MULTIPLY_STATE) for x in g.genes
                ):
                    continue
                try:
                    v = verify_program(g.to_program())
                    shape = structural_signature(g.to_dict())
                    if shape in prior_shapes or v.program_sha256 in hashes:
                        rejected["historical_or_duplicate"] += 1
                        continue
                    fp = fingerprint(g)
                except (ValueError, TypeError, FloatingPointError):
                    rejected["invalid_root"] += 1
                    continue
                root, root_hash, root_fp = g, v.program_sha256, fp
                break
            if root is None:
                raise RuntimeError("root sampling exhausted without viewing task outcomes")
            family = "FRESH_ROOT_" + root_hash
            candidates, signatures = [(root, root_hash, None, attempt, 0.0)], [root_fp]
            shapes.add(structural_signature(root.to_dict()))
            hashes.add(root_hash)
            for attempt in range(50000):
                if len(candidates) == 4:
                    break
                try:
                    child, trace = mutate_genome(root, rng)
                    if len(child.genes) > 9:
                        continue
                    v = verify_program(child.to_program())
                    shape = structural_signature(child.to_dict())
                    if shape in prior_shapes or v.program_sha256 in hashes:
                        rejected["historical_or_duplicate"] += 1
                        continue
                    fp = fingerprint(child)
                    d = min(distance(fp, previous) for previous in signatures)
                    if d < 1e-4:
                        rejected["probe_indistinguishable"] += 1
                        continue
                except (ValueError, TypeError, FloatingPointError):
                    rejected["invalid_mutation"] += 1
                    continue
                candidates.append(
                    (child, v.program_sha256, trace.to_dict(), attempt, distance(fp, root_fp))
                )
                signatures.append(fp)
                shapes.add(shape)
                hashes.add(v.program_sha256)
            if len(candidates) != 4:
                raise RuntimeError("neighborhood exhausted; no outcome-driven replacement")
            for g, sha, trace, attempt, d in candidates:
                selected.append(
                    {
                        "genome": g.to_dict(),
                        "program_sha256": sha,
                        "family": family,
                        "root_sha256": root_hash,
                        "fold": fold,
                        "mutation": trace,
                        "proposal_index": attempt,
                        "probe_distance_to_root": d,
                        "conditional_propensity": None,
                    }
                )
    return put(
        path,
        {
            "programs": selected,
            "rejections": dict(rejected),
            "task_outcomes_used": False,
            "probe_difference_is_not_proof_of_semantic_nonequivalence": True,
        },
    )


def queries(catalog):
    return [
        {
            **p,
            "mechanism": m.value,
            "replica": 2 * p["fold"] + replica,
            "init": init,
            "width": width,
            "insertion": insertion,
            "regime": regime,
        }
        for p in catalog["programs"]
        for m in Mechanism
        if m.layout.value == p["genome"]["layout"]
        for replica in range(2)
        for init in range(2)
        for width, insertion in ((16, "PRE_BODY"), (32, "POST_BODY"))
        for regime in ("scratch", "transfer")
    ]
