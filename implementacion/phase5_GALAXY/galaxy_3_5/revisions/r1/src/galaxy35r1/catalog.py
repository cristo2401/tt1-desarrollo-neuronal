"""New roots stratified by demonstrated temporal transport, not state declarations alone."""

from __future__ import annotations

from collections import Counter

import torch
from galaxy3.catalog import structural_signature
from galaxy35.catalog import context_key, history
from galaxy35.graph import encode
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.generation import (
    GeneKind,
    random_genome,
    random_genome_probability,
)
from neurodev_galaxy2.r2_api import Layout, Op, verify_program
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter

from .common import ART, put, settings


@torch.inference_mode()
def temporal_probe(verified):
    measurements = []
    for seed in (351101, 351102):
        rng = torch.Generator().manual_seed(seed)
        first_x, second_x = (
            torch.randn(16, 8, 48, generator=rng),
            torch.randn(16, 8, 48, generator=rng),
        )
        module = BatchedCheckInterpreter(verified, initialization_seed=seed)
        first = module(first_x, {})
        natural = module(second_x, first.next_state)
        reset = module(second_x, {})
        order = torch.randperm(16, generator=rng)
        permuted = module(
            second_x, {k: value[order] for k, value in first.next_state.items()}
        )
        random_state = {
            k: torch.randn(v.shape, generator=rng) for k, v in first.next_state.items()
        }
        injected = module(second_x, random_state)
        if any(
            not torch.isfinite(result.output).all()
            for result in (first, natural, reset, permuted, injected)
        ):
            raise FloatingPointError("nonfinite temporal probe")
        measurements.append(
            {
                "first_identity_rms": float(
                    (first.output - first_x).square().mean().sqrt()
                ),
                "natural_reset_rms": float(
                    (natural.output - reset.output).square().mean().sqrt()
                ),
                "natural_permuted_rms": float(
                    (natural.output - permuted.output).square().mean().sqrt()
                ),
                "injected_reset_rms": float(
                    (injected.output - reset.output).square().mean().sqrt()
                ),
                "writes": first.state_writes,
            }
        )
    return {
        "seeds": [351101, 351102],
        "measurements": measurements,
        "cold_identity": all(r["first_identity_rms"] <= 1e-7 for r in measurements),
        "temporal_transport": all(
            min(r["natural_reset_rms"], r["natural_permuted_rms"]) >= 1e-4
            and r["writes"] > 0
            for r in measurements
        ),
    }


def prepare():
    if (ART / "catalog.json").exists():
        return load_json(ART / "catalog.json")
    cfg = settings()
    hashes, shapes, manifests = history()
    blocks, rejected = [], Counter()
    for layout in Layout:
        for bi in range(6):
            block_id = f"r1_{layout.value}_{bi:02d}"
            rng = torch.Generator().manual_seed(
                derived_seed(cfg["cohort"], "catalog", block_id)
            )
            matched = bi >= 3
            matched_parameters = (0, 768, 1536)[bi % 3] if matched else None
            p_category = ("stateless", "read_only", "temporal")[bi % 3]
            q_categories = ["stateless", "read_only", "temporal", "temporal"]
            ordering = torch.randperm(4, generator=rng).tolist()
            categories = [p_category] + [q_categories[i] for i in ordering]
            members = []
            for mi, category in enumerate(categories):
                stratum = (
                    SearchStratum.STATELESS
                    if category == "stateless"
                    else SearchStratum.CROSS_CALL_STATE
                )
                for attempt in range(50000):
                    genome = random_genome(rng, layout=layout, stratum=stratum)
                    if len(genome.genes) < 4:
                        rejected["short"] += 1
                        continue
                    writes = any(g.kind is GeneKind.WRITE_STATE for g in genome.genes)
                    if (category == "read_only" and writes) or (
                        category == "temporal" and not writes
                    ):
                        rejected["state_category"] += 1
                        continue
                    nominal = sum(
                        96 * int(g.value)
                        for g in genome.genes
                        if g.kind is GeneKind.LINEAR
                    )
                    if mi and matched and nominal != matched_parameters:
                        rejected["parameter_target"] += 1
                        continue
                    if mi and not matched and bool(nominal) != bool((mi + bi) % 2):
                        rejected["mixed_parameter_stratum"] += 1
                        continue
                    try:
                        verified = verify_program(genome.to_program())
                        signature = structural_signature(genome.to_dict())
                        if verified.program_sha256 in hashes or signature in shapes:
                            rejected["known_hash_or_shape"] += 1
                            continue
                        if (
                            mi
                            and matched
                            and verified.cost.resident_parameters != matched_parameters
                        ):
                            rejected["physical_parameter_target"] += 1
                            continue
                        probe = temporal_probe(verified)
                        if category == "temporal" and not probe["temporal_transport"]:
                            rejected["no_temporal_transport"] += 1
                            continue
                        if category == "read_only" and (
                            any(
                                n.op is Op.STATE_WRITE
                                for n in verified.physical_program.nodes
                            )
                            or min(
                                r["injected_reset_rms"] for r in probe["measurements"]
                            )
                            < 1e-4
                        ):
                            rejected["no_state_sensitivity_or_hidden_write"] += 1
                            continue
                    except (ValueError, TypeError, FloatingPointError):
                        rejected["invalid"] += 1
                        continue
                    row = {
                        "genome": genome.to_dict(),
                        "program_sha256": verified.program_sha256,
                        "lineage": "independent_root_" + verified.program_sha256,
                        "block": block_id,
                        "role": "P" if mi == 0 else f"Q{mi - 1}",
                        "category": category,
                        "proposal_index": attempt,
                        "proposal_mass_before_filters": random_genome_probability(
                            genome
                        ),
                        "conditional_propensity_after_filters": None,
                        "temporal_probe": probe,
                    }
                    row["graph"] = encode(row)
                    members.append(row)
                    hashes.add(verified.program_sha256)
                    shapes.add(signature)
                    break
                else:
                    raise RuntimeError(
                        f"fixed outcome-blind catalogue exhausted: {block_id}/{mi}/{category}"
                    )
            blocks.append(
                {
                    "id": block_id,
                    "layout": layout.value,
                    "index": bi,
                    "pool_type": "matched" if matched else "mixed",
                    "matched_Q_parameters": matched_parameters,
                    "members": members,
                }
            )
    return put(
        ART / "catalog.json",
        {
            "cohort": cfg["cohort"],
            "blocks": blocks,
            "source_manifests": manifests,
            "rejections": dict(rejected),
            "outcomes_used": False,
            "distribution": "typed_random_roots_stratified_by_temporal_transport_and_capacity",
        },
    )


def queries(catalog):
    rows = []
    for block in catalog["blocks"]:
        for mechanism in settings()["pilot_mechanisms"][block["layout"]]:
            for replica in range(4):
                for init in range(2):
                    for site in ("PRE_BODY", "POST_BODY"):
                        for policy in ("strict", "private"):
                            rows.append(
                                {
                                    "cohort": catalog["cohort"],
                                    "block": block["id"],
                                    "layout": block["layout"],
                                    "mechanism": mechanism,
                                    "data_replica": replica,
                                    "init": init,
                                    "insertion": site,
                                    "policy": policy,
                                    "pool_type": block["pool_type"],
                                    "regime": "F",
                                }
                            )
    return rows


def key(q):
    return context_key(q) + "__" + q["policy"]
