from collections import Counter

import torch
from neurodev_galaxy2.arena import Mechanism
from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.generation import GeneKind, random_genome, random_genome_probability
from neurodev_galaxy2.r2_api import Layout, verify_program

from galaxy3.catalog import structural_signature
from galaxy3.common import SOURCE

from .common import ART, put, verify_sources


def prepare():
    verify_sources()
    path = ART / "catalog.json"
    if path.exists():
        return load_json(path)
    excluded_shapes, excluded_hashes = set(), set()
    for folder in sorted((SOURCE / "runs").iterdir()):
        if not (folder / "run.json").exists():
            continue
        for event in AtlasStore(folder / "atlas").read_events():
            p = event.payload
            if event.kind == "PROPOSAL" and p.get("accepted"):
                excluded_shapes.add(structural_signature(p["genome"]))
                excluded_hashes.add(p["canonical_program_sha256"])
    history_counts = {"source_shapes": len(excluded_shapes), "source_hashes": len(excluded_hashes)}
    selected, rejections = {}, Counter()
    for cohort, folds in (("development", 3), ("calibration", 1), ("reserved", 1)):
        rows = []
        for layout in Layout:
            if layout.value not in ("SET", "SEQUENCE", "GRID"):
                continue
            for fold in range(folds):
                for stateful in (False, True):
                    for trainable in (False, True):
                        for replica in range(2):
                            seed = derived_seed(
                                "G3R1_TYPED_CATALOG",
                                cohort,
                                layout.value,
                                fold,
                                stateful,
                                trainable,
                                replica,
                            )
                            generator = torch.Generator().manual_seed(seed)
                            stratum = (
                                SearchStratum.CROSS_CALL_STATE
                                if stateful
                                else SearchStratum.STATELESS
                            )
                            for attempt in range(100000):
                                genome = random_genome(
                                    generator, layout=layout, stratum=stratum, maximum_genes=8
                                )
                                reads = any(
                                    g.kind in (GeneKind.ADD_STATE, GeneKind.MULTIPLY_STATE)
                                    for g in genome.genes
                                )
                                parameters = any(g.kind is GeneKind.LINEAR for g in genome.genes)
                                if reads != stateful or parameters != trainable:
                                    rejections["stratum"] += 1
                                    continue
                                signature = structural_signature(genome.to_dict())
                                if signature in excluded_shapes:
                                    rejections["shape"] += 1
                                    continue
                                try:
                                    verified = verify_program(genome.to_program())
                                except (ValueError, TypeError) as error:
                                    rejections[type(error).__name__] += 1
                                    continue
                                sha = verified.program_sha256
                                if sha in excluded_hashes:
                                    rejections["canonical"] += 1
                                    continue
                                rows.append(
                                    {
                                        "genome": genome.to_dict(),
                                        "program_sha256": sha,
                                        "family": signature,
                                        "fold": fold,
                                        "stateful": stateful,
                                        "trainable": trainable,
                                        "source_lineage": "FRESH_TYPED_" + sha,
                                        "source_method": "TYPED_RANDOM_NO_EFFICACY_SELECTION",
                                        "source_seed": seed,
                                        "proposal_index": attempt,
                                        "raw_sampler_probability": random_genome_probability(
                                            genome
                                        ),
                                        "conditional_propensity": None,
                                    }
                                )
                                excluded_shapes.add(signature)
                                excluded_hashes.add(sha)
                                break
                            else:
                                raise RuntimeError("catalog exhausted: stop before new outcomes")
        selected[cohort] = rows
    assert [len(selected[c]) for c in selected] == [72, 24, 24]
    return put(
        path,
        {
            "selected": selected,
            "source_counts": history_counts,
            "rejections": dict(rejections),
            "new_outcomes_used": False,
            "fresh_grammar_distribution_not_champion_population": True,
        },
    )


def queries(catalog, cohort):
    rows = []
    for p in catalog["selected"][cohort]:
        replicas = (
            range(2 * p["fold"], 2 * p["fold"] + 2)
            if cohort == "development"
            else range(4 if cohort == "reserved" else 2)
        )
        for mechanism in Mechanism:
            if mechanism.layout.value != p["genome"]["layout"]:
                continue
            for replica in replicas:
                for width, insertion in ((16, "PRE_BODY"), (32, "POST_BODY")):
                    rows.append(
                        {
                            **p,
                            "cohort": cohort,
                            "mechanism": mechanism.value,
                            "replica": replica,
                            "width": width,
                            "insertion": insertion,
                        }
                    )
    return rows
