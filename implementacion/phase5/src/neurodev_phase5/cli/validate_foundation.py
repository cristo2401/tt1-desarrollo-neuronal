"""Validación CPU/read-only de contratos Phase 5 y datos locales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from neurodev_phase5.development.history_planner import HistoryMorphogenesisPlanner
from neurodev_phase5.genome.decoder import decode_genome_v2
from neurodev_phase5.genome.representation import neutral_genome_v2
from neurodev_phase5.metrics.morphology import morphology_distance, snapshot_from_graph
from neurodev_phase5.modules.primitives import AttentionLite, Conv1DBlock, GRULite, MLPBlock
from neurodev_phase5.routing.base import RoutingMode
from neurodev_phase5.routing.diagnostics import summarize_routes
from neurodev_phase5.routing.router import ContextRouter, RouteGroupExecutor, RouterConfig
from neurodev_phase5.tasks.cifar_protocols import verify_local_cifar_archives
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed, StructuralNeedSuite


def validate_foundation(data_root: Path, batch_size: int = 16) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    torch.set_num_threads(1)
    genome = neutral_genome_v2()
    decoded = decode_genome_v2(genome)
    histories = {
        "local": ("LOCAL", "LOCAL", "GLOBAL", "LOCAL"),
        "temporal": ("DELAYED", "TEMPORAL", "DELAYED", "TEMPORAL"),
        "relational": ("DISTANT", "GLOBAL", "DISTANT", "RELATIONAL"),
    }
    snapshots = {
        name: snapshot_from_graph(
            HistoryMorphogenesisPlanner(genome, 20260819).develop(history), name
        )
        for name, history in histories.items()
    }
    repeated = snapshot_from_graph(
        HistoryMorphogenesisPlanner(genome, 20260819).develop(histories["local"]),
        "local-repeat",
    )
    within = morphology_distance(snapshots["local"], repeated)
    between_values = (
        morphology_distance(snapshots["local"], snapshots["temporal"]),
        morphology_distance(snapshots["local"], snapshots["relational"]),
        morphology_distance(snapshots["temporal"], snapshots["relational"]),
    )

    suite = StructuralNeedSuite(20260819)
    batch = suite.sample(StructuralNeed.MIXED_UNLABELED, batch_size)
    branches = (
        Conv1DBlock(16),
        GRULite(16),
        AttentionLite(16),
        MLPBlock(16, 32),
    )
    costs = (100, 200, 300, 100)
    parameters = tuple(
        sum(parameter.numel() for parameter in module.parameters())
        for module in branches
    )
    group = RouteGroupExecutor(branches, costs, parameters)
    router = ContextRouter(RouterConfig(4, 16, top_k=1, flops_budget=300))
    decision = router.decide(
        batch.observations.mean(dim=1), RoutingMode.HARD, costs, parameters
    )
    with torch.inference_mode():
        output = group(batch.observations, decision)
    if not torch.isfinite(output).all():
        raise RuntimeError("StructuralNeedSuite produced non-finite output")
    diagnostics = summarize_routes(
        (decision.selected_indices,),
        tuple(float(value) for value in decision.probabilities.detach()),
        flops_active=(decision.flops_active,),
        flops_all=decision.flops_all,
    )
    cifar = verify_local_cifar_archives(data_root)
    if not all(cifar.values()):
        raise FileNotFoundError("CIFAR-10/CIFAR-100 archives are not both available")
    return {
        "status": "PASSED",
        "scope": "READ_ONLY_MECHANICS_AND_DETERMINISTIC_PROXY",
        "execution": "CPU_ONLY_NO_WEIGHT_UPDATES",
        "input_gate": "G3_IMPLEMENTATION_READY_EXPERIMENTAL_PENDING",
        "p5_checkpoint": "NOT_EVALUATED_REQUIRES_TRAINING",
        "genome_v2_dimensions": len(genome.values),
        "previous_phase4_hash": decoded.phase4.phenotype_signature,
        "neutral_new_gene_blocks": {
            "module": genome.module_values,
            "route": genome.route_values,
        },
        "structural_need_suite": {
            "batch_size": batch_size,
            "finite_output": True,
            "task_id_given_to_model": batch.task_id_given_to_model,
        },
        "hard_routing": {
            "selected": decision.selected_indices,
            "active_branches": len(decision.selected_indices),
            "total_branches": 4,
            "conditional_compute_ratio": diagnostics.conditional_compute_ratio,
            "flops_active": decision.flops_active,
            "flops_all": decision.flops_all,
        },
        "anatomy_proxy": {
            "scope": "RULE_BASED_ENGINEERING_PROXY_NOT_SCIENTIFIC_P5_EVIDENCE",
            "within_history_distance": within,
            "between_history_distances": between_values,
            "node_types": {
                name: snapshot.node_types for name, snapshot in snapshots.items()
            },
        },
        "local_data": cifar,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../phase1/data"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    print(
        json.dumps(
            validate_foundation(args.data_root, args.batch_size),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
