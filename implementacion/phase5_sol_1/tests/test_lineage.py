from __future__ import annotations

import copy
from collections.abc import Mapping

import pytest
import torch
from torch import Tensor

import neurodev_phase5sol1.lineage as lineage_module
from neurodev_phase5sol1.contracts import EpisodicMemoryState
from neurodev_phase5sol1.controller import (
    DEFAULT_OPTIONS,
    CausalContextualBandit,
    DetachedObservation,
    DiscreteCQLController,
    OptionKind,
    OptionTransition,
)
from neurodev_phase5sol1.genome import LearnedGenome
from neurodev_phase5sol1.lineage import (
    LINEAGE_SCHEMA,
    DeduplicatedReplay,
    FreshLifeTargets,
    FrozenLineageMutationError,
    FrozenPolicyEvaluation,
    GenomeComponent,
    InheritancePolicy,
    LifeSeeds,
    LineageBundle,
    LineageCondition,
    LineageMigrationRequired,
    RegulatoryDNAHolder,
    SeedStream,
    export_genome_components,
    export_lineage,
    import_lineage,
)
from neurodev_phase5sol1.meta_controller import ConstraintCosts, MaskedRecurrentPPO
from neurodev_phase5sol1.phenotype import FreshPhenotype
from neurodev_phase5sol1.regulatory_dna import (
    RegulatoryDNA,
    enumerate_single_mutations,
)
from neurodev_phase5sol1.transactions import state_sha256


def _transition(offset: float = 0.0) -> OptionTransition:
    observation = DetachedObservation.from_mapping(
        {"entropy": 0.2 + offset, "loss_slope": -0.1 + offset}
    )
    next_observation = DetachedObservation.from_mapping(
        {"entropy": 0.1 + offset, "loss_slope": -0.05 + offset}
    )
    legal = torch.ones(len(DEFAULT_OPTIONS), dtype=torch.bool)
    return OptionTransition(
        observation=observation,
        action=OptionKind.EXPRESS,
        reward=0.4 + offset,
        next_observation=next_observation,
        terminal=False,
        duration=2,
        behavior_propensity=0.5,
        legal_actions=legal,
        next_legal_actions=legal,
        reward_audit_sha256="a" * 64,
        constraint_audit_sha256="b" * 64,
        constraints_feasible=True,
    )


def _controllers(seed: int) -> tuple[CausalContextualBandit, DiscreteCQLController]:
    bandit = CausalContextualBandit(2, 2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cql = DiscreteCQLController(
            2,
            hidden_dimension=8,
            ensemble_size=2,
            minimum_action_support=1,
            minimum_observation_support=1,
        )
    return bandit, cql


def _genome(seed: int) -> LearnedGenome:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return LearnedGenome()


def _ppo(seed: int, *, donor: bool = False) -> MaskedRecurrentPPO:
    ppo = MaskedRecurrentPPO(
        2,
        hidden_dimension=8,
        learning_rate=1e-3,
        constraint_limits=ConstraintCosts(0.1, 0.2, 0.3),
        minimum_observation_support=1,
        initialization_seed=seed,
    )
    if donor:
        with torch.no_grad():
            for parameter in ppo.model.parameters():
                parameter.add_(0.8)
            ppo.lagrangian.multipliers.copy_(torch.tensor((0.2, 0.3, 0.4)))
            ppo.observation_min.fill_(-1.0)
            ppo.observation_max.fill_(1.0)
        ppo.lagrangian.update_count = 2
        ppo.observation_schema_sha256 = _transition().observation.schema_sha256
        ppo.observation_support = 5
        ppo.update_count = 3
    return ppo


def _source_bundle() -> LineageBundle:
    genome = _genome(101)
    bandit, cql = _controllers(103)
    replay = DeduplicatedReplay((_transition(), _transition(0.25)))
    regulatory_dna = enumerate_single_mutations(RegulatoryDNA.reference())[0].candidate
    ppo = _ppo(107, donor=True)
    with torch.no_grad():
        for parameter in genome.library.parameters():
            parameter.add_(0.1)
        genome.prototypes.add_(0.2)
        genome.genes.add_(0.3)
        for parameter in genome.gene_affine.parameters():
            parameter.add_(0.4)
        genome.regulation.add_(0.5)
        bandit.precision.add_(torch.eye(bandit.design_dimension))
        bandit.response.add_(0.6)
        bandit.update_count = 7
        for parameter in cql.q_heads.parameters():
            parameter.add_(0.7)
        cql.action_support.add_(2)
        cql.observation_support.add_(5)
        cql.observation_min.fill_(-1.0)
        cql.observation_max.fill_(1.0)
    return export_lineage(
        genome,
        source_life_index=2,
        bandit=bandit,
        cql=cql,
        replay=replay,
        regulatory_dna=regulatory_dna,
        ppo=ppo,
    )


def _fresh_targets(seed: int = 211) -> FreshLifeTargets:
    genome = _genome(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 1)
        phenotype = FreshPhenotype(3)
    bandit, cql = _controllers(seed + 2)
    body_optimizer = torch.optim.AdamW(
        tuple(genome.parameters()) + tuple(phenotype.parameters()), lr=1e-3
    )
    controller_optimizer = torch.optim.AdamW(cql.parameters(), lr=2e-4)
    memory = EpisodicMemoryState.zeros(2, like=genome.prototypes)
    regulatory_dna = RegulatoryDNAHolder(RegulatoryDNA.reference())
    ppo = _ppo(seed + 3)
    return FreshLifeTargets(
        genome=genome,
        phenotype=phenotype,
        optimizers=(body_optimizer, controller_optimizer),
        episodic_memory=memory,
        replay=DeduplicatedReplay(),
        bandit=bandit,
        cql=cql,
        regulatory_dna=regulatory_dna,
        ppo=ppo,
    )


def _component_hashes(genome: LearnedGenome) -> dict[GenomeComponent, str]:
    return {
        component: state_sha256(state)
        for component, state in export_genome_components(genome).items()
    }


def _controller_hashes(targets: FreshLifeTargets) -> dict[str, str]:
    assert (
        targets.bandit is not None
        and targets.cql is not None
        and targets.regulatory_dna is not None
        and targets.ppo is not None
    )
    return {
        "bandit": state_sha256(targets.bandit.state_dict()),
        "cql": state_sha256(targets.cql.state_dict()),
        "replay": targets.replay.sha256(),
        "regulatory": targets.regulatory_dna.sha256(),
        "ppo": targets.ppo.heritable_sha256(),
    }


@pytest.mark.parametrize(
    (
        "condition",
        "genome_inherited",
        "controller_inherited",
        "regulatory_inherited",
    ),
    [
        (LineageCondition.RESET, False, False, False),
        (LineageCondition.FULL, True, True, True),
        (LineageCondition.CONTROLLER_ONLY, False, True, False),
        (LineageCondition.GENOME_ONLY, True, False, False),
        (LineageCondition.REGULATORY_DNA_ONLY, False, False, True),
    ],
)
def test_factorial_conditions_isolate_inherited_and_fresh_state(
    condition: LineageCondition,
    genome_inherited: bool,
    controller_inherited: bool,
    regulatory_inherited: bool,
) -> None:
    bundle = _source_bundle()
    targets = _fresh_targets()
    genome_before = _component_hashes(targets.genome)
    controller_before = _controller_hashes(targets)
    phenotype_before = state_sha256(targets.phenotype.state_dict())
    optimizer_before = tuple(
        state_sha256(optimizer.state_dict()) for optimizer in targets.optimizers
    )

    receipt = import_lineage(bundle, targets, condition)
    genome_after = _component_hashes(targets.genome)
    controller_after = _controller_hashes(targets)

    for component in GenomeComponent:
        expected = (
            bundle.component_sha256(component) if genome_inherited else genome_before[component]
        )
        assert genome_after[component] == expected
    expected_controllers = {
        "bandit": state_sha256(bundle.bandit_state),
        "cql": state_sha256(bundle.cql_state),
        "replay": state_sha256(bundle.replay_state),
        "regulatory": bundle.regulatory_dna_sha256,
        "ppo": bundle.ppo_sha256,
    }
    for name in controller_after:
        inherited = regulatory_inherited if name == "regulatory" else controller_inherited
        expected = expected_controllers[name] if inherited else controller_before[name]
        assert controller_after[name] == expected

    assert state_sha256(targets.phenotype.state_dict()) == phenotype_before
    assert (
        tuple(state_sha256(optimizer.state_dict()) for optimizer in targets.optimizers)
        == optimizer_before
    )
    assert all(not optimizer.state for optimizer in targets.optimizers)
    assert targets.ppo is not None
    assert not targets.ppo.optimizer.state
    assert targets.ppo.recurrent_state is None
    assert torch.count_nonzero(targets.episodic_memory.values) == 0
    assert len(targets.replay) == (2 if controller_inherited else 0)
    assert receipt.fresh_state_unchanged
    assert len(receipt.receipt_sha256) == 64


def test_custom_policy_can_inherit_individual_genome_and_controller_parts() -> None:
    bundle = _source_bundle()
    targets = _fresh_targets(173)
    genome_before = _component_hashes(targets.genome)
    controller_before = _controller_hashes(targets)
    policy = InheritancePolicy(prototypes=True, regulation=True, bandit=True)

    receipt = import_lineage(bundle, targets, policy)
    genome_after = _component_hashes(targets.genome)
    controller_after = _controller_hashes(targets)

    assert genome_after[GenomeComponent.PROTOTYPES] == bundle.component_sha256(
        GenomeComponent.PROTOTYPES
    )
    assert genome_after[GenomeComponent.REGULATION] == bundle.component_sha256(
        GenomeComponent.REGULATION
    )
    assert (
        genome_after[GenomeComponent.SKILL_WEIGHTS] == genome_before[GenomeComponent.SKILL_WEIGHTS]
    )
    assert genome_after[GenomeComponent.GENES] == genome_before[GenomeComponent.GENES]
    assert controller_after["bandit"] == state_sha256(bundle.bandit_state)
    assert controller_after["cql"] == controller_before["cql"]
    assert controller_after["replay"] == controller_before["replay"]
    assert controller_after["regulatory"] == controller_before["regulatory"]
    assert controller_after["ppo"] == controller_before["ppo"]
    assert receipt.condition == "CUSTOM"


def test_bundle_round_trip_is_exact_hashed_and_excludes_per_life_state() -> None:
    bundle = _source_bundle()
    state = bundle.state_dict()
    restored = LineageBundle.from_state_dict(state)

    assert restored.payload_sha256 == bundle.payload_sha256
    assert restored.schema == LINEAGE_SCHEMA
    assert state_sha256(restored.state_dict()) == state_sha256(state)
    assert not {
        "phenotype",
        "adapter",
        "head",
        "optimizer",
        "episodic_memory",
    } & set(state)

    corrupted = copy.deepcopy(state)
    components = corrupted["genome_components"]
    assert isinstance(components, dict)
    genes = components[GenomeComponent.GENES.value]
    assert isinstance(genes, dict)
    tensor = genes["genes"]
    assert isinstance(tensor, Tensor)
    tensor[0, 0] += 1.0
    with pytest.raises(ValueError, match="payload hash mismatch"):
        LineageBundle.from_state_dict(corrupted)


@pytest.mark.parametrize(
    "schema",
    ["phase5-sol1-lineage-v1", "phase5-sol1-lineage-v2"],
)
def test_legacy_bundle_requires_explicit_migration(schema: str) -> None:
    with pytest.raises(LineageMigrationRequired, match="re-export"):
        LineageBundle.from_state_dict({"schema": schema})


def test_v3_bundle_cannot_silently_omit_ppo_fields() -> None:
    state = _source_bundle().state_dict()
    del state["ppo_state"]

    with pytest.raises(ValueError, match="keys mismatch"):
        LineageBundle.from_state_dict(state)


def test_ppo_payload_is_exact_hashed_and_excludes_optimizer_and_hidden() -> None:
    bundle = _source_bundle()

    assert bundle.ppo_state is not None
    assert bundle.ppo_sha256 == state_sha256(bundle.ppo_state)
    assert set(bundle.ppo_state) == {
        "schema",
        "architecture",
        "hyperparameters",
        "model",
        "lagrangian",
        "observation_schema_sha256",
        "observation_support",
        "observation_min",
        "observation_max",
        "update_count",
    }
    assert "optimizer" not in bundle.ppo_state
    assert "recurrent_hidden" not in bundle.ppo_state
    hyperparameters = bundle.ppo_state["hyperparameters"]
    assert isinstance(hyperparameters, Mapping)
    assert "initialization_seed" not in hyperparameters

    corrupted = bundle.state_dict()
    ppo_state = corrupted["ppo_state"]
    assert isinstance(ppo_state, dict)
    model = ppo_state["model"]
    assert isinstance(model, dict)
    parameter = next(value for value in model.values() if isinstance(value, Tensor))
    parameter.flatten()[0] += 1.0
    with pytest.raises(ValueError, match="PPO hash mismatch"):
        LineageBundle.from_state_dict(corrupted)


def test_ppo_import_is_transactional_and_rolls_back_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _source_bundle()
    targets = _fresh_targets(175)
    assert targets.ppo is not None
    before = state_sha256(targets.ppo.state_dict())

    def fail_after_import(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("forced exactness failure")

    monkeypatch.setattr(lineage_module, "_assert_selected_exact", fail_after_import)
    with pytest.raises(RuntimeError, match="forced exactness failure"):
        import_lineage(bundle, targets, InheritancePolicy(ppo=True))

    assert state_sha256(targets.ppo.state_dict()) == before
    assert not targets.ppo.optimizer.state
    assert targets.ppo.recurrent_state is None


def test_full_import_requires_regulatory_dna_before_any_target_mutation() -> None:
    source = _genome(177)
    bandit, cql = _controllers(179)
    bundle = export_lineage(
        source,
        source_life_index=0,
        bandit=bandit,
        cql=cql,
        replay=DeduplicatedReplay((_transition(),)),
    )
    targets = _fresh_targets(181)
    genome_before = state_sha256(targets.genome.state_dict())
    phenotype_before = state_sha256(targets.phenotype.state_dict())
    controller_before = _controller_hashes(targets)

    with pytest.raises(ValueError, match="regulatory DNA state is unavailable"):
        import_lineage(bundle, targets, LineageCondition.FULL)

    assert state_sha256(targets.genome.state_dict()) == genome_before
    assert state_sha256(targets.phenotype.state_dict()) == phenotype_before
    assert _controller_hashes(targets) == controller_before


def test_regulatory_only_import_never_mutates_physical_dna_or_modules() -> None:
    bundle = _source_bundle()
    targets = _fresh_targets(179)
    structural_object = targets.genome.dna
    structural_hash = structural_object.sha256()
    module_hash = state_sha256(targets.genome.state_dict())
    phenotype_hash = state_sha256(targets.phenotype.state_dict())

    receipt = import_lineage(bundle, targets, LineageCondition.REGULATORY_DNA_ONLY)

    assert targets.regulatory_dna is not None
    assert targets.regulatory_dna.sha256() == bundle.regulatory_dna_sha256
    assert targets.genome.dna is structural_object
    assert targets.genome.dna.sha256() == structural_hash
    assert state_sha256(targets.genome.state_dict()) == module_hash
    assert state_sha256(targets.phenotype.state_dict()) == phenotype_hash
    assert receipt.inherited_components == ("REGULATORY_DNA",)


def test_regulatory_dna_is_covered_by_bundle_hash() -> None:
    state = _source_bundle().state_dict()
    regulatory = state["regulatory_dna_state"]
    assert isinstance(regulatory, dict)
    regulatory["maximum_churn_per_life"] = 99

    with pytest.raises(ValueError, match="regulatory DNA hash mismatch"):
        LineageBundle.from_state_dict(state)


def test_successive_bundles_form_an_explicit_hash_chain() -> None:
    parent_dna = RegulatoryDNA.reference()
    child_dna = enumerate_single_mutations(parent_dna)[0].candidate
    first = export_lineage(_genome(181), source_life_index=0, regulatory_dna=parent_dna)
    second = export_lineage(
        _genome(183),
        source_life_index=1,
        parent_payload_sha256=first.payload_sha256,
        regulatory_dna=child_dna,
    )

    assert second.parent_payload_sha256 == first.payload_sha256
    assert second.regulatory_dna_sha256 == child_dna.sha256()
    restored = LineageBundle.from_state_dict(second.state_dict())
    assert restored.payload_sha256 == second.payload_sha256
    with pytest.raises(ValueError, match="first life"):
        export_lineage(
            _genome(185),
            source_life_index=0,
            parent_payload_sha256=first.payload_sha256,
        )


def test_bundle_allows_cql_support_sentinels_but_rejects_nan_weights() -> None:
    _, untrained_cql = _controllers(191)
    bundle = export_lineage(_genome(193), source_life_index=0, cql=untrained_cql)
    assert bundle.cql_state is not None
    assert torch.isinf(bundle.cql_state["observation_min"]).all()

    with torch.no_grad():
        next(untrained_cql.q_heads.parameters()).flatten()[0] = torch.nan
    with pytest.raises(ValueError, match="NaN"):
        export_lineage(_genome(197), source_life_index=0, cql=untrained_cql)


def test_replay_round_trip_deduplicates_and_owns_its_tensors() -> None:
    original = _transition()
    replay = DeduplicatedReplay()

    assert replay.add(original)
    assert not replay.add(original)
    assert len(replay) == 1
    original.observation.vector.add_(10.0)
    assert not torch.equal(replay.transitions[0].observation.vector, original.observation.vector)

    restored = DeduplicatedReplay()
    restored.load_state_dict(replay.state_dict())
    assert restored.sha256() == replay.sha256()
    assert restored.merge_state_dict(replay.state_dict()) == 0
    assert len(restored) == 1

    duplicated = replay.state_dict()
    entries = duplicated["entries"]
    assert isinstance(entries, list)
    entries.append(copy.deepcopy(entries[0]))
    with pytest.raises(ValueError, match="duplicate"):
        DeduplicatedReplay().load_state_dict(duplicated)


def test_replay_revalidates_safe_observation_schema() -> None:
    replay = DeduplicatedReplay((_transition(),))
    state = replay.state_dict()
    entries = state["entries"]
    assert isinstance(entries, list)
    entry = entries[0]
    assert isinstance(entry, dict)
    transition = entry["transition"]
    assert isinstance(transition, dict)
    observation = transition["observation"]
    assert isinstance(observation, dict)
    observation["feature_names"] = ["task_id", "loss_slope"]

    with pytest.raises(ValueError, match="semantic identifiers"):
        DeduplicatedReplay().load_state_dict(state)


def test_life_seed_streams_are_deterministic_separate_and_rng_isolated() -> None:
    torch.manual_seed(307)
    global_state = torch.get_rng_state().clone()
    first = LifeSeeds.derive(19, 4)
    repeated = LifeSeeds.derive(19, 4)
    next_life = LifeSeeds.derive(19, 5)

    assert first == repeated
    assert first != next_life
    assert (
        len(
            {
                first.initialization,
                first.curriculum,
                first.order,
                first.policy_evaluation,
            }
        )
        == 4
    )
    curriculum_a = torch.rand(8, generator=first.generator(SeedStream.CURRICULUM))
    curriculum_b = torch.rand(8, generator=repeated.generator(SeedStream.CURRICULUM))
    order = torch.rand(8, generator=first.generator(SeedStream.ORDER))
    assert torch.equal(curriculum_a, curriculum_b)
    assert not torch.equal(curriculum_a, order)
    assert torch.equal(torch.get_rng_state(), global_state)


def test_receiving_life_requires_fresh_optimizer_memory_and_replay() -> None:
    targets = _fresh_targets()
    parameter = next(targets.phenotype.parameters())
    parameter.sum().backward()
    targets.optimizers[0].step()
    with pytest.raises(ValueError, match="optimizer"):
        FreshLifeTargets(
            targets.genome,
            targets.phenotype,
            targets.optimizers,
            targets.episodic_memory,
            DeduplicatedReplay(),
            targets.bandit,
            targets.cql,
        )

    clean = _fresh_targets(223)
    nonzero_memory = EpisodicMemoryState(torch.ones_like(clean.episodic_memory.values))
    with pytest.raises(ValueError, match="memory"):
        FreshLifeTargets(
            clean.genome,
            clean.phenotype,
            clean.optimizers,
            nonzero_memory,
            clean.replay,
            clean.bandit,
            clean.cql,
        )

    clean = _fresh_targets(227)
    with pytest.raises(ValueError, match="replay"):
        FreshLifeTargets(
            clean.genome,
            clean.phenotype,
            clean.optimizers,
            clean.episodic_memory,
            DeduplicatedReplay((_transition(),)),
            clean.bandit,
            clean.cql,
        )


def test_receiving_life_requires_fresh_ppo_optimizer_and_recurrent_state() -> None:
    targets = _fresh_targets(229)
    assert targets.ppo is not None
    loss = sum(parameter.square().sum() for parameter in targets.ppo.model.parameters())
    loss.backward()
    targets.ppo.optimizer.step()
    with pytest.raises(ValueError, match="PPO optimizer"):
        FreshLifeTargets(
            genome=targets.genome,
            phenotype=targets.phenotype,
            optimizers=targets.optimizers,
            episodic_memory=targets.episodic_memory,
            replay=targets.replay,
            bandit=targets.bandit,
            cql=targets.cql,
            regulatory_dna=targets.regulatory_dna,
            ppo=targets.ppo,
        )

    clean = _fresh_targets(233)
    assert clean.ppo is not None
    clean.ppo.begin_life()
    with pytest.raises(ValueError, match="recurrent state"):
        FreshLifeTargets(
            genome=clean.genome,
            phenotype=clean.phenotype,
            optimizers=clean.optimizers,
            episodic_memory=clean.episodic_memory,
            replay=clean.replay,
            bandit=clean.bandit,
            cql=clean.cql,
            regulatory_dna=clean.regulatory_dna,
            ppo=clean.ppo,
        )


def test_import_has_no_tensor_alias_with_donor() -> None:
    source = _genome(311)
    bundle = export_lineage(source, source_life_index=0)
    targets = _fresh_targets(313)
    import_lineage(bundle, targets, LineageCondition.GENOME_ONLY)
    inherited_before = _component_hashes(targets.genome)

    with torch.no_grad():
        source.genes.add_(99.0)
        source.prototypes.sub_(99.0)

    assert _component_hashes(targets.genome) == inherited_before


def test_frozen_policy_evaluation_preserves_state_rng_and_training_modes() -> None:
    targets = _fresh_targets(317)
    import_lineage(_source_bundle(), targets, LineageCondition.FULL)
    assert targets.bandit is not None and targets.cql is not None
    targets.genome.train()
    targets.phenotype.train()
    targets.cql.train()
    hashes_before = {
        "genome": state_sha256(targets.genome.state_dict()),
        "phenotype": state_sha256(targets.phenotype.state_dict()),
        **_controller_hashes(targets),
    }
    rng_before = torch.get_rng_state().clone()
    observation = _transition().observation
    legal = torch.ones(len(DEFAULT_OPTIONS), dtype=torch.bool)

    with FrozenPolicyEvaluation(targets):
        assert not targets.genome.training
        assert not targets.phenotype.training
        assert not targets.cql.training
        assert all(not parameter.requires_grad for parameter in targets.genome.parameters())
        first = targets.cql.select(observation, legal)
        second = targets.cql.select(observation, legal)
        assert first == second
        torch.rand(5)

    assert targets.genome.training
    assert targets.phenotype.training
    assert targets.cql.training
    assert all(parameter.requires_grad for parameter in targets.genome.parameters())
    assert torch.equal(torch.get_rng_state(), rng_before)
    hashes_after = {
        "genome": state_sha256(targets.genome.state_dict()),
        "phenotype": state_sha256(targets.phenotype.state_dict()),
        **_controller_hashes(targets),
    }
    assert hashes_after == hashes_before


def test_frozen_policy_evaluation_rolls_back_mutation() -> None:
    targets = _fresh_targets(331)
    import_lineage(_source_bundle(), targets, LineageCondition.FULL)
    replay_before = targets.replay.sha256()

    with pytest.raises(FrozenLineageMutationError), FrozenPolicyEvaluation(targets):
        assert targets.replay.add(_transition(0.75))

    assert targets.replay.sha256() == replay_before


def test_frozen_policy_evaluation_detects_gradient_leakage() -> None:
    targets = _fresh_targets(333)
    import_lineage(_source_bundle(), targets, LineageCondition.FULL)
    parameter = next(targets.phenotype.parameters())
    parameter.grad = torch.ones_like(parameter)
    gradient_before = parameter.grad.clone()

    with pytest.raises(FrozenLineageMutationError), FrozenPolicyEvaluation(targets):
        assert parameter.grad is not None
        parameter.grad.add_(2.0)

    assert parameter.grad is not None
    assert torch.equal(parameter.grad, gradient_before)


def test_incompatible_controller_preflight_does_not_partially_import_genome() -> None:
    bundle = _source_bundle()
    targets = _fresh_targets(337)
    incompatible = DiscreteCQLController(2, hidden_dimension=9, ensemble_size=2)
    targets.cql = incompatible
    genome_before = state_sha256(targets.genome.state_dict())

    with pytest.raises((RuntimeError, ValueError)):
        import_lineage(bundle, targets, LineageCondition.FULL)

    assert state_sha256(targets.genome.state_dict()) == genome_before


def test_bundle_state_is_detached_from_exported_objects() -> None:
    source = _genome(347)
    bundle = export_lineage(source, source_life_index=1)
    state = bundle.state_dict()
    components = state["genome_components"]
    assert isinstance(components, Mapping)
    genes = components[GenomeComponent.GENES.value]
    assert isinstance(genes, Mapping)
    exported = genes["genes"]
    assert isinstance(exported, Tensor)
    exported.add_(50.0)

    assert bundle.payload_sha256 == bundle.state_dict()["payload_sha256"]
