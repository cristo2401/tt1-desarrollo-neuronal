from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from neurodev_phase5sol.bank import (
    BankTransitionError,
    FixedSlotBank,
    SlotOwnership,
    SlotState,
)
from neurodev_phase5sol.checkpoint import (
    capture_rng_state,
    model_state_sha256,
    restore_rng_state,
)
from neurodev_phase5sol.primitives import PrimitiveLayout, PrimitiveRole, PrimitiveSource
from neurodev_phase5sol.transactions import (
    ShadowValidator,
    StructuralAction,
    TransactionEngine,
    TransactionRequest,
)


class _BankModel(nn.Module):
    def __init__(self, *, trainable_bank: bool = False, expose_bank: bool = True) -> None:
        super().__init__()
        self.bank = FixedSlotBank(
            3,
            2,
            trainable=trainable_bank,
            maturity_age=2,
            maturity_uses=1,
            persistent_evidence=3,
        )
        self.linear = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(2))
        self.expose_bank = expose_bank

    def forward(self, inputs: Tensor) -> Tensor:
        logits = self.linear(inputs)
        if self.expose_bank:
            logits = logits + self.bank.storage.sum(dim=0)
        return logits


def _owner(namespace: str = "residual") -> SlotOwnership:
    return SlotOwnership(
        source_type=PrimitiveSource.MEMORY,
        role=PrimitiveRole.RESIDUAL_MEMORY,
        layout=PrimitiveLayout.SET,
        namespace=namespace,
        signature=(2,),
    )


def _mature(bank: FixedSlotBank, index: int, owner: SlotOwnership | None = None) -> None:
    bank.birth(index, torch.zeros(2), _owner() if owner is None else owner)
    bank.observe(index, used=True, utility=0.8, redundancy=0.1)
    bank.observe(index, used=True, utility=0.8, redundancy=0.1)
    assert bank.slot(index).state is SlotState.MATURE


def _persistent_destructive_evidence(bank: FixedSlotBank, index: int) -> None:
    for _ in range(3):
        bank.observe(index, used=False, utility=0.01, redundancy=0.99)


def test_fixed_bank_never_resizes_and_protects_immature_slots() -> None:
    bank = FixedSlotBank(3, 2, persistent_evidence=3)
    storage_identity = id(bank.storage)
    wrong_shape_owner = SlotOwnership(
        PrimitiveSource.MEMORY,
        PrimitiveRole.RESIDUAL_MEMORY,
        PrimitiveLayout.SET,
        "wrong_shape",
        (3,),
    )
    with pytest.raises(BankTransitionError, match="ownership signature"):
        bank.birth(0, torch.tensor([0.2, -0.1]), wrong_shape_owner)
    bank.birth(0, torch.tensor([0.2, -0.1]), _owner())
    assert bank.storage.shape == (3, 2)
    assert id(bank.storage) == storage_identity
    assert bank.slot(0).state is SlotState.IMMATURE

    with pytest.raises(BankTransitionError, match="IMMATURE"):
        bank.prune(0)
    with pytest.raises(BankTransitionError, match="IMMATURE"):
        bank.recycle_slot(0, torch.zeros(2), _owner("replacement"))

    bank.observe(0, used=True, utility=0.8, redundancy=0.1)
    bank.observe(0, used=True, utility=0.8, redundancy=0.1)
    for _ in range(2):
        bank.observe(0, used=False, utility=0.01, redundancy=0.99)
    with pytest.raises(BankTransitionError, match="persistent evidence"):
        bank.prune(0)
    bank.observe(0, used=False, utility=0.01, redundancy=0.99)
    bank.prune(0)

    assert bank.slot(0).state is SlotState.ARCHIVED
    assert torch.count_nonzero(bank.storage[0]) == 0
    assert bank.storage.shape == (3, 2)
    assert id(bank.storage) == storage_identity


def test_dormant_reactivate_recycle_and_merge_require_safe_lifecycle() -> None:
    bank = FixedSlotBank(4, 2, persistent_evidence=3)
    _mature(bank, 0)
    _mature(bank, 1)
    bank.dormant(0)
    assert bank.slot(0).state is SlotState.DORMANT
    bank.reactivate(0, _owner("compatible_alias"))
    assert bank.slot(0).state is SlotState.MATURE
    bank.dormant(0)

    with pytest.raises(BankTransitionError, match="persistent evidence"):
        bank.recycle_slot(0, torch.ones(2), _owner("new_residual"))
    _persistent_destructive_evidence(bank, 0)
    bank.recycle_slot(0, torch.ones(2), _owner("new_residual"))
    assert bank.slot(0).state is SlotState.IMMATURE

    bank.observe(0, used=True, utility=0.8, redundancy=0.1)
    bank.observe(0, used=True, utility=0.8, redundancy=0.1)
    _persistent_destructive_evidence(bank, 0)
    touched = bank.merge(0, 1)
    assert touched == (0, 1)
    assert bank.slot(0).state is SlotState.ARCHIVED
    assert bank.slot(1).state is SlotState.MATURE
    assert bank.storage.shape == (4, 2)


def test_shadow_rejection_rolls_back_model_bank_metadata_and_rng_exactly() -> None:
    random.seed(113)
    np.random.seed(113)
    torch.manual_seed(113)
    model = _BankModel()
    engine = TransactionEngine(model, model.bank)
    inputs = torch.tensor([[1.0, -1.0]])
    validator = ShadowValidator(
        lambda: model(inputs),
        maximum_logit_delta=1e-6,
        maximum_damage=1e-6,
        damage_fn=lambda before, after: (
            (after - before).abs().mean()
            + torch.tensor(random.random() + float(np.random.random())) * 0.0
            + torch.rand(()) * 0.0
        ),
    )
    model_hash = model_state_sha256(model)
    metadata = model.bank.metadata_state()
    rng = capture_rng_state()

    audit = engine.attempt(
        TransactionRequest(
            StructuralAction.BIRTH,
            slot=0,
            payload=torch.ones(2),
            owner=_owner(),
            reason="force a damaging discovery proposal",
        ),
        validator,
    )

    assert not audit.accepted
    assert audit.decision_reason == "SHADOW_REJECTED:LOGIT_DELTA_EXCEEDED"
    assert audit.rollback_verified
    assert audit.before_state_hash == audit.after_state_hash
    assert audit.before_metadata_hash == audit.after_metadata_hash
    assert model_state_sha256(model) == model_hash
    assert model.bank.metadata_state() == metadata
    assert model.bank.slot(0).state is SlotState.EMPTY
    assert len(audit.audit_hash) == 64

    expected_python = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = torch.rand(3)
    restore_rng_state(rng)
    assert random.random() == expected_python
    assert float(np.random.random()) == expected_numpy
    assert torch.equal(torch.rand(3), expected_torch)


def test_buffer_transaction_accepts_and_declares_optimizer_migration_na() -> None:
    model = _BankModel()
    inputs = torch.tensor([[0.5, -0.5]])
    engine = TransactionEngine(model, model.bank)
    audit = engine.attempt(
        TransactionRequest(
            StructuralAction.BIRTH,
            slot=0,
            payload=torch.zeros(2),
            owner=_owner(),
            reason="neutral buffer birth",
        ),
        ShadowValidator(lambda: model(inputs)),
    )
    assert audit.accepted
    assert audit.optimizer_migration == "N/A_BUFFER_STORAGE"
    assert audit.max_abs_logit_delta == 0.0
    assert model.bank.slot(0).state is SlotState.IMMATURE
    assert engine.audits == (audit,)
    assert audit.to_dict()["audit_hash"] == audit.audit_hash


def test_trainable_storage_clears_only_touched_adamw_slice() -> None:
    model = _BankModel(trainable_bank=True, expose_bank=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model.bank.storage.sum() + model.linear.weight.sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.bank.storage.zero_()
    state = optimizer.state[model.bank.storage]
    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    assert isinstance(exp_avg, Tensor)
    assert isinstance(exp_avg_sq, Tensor)
    exp_avg.fill_(1.0)
    exp_avg_sq.fill_(2.0)

    engine = TransactionEngine(model, model.bank, optimizer=optimizer)
    audit = engine.attempt(
        TransactionRequest(
            StructuralAction.BIRTH,
            slot=0,
            payload=torch.zeros(2),
            owner=_owner(),
            reason="initialize a trainable fixed slice",
        ),
        ShadowValidator(lambda: model(torch.ones(1, 2))),
    )

    assert audit.accepted
    assert audit.optimizer_migration == "ADAMW_SLICE_CLEARED[0]:MOMENTS_ZEROED"
    restored_state = optimizer.state[model.bank.storage]
    assert torch.count_nonzero(restored_state["exp_avg"][0]) == 0
    assert torch.count_nonzero(restored_state["exp_avg_sq"][0]) == 0
    assert torch.equal(restored_state["exp_avg"][1], torch.ones(2))
    assert torch.equal(restored_state["exp_avg_sq"][1], torch.full((2,), 2.0))


def test_rejected_trainable_transaction_restores_adamw_state_exactly() -> None:
    model = _BankModel(trainable_bank=True, expose_bank=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    (model.bank.storage.sum() + model.linear.weight.sum()).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.bank.storage.zero_()
    state = optimizer.state[model.bank.storage]
    state["exp_avg"].fill_(1.0)
    state["exp_avg_sq"].fill_(2.0)
    expected_exp_avg = state["exp_avg"].clone()
    expected_exp_avg_sq = state["exp_avg_sq"].clone()

    engine = TransactionEngine(model, model.bank, optimizer=optimizer)
    audit = engine.attempt(
        TransactionRequest(
            StructuralAction.BIRTH,
            slot=0,
            payload=torch.ones(2),
            owner=_owner(),
            reason="reject after optimizer migration",
        ),
        ShadowValidator(
            lambda: model(torch.ones(1, 2)),
            maximum_logit_delta=1e-6,
            maximum_damage=1e-6,
        ),
    )

    assert not audit.accepted
    assert audit.rollback_verified
    assert audit.before_state_hash == audit.after_state_hash
    restored = optimizer.state[model.bank.storage]
    assert torch.equal(restored["exp_avg"], expected_exp_avg)
    assert torch.equal(restored["exp_avg_sq"], expected_exp_avg_sq)
    assert model.bank.slot(0).state is SlotState.EMPTY


def test_engine_dispatches_every_mutating_action_under_shadow_validation() -> None:
    model = _BankModel(expose_bank=False)
    engine = TransactionEngine(model, model.bank)
    validator = ShadowValidator(lambda: model(torch.ones(1, 2)))

    def accepted(request: TransactionRequest) -> None:
        assert engine.attempt(request, validator).accepted

    accepted(
        TransactionRequest(
            StructuralAction.BIRTH,
            slot=0,
            payload=torch.zeros(2),
            owner=_owner(),
        )
    )
    model.bank.observe(0, used=True, utility=0.8, redundancy=0.1)
    model.bank.observe(0, used=True, utility=0.8, redundancy=0.1)
    accepted(
        TransactionRequest(
            StructuralAction.BIRTH,
            slot=1,
            payload=torch.zeros(2),
            owner=_owner(),
        )
    )
    model.bank.observe(1, used=True, utility=0.8, redundancy=0.1)
    model.bank.observe(1, used=True, utility=0.8, redundancy=0.1)

    accepted(TransactionRequest(StructuralAction.DORMANT, slot=0))
    accepted(TransactionRequest(StructuralAction.REACTIVATE, slot=0, owner=_owner("alias")))
    _persistent_destructive_evidence(model.bank, 0)
    accepted(TransactionRequest(StructuralAction.MERGE, slot=0, target_slot=1))
    accepted(
        TransactionRequest(
            StructuralAction.RECYCLE_SLOT,
            slot=0,
            payload=torch.zeros(2),
            owner=_owner("recycled"),
        )
    )
    model.bank.observe(0, used=True, utility=0.8, redundancy=0.1)
    model.bank.observe(0, used=True, utility=0.8, redundancy=0.1)
    _persistent_destructive_evidence(model.bank, 0)
    accepted(TransactionRequest(StructuralAction.PRUNE, slot=0))

    assert model.bank.slot(0).state is SlotState.ARCHIVED
    assert model.bank.slot(1).state is SlotState.MATURE
    assert model.bank.storage.shape == (3, 2)


def test_eval_and_inference_forbid_all_transaction_mutation() -> None:
    model = _BankModel()
    engine = TransactionEngine(model, model.bank)
    request = TransactionRequest(
        StructuralAction.BIRTH,
        slot=0,
        payload=torch.zeros(2),
        owner=_owner(),
        reason="must be blocked",
    )
    validator = ShadowValidator(lambda: model(torch.ones(1, 2)))

    model.eval()
    eval_audit = engine.attempt(request, validator)
    assert not eval_audit.accepted
    assert eval_audit.decision_reason == "MUTATION_FORBIDDEN_IN_EVAL_OR_INFERENCE"
    assert model.bank.slot(0).state is SlotState.EMPTY

    model.train()
    with torch.inference_mode():
        inference_audit = engine.attempt(request, validator)
        with pytest.raises(BankTransitionError, match="inference"):
            model.bank.birth(0, torch.zeros(2), _owner())
    assert not inference_audit.accepted
    assert model.bank.slot(0).state is SlotState.EMPTY


def test_action_contract_is_complete_and_noop_is_audited() -> None:
    assert {action.value for action in StructuralAction} == {
        "NOOP",
        "BIRTH",
        "DORMANT",
        "REACTIVATE",
        "MERGE",
        "RECYCLE_SLOT",
        "PRUNE",
    }
    model = _BankModel()
    engine = TransactionEngine(model, model.bank)
    audit = engine.attempt(
        TransactionRequest(StructuralAction.NOOP, reason="observational control"),
        ShadowValidator(lambda: model(torch.ones(1, 2))),
    )
    assert audit.accepted
    assert audit.optimizer_migration == "N/A_NO_STORAGE_CHANGE"
    assert audit.before_state_hash == audit.after_state_hash
