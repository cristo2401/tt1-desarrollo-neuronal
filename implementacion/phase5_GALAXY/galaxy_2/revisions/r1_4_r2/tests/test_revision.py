import pytest
import torch
from galaxy2_r14.cli import settings
from galaxy2_r14.core import (
    ActiveStatic,
    CarrierModel,
    LinearAnchor,
    control_profiles,
    damage_host,
    fit,
    state_diagnostic,
    verified_from,
    verify_neutral,
)
from galaxy2_r14.study import context_job, parent_job, reference_job, resolve_calibration

from neurodev_galaxy2.arena import ArenaSplit, Mechanism, MechanisticDataset
from neurodev_galaxy2.generation import ProgramGenome
from neurodev_galaxy2.r2_api import verify_program
from neurodev_galaxy2.twins import TwinBranch, module_sha256


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def genome_row():
    genome = ProgramGenome.from_dict(
        {
            "layout": "SET",
            "stratum": "STATELESS",
            "genes": [{"kind": "LINEAR", "value": 4}, {"kind": "TANH", "value": 0}],
        }
    )
    verified = verify_program(genome.to_program())
    return {
        "lineage": "test",
        "method": "MAP_ELITES",
        "mechanism": "SET_COPY",
        "source_seed": 135,
        "source_run_sha256": "test",
        "program_sha256": verified.program_sha256,
        "genome": genome.to_dict(),
        "selection": "CHAMPION",
        "sampling_propensity": 1.0,
    }


@pytest.mark.parametrize("size", [0, 1, 47, 48, 49, 95, 96, 97, 768, 1152, 1536, 2304, 4608])
def test_exact_active_static(size):
    control = ActiveStatic(size, 12)
    x = torch.randn(3, 8, 48, requires_grad=True)
    assert sum(p.numel() for p in control.parameters()) == size
    assert control.profile()["logical_forward_macs"] == size * 8
    y = control(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.square().sum().backward()
    assert all(p.grad is not None and torch.all(p.grad != 0) for p in control.parameters())
    assert torch.isfinite(x.grad).all()


def test_static_resource_axes_are_separate():
    verified = verified_from(genome_row())
    profiles = control_profiles(verified)
    assert profiles["PARAMETER_STATIC"] == verified.cost.resident_parameters
    assert 8 * profiles["MAC_STATIC"] == verified.cost.forward_macs_per_example


def test_anchor_balanced_and_independent_panels():
    train = LinearAnchor(18, "train", 128, "SET")
    qualification = LinearAnchor(18, "qual", 128, "SET")
    repeat = LinearAnchor(18, "train", 128, "SET")
    assert train.sha256 == repeat.sha256 != qualification.sha256
    assert int(train.targets.sum()) == 64
    assert train.manifest()["teacher_sha256"] == qualification.manifest()["teacher_sha256"]


@pytest.mark.parametrize("insertion", ["PRE_BODY", "POST_BODY"])
def test_neutral_insertion_and_noop_independence(insertion):
    parent = CarrierModel(3, 16, insertion)
    data = LinearAnchor(18, "eval", 32, "SET")
    program = CarrierModel(3, 16, insertion, verified=verified_from(genome_row()))
    control = CarrierModel(3, 16, insertion, static_parameters=97)
    for model in (program, control):
        assert module_sha256(model.head) == module_sha256(parent.head)
        model.branch = TwinBranch.CANDIDATE
        verify_neutral(model, parent, data, torch.device("cpu"))
        assert not torch.equal(
            model.block(data.tokens)
            if not model.is_program
            else model.block(data.tokens, {}).output,
            data.tokens,
        )


def test_replay_complete_checkpoint_identical(tmp_path):
    config = settings()
    config["curve_intervals"] = 4
    config["checkpoint_interval_updates"] = 2
    train, report = LinearAnchor(5, "train", 64, "SET"), LinearAnchor(5, "eval", 64, "SET")
    first = CarrierModel(3, 8, "PRE_BODY")
    r1 = fit(first, train, report, 8, 9, "train", config, tmp_path, torch.device("cpu"))
    second = CarrierModel(3, 8, "PRE_BODY")
    r2 = fit(second, train, report, 8, 9, "train", config, tmp_path, torch.device("cpu"))
    assert r1["model_sha256"] == r2["model_sha256"]
    assert r1["curve"] == r2["curve"]


def test_lesion_scope_and_shared_mask():
    parent = CarrierModel(3, 16, "PRE_BODY")
    before = module_sha256(parent)
    a, mask_a = damage_host(parent, 0.5, 14)
    b, mask_b = damage_host(parent, 0.5, 14)
    assert mask_a == mask_b and module_sha256(a) == module_sha256(b)
    assert module_sha256(parent) == before
    assert not torch.equal(a.head["body"][0].weight, parent.head["body"][0].weight)
    assert not torch.equal(a.head["readout"][1].weight, parent.head["readout"][1].weight)


def test_noop_memory_invariant():
    panel = MechanisticDataset(
        Mechanism.SET_EPISODIC, ArenaSplit.POSTFREEZE_ECOLOGY, seed=17, examples=32
    )
    model = CarrierModel(3, 8, "PRE_BODY")
    result = state_diagnostic(model, panel, 17, 4, torch.device("cpu"))
    assert result["natural_minus_reset"] == result["natural_minus_permuted"] == 0


def test_calibration_cannot_expand_until_success():
    config = settings()
    rows = []
    for updates in config["pretrain_grid"]:
        for _ in range(18):
            rows.append(
                {
                    "identity": {"updates": updates},
                    "mastery_accuracy": 0.5,
                    "lesions": [
                        {"fraction": f, "accuracy": 0.5, "drop": 0.0}
                        for f in config["lesion_fraction_grid"]
                    ],
                }
            )
    assert resolve_calibration(config, rows)["status"] == "CALIBRATION_FAILED_DO_NOT_RUN_MAIN"
    for row in rows:
        if row["identity"]["updates"] >= 512:
            row["mastery_accuracy"] = 0.95
            row["lesions"][1].update(accuracy=0.7, drop=0.25)
    resolved = resolve_calibration(config, rows)
    assert resolved["pretrain_updates"] == 512 and resolved["lesion_fraction"] == 0.5


def test_complete_context_and_idempotent_resume(tmp_path):
    config = settings()
    config.update(
        pretrain_train_examples=32,
        qualification_examples=32,
        evaluation_examples=32,
        adaptation_train_examples=32,
        adaptation_updates=8,
        return_updates=8,
        lesion_repair_updates=8,
        curve_intervals=4,
        checkpoint_interval_updates=2,
    )
    resolved = {"pretrain_updates": 8, "lesion_fraction": 0.5}
    job = (config, resolved, genome_row(), 8, "PRE_BODY", str(tmp_path), "cpu")
    parent_job(job)
    reference_job(job)
    result = context_job(job)
    assert result["status"] == "COMPLETE"
    assert set(result["arms"]) == {"CANDIDATE", "NOOP", "PARAMETER_STATIC", "MAC_STATIC"}
    assert result == context_job(job)
    assert result["arms"]["CANDIDATE"]["repair_mask"] == result["arms"]["NOOP"]["repair_mask"]
    assert result["galaxy2_advance_allowed"] is False


def test_known_program_identity_cannot_change():
    row = genome_row()
    row["program_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="identity"):
        verified_from(row)


def test_partial_optimizer_checkpoint_resumes_exactly(tmp_path, monkeypatch):
    from neurodev_galaxy2 import twins

    config = settings()
    config.update(curve_intervals=4, checkpoint_interval_updates=2)
    train = LinearAnchor(15, "train", 64, "SET")
    report = LinearAnchor(15, "eval", 64, "SET")
    device = torch.device("cpu")
    baseline = fit(
        CarrierModel(13, 8, "PRE_BODY"),
        train,
        report,
        8,
        19,
        "train",
        config,
        tmp_path / "continuous",
        device,
    )
    original = twins.save_checkpoint

    def interrupted(path, state):
        original(path, state)
        if state["update"] == 4:
            raise RuntimeError("simulated process interruption")

    monkeypatch.setattr(twins, "save_checkpoint", interrupted)
    with pytest.raises(RuntimeError, match="interruption"):
        fit(
            CarrierModel(13, 8, "PRE_BODY"),
            train,
            report,
            8,
            19,
            "train",
            config,
            tmp_path / "resumed",
            device,
        )
    monkeypatch.setattr(twins, "save_checkpoint", original)
    resumed = fit(
        CarrierModel(13, 8, "PRE_BODY"),
        train,
        report,
        8,
        19,
        "train",
        config,
        tmp_path / "resumed",
        device,
    )
    assert resumed["model_sha256"] == baseline["model_sha256"]
    assert resumed["curve"] == baseline["curve"]


def test_candidate_numerical_failure_is_not_replaced(tmp_path, monkeypatch):
    from galaxy2_r14 import study

    config = settings()
    config.update(
        pretrain_train_examples=32,
        qualification_examples=32,
        evaluation_examples=32,
        adaptation_train_examples=32,
        adaptation_updates=8,
        return_updates=8,
        lesion_repair_updates=8,
        curve_intervals=4,
        checkpoint_interval_updates=2,
    )
    job = (
        config,
        {"pretrain_updates": 8, "lesion_fraction": 0.5},
        genome_row(),
        8,
        "PRE_BODY",
        str(tmp_path),
        "cpu",
    )
    parent_job(job)
    reference_job(job)
    original = study.evaluate_arm

    def reject(model, *args, **kwargs):
        if model.is_program:
            raise FloatingPointError("deliberate candidate failure")
        return original(model, *args, **kwargs)

    monkeypatch.setattr(study, "evaluate_arm", reject)
    result = context_job(job)
    assert result["status"] == "COMPLETE_WITH_REJECTION"
    assert "CANDIDATE" not in result["arms"]
    assert not result["effects"]
    assert result["failures"]["CANDIDATE"]["replaced"] is False
    assert {"PARAMETER_STATIC", "MAC_STATIC", "NOOP"} == set(result["arms"])
