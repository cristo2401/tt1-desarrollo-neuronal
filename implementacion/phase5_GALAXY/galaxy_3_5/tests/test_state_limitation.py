"""Document a real boundary: strict closed-gate neutrality is not memory bootstrapping."""

import torch
from galaxy35.common import initialize
from galaxy35.runtime import PairCarrier
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, verify_program


def test_pure_memory_branch_cannot_open_from_zero_state_without_bootstrap():
    initialize()
    genome = ProgramGenome(
        Layout.SET,
        SearchStratum.CROSS_CALL_STATE,
        (Gene(GeneKind.WRITE_STATE), Gene(GeneKind.ADD_STATE)),
    )
    verified = verify_program(genome.to_program())
    row = {"genome": genome.to_dict(), "program_sha256": verified.program_sha256}
    model = PairCarrier(1, "PRE_BODY", layout="SET").install("P", row, seed=3)
    tokens = torch.randn(8, 8, 48)
    logits, state, writes = model(tokens, {})
    assert not state and writes == 0
    logits.square().mean().backward()
    assert float(model.gates["P"].grad) == 0
