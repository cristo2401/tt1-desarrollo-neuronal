import concurrent.futures as cf
import multiprocessing as mp
import torch
from galaxy51.common import initialize_worker, seed
from galaxy51.data import panel, fresh_root
from galaxy51.training import fit
from galaxy50.runtime import Organism, fingerprint


def train_fixture(directory):
    initialize_worker("cpu")
    q = dict(id="G51_TECH_SPAWN", layout="SET", order=0, replica=-1, split="TRAIN")
    m = Organism(seed("spawn"), "SET").install("P", fresh_root(q, "P"), seed=9)
    fit(
        m,
        "A",
        panel(q, "A", "train"),
        {"A": panel(q, "A", "inner")},
        updates=4,
        stream=99,
        directory=directory,
    )
    return fingerprint(m)


def test_spawn_after_parent_backward(tmp_path):
    x = torch.ones(1, requires_grad=True)
    (x * x).sum().backward()
    # A real importable module name is required by multiprocessing pickling.
    serial = train_fixture(tmp_path / "serial")
    with cf.ProcessPoolExecutor(
        max_workers=2, mp_context=mp.get_context("spawn")
    ) as pool:
        parallel = list(pool.map(train_fixture, [tmp_path / "one", tmp_path / "two"]))
    assert parallel == [serial, serial]
