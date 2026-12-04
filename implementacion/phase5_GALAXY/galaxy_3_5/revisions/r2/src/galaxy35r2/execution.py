"""Technical E1: serialize tiny shared-ledger transactions, not scientific workers.

The original frozen learner remains byte-identical. Spawned workers import this
entry point and install the same narrow ledger-lock adapter before fitting.
"""

from __future__ import annotations

import contextlib
import fcntl
import time
from pathlib import Path

from neurodev_galaxy2.durability import load_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256

from . import learning
from .common import ART, put


@contextlib.contextmanager
def ledger_aware_lock(path):
    path = Path(path)
    if path.name != ".ledger.lock":
        with worker_lock(path):
            yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        deadline = time.monotonic() + 10
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("shared fit ledger lock timed out") from None
                time.sleep(0.01)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


learning.worker_lock = ledger_aware_lock


def main():
    frozen = load_json(ART / "learning/freeze.json")
    for path, digest in frozen["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError("original frozen learner changed")
    put(
        ART / "learning/execution_patch_E1.json",
        {
            "adapter_sha256": file_sha256(Path(__file__)),
            "original_freeze_sha256": file_sha256(ART / "learning/freeze.json"),
            "change": "bounded waiting only for shared ledger; job exclusion locks unchanged",
            "models_seeds_labels_budgets_unchanged": True,
            "completed_fits_before_patch": ["C0_fold0_seed3512"],
            "failed_before_fit_reservation": "C0_fold0_seed3511",
            "new_corrective_fits": 0,
        },
    )
    from .cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
