from galaxy50.audit import hit, contrast, outer
from galaxy50.data import panel
from galaxy50.common import design


def test_censoring_not_fake_success():
    curve = [
        dict(update=s, tasks={"A": dict(accuracy=0.5)})
        for s in (0, 32, 64, 128, 256, 512)
    ]
    assert hit(curve, "A", 0.8)["updates"] is None
    assert hit(curve, "A", 0.8)["censored"]
    assert hit(curve, "A", 0.5)["updates"] == 0


def test_paired_bootstrap_unit_context():
    rows = []
    for q in design():
        rows.extend(
            [dict(query=q, policy=p, score=v) for p, v in (("A", 0.6), ("B", 0.5))]
        )
    c = contrast(rows, "A", "B", "score")
    assert c["n"] == 32
    assert abs(c["mean_pp"] - 10) < 1e-10
    assert all(abs(x - 10) < 1e-10 for x in c["ci95_pp"])


def test_split_hashes_disjoint():
    q = dict(id="G50_AUDIT_TECHNICAL", layout="GRID", order=0, replica=-1)
    for task in ("A", "B", "C"):
        hashes = [
            panel(q, task, role).sha256 for role in ("train", "inner", "recovery")
        ] + [outer(q, task).sha256]
        assert len(set(hashes)) == 4
