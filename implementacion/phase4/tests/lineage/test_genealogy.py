from neurodev_phase4.genome.representation import TypedGenome, zero_founder
from neurodev_phase4.lineage.genealogy import Genealogy


def test_parent_child_lineage_is_recorded() -> None:
    genealogy = Genealogy()
    parent = zero_founder("parent", "lineage")
    genealogy.register(parent, "island-0")
    child = TypedGenome(
        "child", "lineage", 1, (0.1,) * 64, ("parent",), "GAUSSIAN_MUTATION"
    )
    genealogy.register(child, "island-0")
    assert genealogy.records["child"].parent_ids == ("parent",)
    assert genealogy.ancestors("child") == ("parent",)


def test_genealogy_roundtrip_and_extinction() -> None:
    genealogy = Genealogy()
    genealogy.register(zero_founder("parent", "lineage-a"), "island-0")
    genealogy.record_extinctions(2, {"lineage-a", "lineage-b"}, {"lineage-a"})
    restored = Genealogy.from_state_dict(genealogy.state_dict())
    assert restored.state_dict() == genealogy.state_dict()
