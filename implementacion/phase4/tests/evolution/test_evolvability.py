from conftest import make_descriptor

from neurodev_phase4.evolution.evolvability import MutantOutcome, evolvability_metrics


def test_evolvability_metrics() -> None:
    outcomes = (
        MutantOutcome(0.4, make_descriptor(0.2)),
        MutantOutcome(0.7, make_descriptor(0.5)),
        MutantOutcome(0.8, make_descriptor(0.8)),
    )
    report = evolvability_metrics("parent", 0.6, outcomes, minimum_quality=0.5)
    assert report.viability == 2 / 3
    assert report.potential_gain == (0.1 + 0.2) / 3
    assert report.phenotype_diversity > 0
