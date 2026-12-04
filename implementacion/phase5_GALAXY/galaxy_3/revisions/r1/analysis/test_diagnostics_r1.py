from diagnostics import protection_uncertainty


def population(noop=False, harm=False):
    return [
        {
            "noop": noop,
            "query": {"mechanism": str(m), "replica": s},
            "labels": [0.01, -0.1 if harm else 0, 0, 0, 0, 0],
        }
        for m in range(12)
        for s in range(4)
        for _ in range(2)
    ]


def test_abstention_cannot_claim_no_harm_evidence():
    x = protection_uncertainty(population(noop=True))
    assert x["interval95"] is None and x["cells"] == 0


def test_harm_bootstrap_keeps_receivers_grouped():
    x = protection_uncertainty(population(harm=True))
    assert x["cells"] == 48 and x["accepted"] == 96
    assert x["interval95"] == [1, 1] and x["harm_rate"] == 1
