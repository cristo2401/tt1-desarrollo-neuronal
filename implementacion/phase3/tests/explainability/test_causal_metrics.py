from neurodev_phase3.explainability.causal_importance import ranking_accuracy, sign_accuracy


def test_causal_sign_and_ranking_accuracy() -> None:
    assert sign_accuracy((1, 0, -1), (0.4, 0.0, -0.2)) == 1.0
    assert (
        ranking_accuracy(
            ("useful", "zero", "harmful"),
            {
                "useful": 1.0,
                "zero": 0.0,
                "harmful": -1.0,
            },
        )
        == 1.0
    )
