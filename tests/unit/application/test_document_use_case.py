import pytest

from ai_sniper.application.document_use_case import InspectDocumentUseCase
from ai_sniper.domain.ensemble import LogisticEnsembleScorer
from ai_sniper.domain.layer4.method import SentenceScore, WindowedDocumentResult


class FakeWindowed:
    def __init__(self, share: float = 80.0) -> None:
        self._share = share
        self.calls: list[str] = []

    def inspect_document(self, text: str) -> WindowedDocumentResult:
        self.calls.append(text)
        return WindowedDocumentResult(
            window_logits=[1.0, 2.0, 3.0],
            sentence_scores=[
                SentenceScore(text="first one.", ai_probability=0.9),
                SentenceScore(text="second one.", ai_probability=0.2),
            ],
            estimated_ai_share=self._share,
            window_config={"words": 120, "stride": 60},
        )


class FakeFloatMethod:
    def __init__(self, value: float) -> None:
        self._value = value

    def inspect(self, text: str) -> float:
        return self._value


class FakeJudge:
    """Mimics LlmJudgeInspector.inspect_rich / inspect."""

    def inspect(self, text: str) -> float:
        return self.inspect_rich(text)[0]

    def inspect_rich(self, text: str) -> tuple[float, float, str]:
        return 4.5, 2.0, "fake judge reason"


def make_scorer():
    return LogisticEnsembleScorer(
        bias=0.0,
        weights={
            "window_logit_mean": 1.0,
            "window_logit_p90": 1.0,
            "window_logit_std": 0.0,
            "estimated_ai_share": 0.0,
            "binoculars": 0.0,
            "stylometry": 0.0,
            "llm_judge": 0.0,
            "llm_judge_specificity": 0.0,
        },
        feature_order=[
            "window_logit_mean",
            "window_logit_p90",
            "window_logit_std",
            "estimated_ai_share",
            "binoculars",
            "stylometry",
            "llm_judge",
            "llm_judge_specificity",
        ],
    )


def make_use_case(share: float = 80.0):
    windowed = FakeWindowed(share=share)
    use_case = InspectDocumentUseCase(
        windowed,
        {"binoculars": FakeFloatMethod(1.2), "stylometry": FakeFloatMethod(0.4), "llm_judge": FakeJudge()},
        make_scorer(),
        share_review_threshold=70.0,
    )
    return use_case, windowed


def test_document_result_carries_all_fields():
    use_case, windowed = make_use_case(share=80.0)
    result = use_case.execute("some post text")
    assert windowed.calls == ["some post text"]  # windowed method runs once on the full text
    assert result.layer_scores["window_logit_mean"] == pytest.approx(2.0)
    assert result.layer_scores["window_logit_std"] == pytest.approx(0.816496580927726)
    assert result.layer_scores["binoculars"] == pytest.approx(1.2)
    assert result.layer_scores["llm_judge"] == pytest.approx(4.5)
    assert result.layer_scores["llm_judge_specificity"] == pytest.approx(2.0)
    assert result.estimated_ai_share == pytest.approx(80.0)
    assert result.sentence_scores == [
        {"text": "first one.", "ai_probability": pytest.approx(0.9)},
        {"text": "second one.", "ai_probability": pytest.approx(0.2)},
    ]
    assert result.window_config == {"words": 120, "stride": 60}


def test_review_policy_flags_high_share_and_high_likelihood():
    use_case, _windowed = make_use_case(share=80.0)
    result = use_case.execute("text")
    # scorer: mean 2 + p90 ~2.9 -> likelihood ~99.6% > 65 and share 80 >= 70
    assert result.review_policy["flag_for_review"] is True
    assert result.flag_for_review is True


def test_review_policy_no_flag_for_low_share():
    use_case, _windowed = make_use_case(share=30.0)
    result = use_case.execute("text")
    # high likelihood but share under the 70 review threshold -> not fully AI by rule
    assert result.review_policy["flag_for_review"] is False


def test_review_policy_no_flag_for_low_likelihood():
    # negative logits drive both likelihood and share down
    class FakeWindowedLow(FakeWindowed):
        def inspect_document(self, text: str) -> WindowedDocumentResult:
            base = super().inspect_document(text)
            return WindowedDocumentResult(
                window_logits=[-3.0],
                sentence_scores=[SentenceScore(text="s.", ai_probability=0.1)],
                estimated_ai_share=80.0,  # high share but tiny likelihood
                window_config={"words": 120, "stride": 60},
            )

    use_case = InspectDocumentUseCase(
        FakeWindowedLow(),
        {"binoculars": FakeFloatMethod(1.0), "stylometry": FakeFloatMethod(0.0)},
        make_scorer(),
        share_review_threshold=70.0,
    )
    result = use_case.execute("text")
    assert result.ai_likelihood < 65.0
    assert result.review_policy["flag_for_review"] is False


def test_dead_float_layer_is_omitted_gracefully():
    class Bomb:
        def inspect(self, text: str) -> float:
            raise RuntimeError("layer down")

    windowed = FakeWindowed()
    use_case = InspectDocumentUseCase(
        windowed,
        {"binoculars": Bomb(), "stylometry": FakeFloatMethod(0.4)},
        make_scorer(),
    )
    result = use_case.execute("text")
    assert "binoculars" not in result.layer_scores
    assert result.layer_scores["stylometry"] == pytest.approx(0.4)


def test_cloud_only_dual_judge_scores_both_rich_and_flags_on_likelihood():
    class FakeSecondaryJudge:
        def inspect(self, text: str) -> float:
            return 4.6

        def inspect_rich(self, text: str) -> tuple[float, float, str]:
            return 4.6, 1.5, "secondary reason"

    scorer = LogisticEnsembleScorer(
        bias=-10.4341,
        weights={"llm_judge": 0.3257, "llm_judge_secondary": 2.583},
        feature_order=["llm_judge", "llm_judge_secondary"],
    )
    use_case = InspectDocumentUseCase(
        None,
        {"llm_judge": FakeJudge(), "llm_judge_secondary": FakeSecondaryJudge()},
        scorer,
    )
    result = use_case.execute("a reddit post")
    assert result.layer_scores["llm_judge"] == pytest.approx(4.5)
    assert result.layer_scores["llm_judge_specificity"] == pytest.approx(2.0)
    assert result.layer_scores["llm_judge_secondary"] == pytest.approx(4.6)
    assert result.layer_scores["llm_judge_secondary_specificity"] == pytest.approx(1.5)
    assert result.estimated_ai_share == 0.0
    assert result.sentence_scores == []
    assert "fake judge reason" in (result.judge_reasoning or "")
    assert "secondary reason" in (result.judge_reasoning or "")
    assert result.window_config == {"mode": "cloud_only"}
    assert result.ai_likelihood > 65.0
    assert result.flag_for_review is True
    assert "moderator review only" in result.review_policy["rule"]


def test_cloud_only_dual_judge_does_not_flag_low_likelihood():
    class FakeHumanJudge:
        def __init__(self, score: float) -> None:
            self._score = score

        def inspect(self, text: str) -> float:
            return self._score

        def inspect_rich(self, text: str) -> tuple[float, float, str]:
            return self._score, 4.5, "fake reason"

    scorer = LogisticEnsembleScorer(
        bias=-10.4341,
        weights={"llm_judge": 0.3257, "llm_judge_secondary": 2.583},
        feature_order=["llm_judge", "llm_judge_secondary"],
    )
    use_case = InspectDocumentUseCase(
        None,
        {"llm_judge": FakeHumanJudge(1.2), "llm_judge_secondary": FakeHumanJudge(1.5)},
        scorer,
    )
    result = use_case.execute("normal human reddit post")
    assert result.ai_likelihood < 35.0
    assert result.verdict == "unlikely"
    assert result.flag_for_review is False
