import pytest

from ai_sniper.application import EnsembleResult, InspectEnsembleUseCase
from ai_sniper.domain.ensemble import EnsembleScore
from ai_sniper.domain.layer1 import InsufficientTextError


class FakeMethod:
    def __init__(self, value: float) -> None:
        self._value = value
        self.texts: list[str] = []

    def inspect(self, text: str) -> float:
        self.texts.append(text)
        return self._value


class FakeScorer:
    def __init__(self, result: EnsembleScore) -> None:
        self._result = result
        self.received: dict[str, float] | None = None

    def evaluate(self, layer_scores: dict[str, float]) -> EnsembleScore:
        self.received = dict(layer_scores)
        return self._result


def make_use_case():
    scorer = FakeScorer(EnsembleScore(ai_likelihood=88.4, verdict="likely"))
    methods = {"binoculars": FakeMethod(1.1412), "desklib": FakeMethod(4.18)}
    return InspectEnsembleUseCase(methods=methods, scorer=scorer), methods, scorer


def test_execute_scores_every_method_with_the_text():
    use_case, methods, scorer = make_use_case()
    use_case.execute("some text")
    assert methods["binoculars"].texts == ["some text"]
    assert methods["desklib"].texts == ["some text"]
    assert scorer.received == {"binoculars": 1.1412, "desklib": 4.18}


def test_returns_likelihood_verdict_and_layer_scores():
    use_case, _methods, _scorer = make_use_case()
    result = use_case.execute("some text")
    assert isinstance(result, EnsembleResult)
    assert result.ai_likelihood == 88.4
    assert result.verdict == "likely"
    assert result.layer_scores == {"binoculars": 1.1412, "desklib": 4.18}


def test_method_failures_are_omitted_from_layer_scores():
    class Boom:
        def inspect(self, text: str) -> float:
            raise InsufficientTextError("too short")

    scorer = FakeScorer(EnsembleScore(1.0, "unlikely"))
    use_case = InspectEnsembleUseCase(methods={"desklib": Boom(), "binoculars": FakeMethod(1.1)}, scorer=scorer)
    result = use_case.execute("x")
    assert scorer.received == {"binoculars": 1.1}
    assert result.layer_scores == {"binoculars": 1.1}


def test_all_methods_failing_raises_a_clean_error():
    class Boom:
        def inspect(self, text: str) -> float:
            raise InsufficientTextError("too short")

    use_case = InspectEnsembleUseCase(methods={"desklib": Boom()}, scorer=FakeScorer(EnsembleScore(1.0, "unlikely")))
    with pytest.raises(ValueError, match="all layer methods"):
        use_case.execute("x")


def test_rejects_empty_method_map():
    with pytest.raises(ValueError, match="at least one"):
        InspectEnsembleUseCase(methods={}, scorer=FakeScorer(EnsembleScore(1.0, "unlikely")))
