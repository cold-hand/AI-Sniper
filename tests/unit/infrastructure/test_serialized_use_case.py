"""Unit tests for the serialized scoring guard (shared Ollama slot)."""

import threading
import time

from ai_sniper.application import InspectResult, MethodRegistry
from ai_sniper.domain.layer1 import DetectionMethod
from ai_sniper.infrastructure import SerializedInspectUseCase


class SleepyMethod(DetectionMethod):
    def __init__(self) -> None:
        self.calls: list[tuple[float, float]] = []

    def inspect(self, text: str) -> float:
        start = time.perf_counter()
        time.sleep(0.2)
        self.calls.append((start, time.perf_counter()))
        return 1.0


class OverlappingRegistry(MethodRegistry):
    def __init__(self, method: SleepyMethod) -> None:
        self._method = method

    def get(self, name: str) -> DetectionMethod:
        return self._method

    def names(self) -> list[str]:
        return ["binoculars"]

    def default_name(self) -> str:
        return "binoculars"


class FakeInnerUseCase:
    def __init__(self, method: SleepyMethod) -> None:
        self._method = method

    def execute(self, text: str, method: str | None = None) -> InspectResult:
        return InspectResult(method="binoculars", score=self._method.inspect(text))


def test_execute_returns_wrapped_result():
    wrapped = SleepyMethod()
    use_case = SerializedInspectUseCase(FakeInnerUseCase(wrapped))
    result = use_case.execute("text")
    assert isinstance(result, InspectResult)
    assert (result.method, result.score) == ("binoculars", 1.0)


def test_concurrent_calls_do_not_overlap():
    wrapped = SleepyMethod()
    barrier = threading.Barrier(3)
    use_case = SerializedInspectUseCase(FakeInnerUseCase(wrapped))

    def run():
        barrier.wait()
        use_case.execute("text")

    threads = [threading.Thread(target=run) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(wrapped.calls) == 3
    intervals = wrapped.calls
    for i, (start_i, end_i) in enumerate(intervals):
        for start_j, end_j in intervals[i + 1 :]:
            overlap = start_i < end_j and start_j < end_i
            assert not overlap, "scoring calls must be serialized"


def test_text_only_use_case_is_supported():
    class TextOnlyUseCase:
        def __init__(self) -> None:
            self.texts: list[str] = []

        def execute(self, text: str) -> InspectResult:
            self.texts.append(text)
            return InspectResult(method="desklib", score=2.5)

    inner = TextOnlyUseCase()
    wrapped = SerializedInspectUseCase(inner)
    assert wrapped.execute("some text").score == 2.5
    assert inner.texts == ["some text"]
