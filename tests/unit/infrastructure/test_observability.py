"""Offline tests for the observability port and the Langfuse sink."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ai_sniper.application.observability import NoopObservationSink
from ai_sniper.infrastructure.observability import build_observability_sink, weights_sha256_of


def test_noop_sink_accepts_calls_and_does_nothing() -> None:
    sink = NoopObservationSink()
    assert (
        sink.trace_inspection("x", text="hello", output={"a": 1}, latency_ms=1.0, metadata={"m": 1}) is None
    )


def test_factory_is_noop_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    settings = SimpleNamespace(document_weights_path="does-not-matter.json")
    assert isinstance(build_observability_sink(settings), NoopObservationSink)


def test_factory_degrades_to_noop_on_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keys set but sink construction fails -> Noop, never an exception."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    settings = SimpleNamespace(
        document_weights_path="does-not-matter.json",
        window_words=200,
        window_stride_words=100,
        share_review_threshold=70,
    )

    def broken_import(name, *args, **kwargs):
        raise AssertionError("langfuse import must not happen in this test")

    import sys

    monkeypatch.setitem(sys.modules, "langfuse", None)  # import failure path
    assert isinstance(build_observability_sink(settings), NoopObservationSink)
    del sys.modules["langfuse"]
    del broken_import


def test_weights_sha256_of_missing_file_is_unknown(tmp_path) -> None:
    assert weights_sha256_of(tmp_path / "missing.json") == "unknown"


def test_langfuse_sink_traces_and_swallows_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Built sink records name/input/output/metadata and never raises."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://localhost:3000")

    class StubSpan:
        def __init__(self) -> None:
            self.updates: list[dict] = []
            self.ended = False

        def update(self, **kwargs) -> None:
            self.updates.append(kwargs)

        def end(self) -> None:
            self.ended = True

    class StubLangfuse:
        def __init__(self) -> None:
            self.started: list[dict] = []

        def start_observation(self, **kwargs) -> StubSpan:
            self.started.append(kwargs)
            return StubSpan()

    import sys
    import types

    module = types.ModuleType("langfuse")
    client = StubLangfuse()
    setattr(module, "get_client", lambda: client)
    monkeypatch.setitem(sys.modules, "langfuse", module)

    from ai_sniper.infrastructure.observability.langfuse_sink import LangfuseObservationSink

    sink = LangfuseObservationSink(
        weights_sha="abc123",
        window_words=200,
        window_stride_words=100,
        share_review_threshold=70,
    )
    sink.trace_inspection(
        "document-inspect",
        text="a" * 9000,
        output={"ai_likelihood": 91.2, "verdict": "likely"},
        latency_ms=1510.0,
        metadata={"path": "document"},
    )
    assert len(client.started) == 1
    started = client.started[0]
    assert started["name"] == "document-inspect"
    assert started["input"]["text"] == "a" * 8000  # truncated to the head
    assert started["metadata"]["weights_sha256"] == "abc123"
    assert started["metadata"]["share_review_threshold"] == 70
    assert started["metadata"]["path"] == "document"


def test_langfuse_sink_never_breaks_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")

    class ExplodingSpan:
        def update(self, **kwargs):
            raise RuntimeError("otel backend down")

        def end(self) -> None:
            raise RuntimeError("otel backend down")

    class ExplodingClient:
        def start_observation(self, **kwargs) -> ExplodingSpan:
            raise RuntimeError("otel backend down")
            return ExplodingSpan()  # pragma: no cover

    import sys
    import types

    module = types.ModuleType("langfuse")
    client = ExplodingClient()
    setattr(module, "get_client", lambda: client)
    monkeypatch.setitem(sys.modules, "langfuse", module)

    from ai_sniper.infrastructure.observability.langfuse_sink import LangfuseObservationSink

    sink = LangfuseObservationSink(
        weights_sha="abc",
        window_words=200,
        window_stride_words=100,
        share_review_threshold=70,
    )
    # Must not raise despite the exploded backend:
    sink.trace_inspection("method-inspect", text="t", output={"score": 1.0}, latency_ms=2.0, metadata={})
    sink.flush()
