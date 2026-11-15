from ai_sniper.infrastructure.layer2 import clear_layer2_models, load_desklib_model, load_desklib_tokenizer


def test_model_is_cached_per_repo_and_device():
    calls: list[tuple[str, str]] = []

    def loader(repo_id: str, device: str):
        calls.append((repo_id, device))
        return object()

    try:
        first = load_desklib_model("m/a", device="cpu", loader=loader)
        second = load_desklib_model("m/a", device="cpu", loader=loader)
        other = load_desklib_model("m/b", device="cpu", loader=loader)
        cuda = load_desklib_model("m/a", device="cuda", loader=loader)

        assert first is second
        assert other is not first
        assert cuda is not first
        assert calls == [("m/a", "cpu"), ("m/b", "cpu"), ("m/a", "cuda")]
    finally:
        clear_layer2_models()

    again = load_desklib_model("m/a", device="cpu", loader=loader)
    assert again is not first
    assert len(calls) == 4


def test_tokenizer_is_cached_per_repo():
    calls: list[str] = []

    def loader(repo_id: str):
        calls.append(repo_id)
        return object()

    try:
        first = load_desklib_tokenizer("t/a", loader=loader)
        second = load_desklib_tokenizer("t/a", loader=loader)
        other = load_desklib_tokenizer("t/b", loader=loader)
        assert first is second
        assert other is not first
        assert calls == ["t/a", "t/b"]
    finally:
        clear_layer2_models()
