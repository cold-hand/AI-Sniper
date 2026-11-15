import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)} vram={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}GiB", flush=True)

try:
    import bitsandbytes as bnb

    print(f"bnb={bnb.__version__}", flush=True)
except Exception as error:
    print(f"bnb import failed: {error}", flush=True)

from ai_sniper.infrastructure.config import Settings
from ai_sniper.infrastructure.huggingface import HuggingFaceLanguageModel, load_causal_lm, load_hf_tokenizer, resolve_device

settings = Settings.from_env()
started = time.perf_counter()
model = load_causal_lm(settings.hf_observer_model, device=resolve_device(settings.device), load_in_4bit=settings.load_in_4bit)
print(f"load: {time.perf_counter() - started:.1f}s", flush=True)

device_map = getattr(model, "hf_device_map", None)
if device_map:
    summary: dict[str, int] = {}
    for value in device_map.values():
        summary[str(value)] = summary.get(str(value), 0) + 1
    print(f"hf_device_map summary: {summary}", flush=True)

tokenizer = load_hf_tokenizer(settings.hf_observer_model)
TEXT = (
    "Dr. Capy Cosmos, a capybara unlike any other, astounded the scientific community with "
    "his groundbreaking research in astrophysics. With his keen sense of observation and "
    "unparalleled ability to interpret cosmic data, he uncovered new insights into the "
    "mysteries of black holes and the origins of the universe."
)
ids = tokenizer.encode(TEXT) or tokenizer(text=TEXT).input_ids
print(f"tokens={len(ids)}", flush=True)

adapter = HuggingFaceLanguageModel(tokenizer=tokenizer, model=model, top_k=settings.hf_top_k, max_token_observed=settings.max_token_observed)
for i in range(3):
    started = time.perf_counter()
    stats = adapter.next_token_stats(TEXT)
    print(f"forward {i}: {time.perf_counter() - started:.2f}s positions={len(stats)}", flush=True)

if torch.cuda.is_available():
    print(f"cuda mem allocated: {torch.cuda.memory_allocated() / 2**30:.2f}GiB", flush=True)
