import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from ai_sniper.infrastructure.config import Settings
from ai_sniper.infrastructure.huggingface import load_causal_lm, load_hf_tokenizer, resolve_device

settings = Settings.from_env()
TEXT = (
    "Dr. Capy Cosmos, a capybara unlike any other, astounded the scientific community with "
    "his groundbreaking research in astrophysics. With his keen sense of observation and "
    "unparalleled ability to interpret cosmic data, he uncovered new insights into the "
    "mysteries of black holes and the origins of the universe."
)

tokenizer = load_hf_tokenizer(settings.hf_observer_model)
ids = torch.tensor([tokenizer.encode(TEXT)], dtype=torch.long, device=resolve_device(settings.device))

model = load_causal_lm(
    settings.hf_observer_model,
    device=resolve_device(settings.device),
    load_in_4bit=settings.load_in_4bit,
)

def timeit(fn, label: str) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(f"{label}: {elapsed:.3f}s", flush=True)
    return result

with torch.inference_mode():
    timeit(lambda: model(torch.tensor([[1, 2, 3, 4]], device=ids.device)), "tiny forward (4 tokens)")
    out = timeit(lambda: model(ids), "full forward (59 tokens)")
    logits = out.logits.float()

    def post() -> float:
        lp = torch.log_softmax(logits, dim=-1)
        top = lp.topk(1000, dim=-1)
        return len(top.values)

    timeit(post, "post (log_softmax + topk 1000)")

with torch.inference_mode():
    for _ in range(2):
        timeit(lambda: model(ids), "full forward repeat")
