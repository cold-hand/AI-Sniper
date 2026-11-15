import time

started = time.perf_counter()
import torch

print(f"torch import: {time.perf_counter() - started:.1f}s version={torch.__version__}", flush=True)
print(f"cuda available: {torch.cuda.is_available()}", flush=True)

started = time.perf_counter()
import transformers

print(f"transformers import: {time.perf_counter() - started:.1f}s version={transformers.__version__}", flush=True)

started = time.perf_counter()
from ai_sniper.infrastructure.huggingface import HuggingFaceLanguageModel, load_causal_lm

print(f"adapter import: {time.perf_counter() - started:.1f}s OK", flush=True)
