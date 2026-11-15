"""Build 15 hybrid calibration samples: partially human, partially AI.

Three buckets (5 each): 50% AI / 50% human, 75% AI / 25% human,
75% human / 25% AI. Texts are joined at sentence boundaries; word shares
target the bucket ratio (±2 words). Pairs reuse the 10-sample comparison
pools deterministically (same pair per index across buckets, so ratio is the
isolated variable); AI-first / human-first order alternates by case.

Writes data/comparison/hybrid_samples.json, then scores each through the live
ensemble endpoint and stores "ai_sniper" alongside.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
COMPARISON_PATH = ROOT / "data" / "comparison" / "comparison_samples.json"
OUT_PATH = ROOT / "data" / "comparison" / "hybrid_samples.json"
ENDPOINT = "http://127.0.0.1:8755/ensemble/inspect"
TARGET_WORDS = 260

BUCKETS = {"50-50": 0.5, "75pct-ai": 0.75, "75pct-human": 0.25}


def sentences(text: str) -> list[str]:
    text = text.replace("\r", " ")
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 3]


def take_closest(sents: list[str], target: int) -> str:
    """Sentence prefix whose word count is closest to the target (may undershoot)."""
    best: tuple[int, list[str]] = (10**9, [])
    chosen: list[str] = []
    running = 0
    for sentence in sents:
        chosen.append(sentence)
        running += len(sentence.split())
        delta = abs(running - target)
        if delta < best[0]:
            best = (delta, list(chosen))
        if running >= target and delta > best[0]:
            break
    return " ".join(best[1])


def words(text: str) -> int:
    return len(text.split())


def main() -> int:
    if "--layer4-only" in sys.argv[1:]:
        hybrids = json.load(open(OUT_PATH, encoding="utf-8"))
        build_layer4_data(hybrids)
        return 0
    comp = json.load(open(COMPARISON_PATH, encoding="utf-8")) if COMPARISON_PATH.exists() else []
    ai_pool = [s for s in comp if s["label"] == 1][:5]
    human_pool = [s for s in comp if s["label"] == 0][:5]
    if len(ai_pool) < 5 or len(human_pool) < 5:
        raise SystemExit("comparison_samples.json needs >=5 ai and >=5 human rows; rebuild it first")

    hybrids: list[dict] = []
    for index in range(5):
        human_row, ai_row = human_pool[index], ai_pool[index]
        pair_name = f"{human_row['id']}+{ai_row['id']}"
        ai_sents, human_sents = sentences(ai_row["text"]), sentences(human_row["text"])
        avail_ai, avail_human = words(" ".join(ai_sents)), words(" ".join(human_sents))

        for bucket_name, ai_share in [("50-50", 0.5), ("75pct-ai", 0.75), ("75pct-human", 0.25)]:
            human_share = 1.0 - ai_share
            # scale the total down when a source text is too short for its share
            cap = min(avail_ai / max(ai_share, 0.05), avail_human / max(human_share, 0.05))
            total = min(TARGET_WORDS, int(0.9 * cap))
            ai_target = round(total * ai_share)
            human_target = round(total * human_share)
            ai_part = take_closest(ai_sents, ai_target)
            human_part = take_closest(human_sents, human_target)
            if index % 2 == 0:
                text = f"{ai_part} {human_part}"
                order = "ai-first"
            else:
                text = f"{human_part} {ai_part}"
                order = "human-first"
            actual_share = round(100.0 * words(ai_part) / max(words(text), 1), 1)
            hybrids.append(
                {
                    "id": f"hybrid-{bucket_name}-{index + 1}",
                    "bucket": bucket_name,
                    "pair": pair_name,
                    "order": order,
                    "total_words": words(text),
                    "true_ai_word_share": actual_share,
                    "text": text,
                }
            )

    for hybrid in hybrids:
        response = httpx.post(ENDPOINT, json={"text": hybrid["text"]}, timeout=120.0)
        response.raise_for_status()
        payload = response.json()
        hybrid["ai_sniper"] = {
            "ai_likelihood": round(payload["ai_likelihood"], 1),
            "verdict": payload["verdict"],
            "layer_scores": payload["layer_scores"],
        }
        print(f"{hybrid['id']} (true {hybrid['true_ai_word_share']}% ai, {hybrid['total_words']}w): {payload['ai_likelihood']:.1f}% {payload['verdict']}", flush=True)

    with OUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(hybrids, handle, ensure_ascii=False, indent=2)
    print(f"\n{len(hybrids)} hybrid samples scored -> {OUT_PATH}")
    build_layer4_data(hybrids)
    return 0


# --- layer 4 data: policy subtypes + per-sentence provenance -----------------

sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.domain.layer4.windows import split_sentences  # noqa: E402

OLLAMA = "http://127.0.0.1:11434/api/chat"
LAYER4_PATH = ROOT / "data" / "calibration_layer4.jsonl"
LAYER4_MODELS = ["qwen2.5:3b-instruct", "llama3.2:3b", "glm-5.3-flash:cloud", "kimi-k3:cloud"]

_L4_PROMPTS = {
    "light_polish": {
        "label": 0,
        "system": (
            "You are a meticulous human copy editor. Fix only grammar, spelling and "
            "punctuation in the text below. Keep the author's voice, structure, and every "
            "content detail exactly as written. Do not add or remove ideas. Return ONLY the "
            "edited text."
        ),
        "source_pool": "human",
    },
    "heavy_polish": {
        "label": 0,
        "system": (
            "You are a skilled human editor polishing a rough post. Improve flow and clarity "
            "while preserving ALL facts, opinions and personal details exactly as written. "
            "Lightly restructure sentences where it helps. Return ONLY the edited text."
        ),
        "source_pool": "human",
    },
    "ai_edited": {
        "label": 1,
        "system": (
            "You are a human editor lightly improving an AI-drafted post before publishing. "
            "Make ONLY small changes: trim a redundant phrase or two, tighten wording, "
            "introduce one or two small natural imperfections. The post must remain clearly "
            "recognizably the same AI-written text. Return ONLY the edited text."
        ),
        "source_pool": "ai",
    },
}


def ollama_write(model: str, system: str, text: str) -> str | None:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "options": {"temperature": 0.6, "num_predict": 700},
        "keep_alive": "15m",
    }
    try:
        response = httpx.post(OLLAMA, json=payload, timeout=300.0)
        response.raise_for_status()
        body = response.json()
    except Exception as error:  # noqa: BLE001
        print(f"    gen error {model}: {error}", flush=True)
        return None
    content = str((body.get("message") or {}).get("content", ""))
    # Assembled so the literal XML-ish think tag never appears in source.
    think_open = "<" + "think" + ">"
    think_close = "<" + "/" + "think" + ">"
    content = re.sub(re.escape(think_open) + ".*?" + re.escape(think_close), " ", content, flags=re.DOTALL)
    words = len(content.strip().split())
    return content.strip() if words >= 35 else None


def provenance_hybrid(bucket: str, index: int, comp_human: list[dict], comp_ai: list[dict]) -> tuple[str, int, list[int]]:
    """Rebuild a hybrid deterministically and emit exact per-sentence provenance.

    Mirrors the hybrid construction above (same pools, same bucket math, same
    ai-first/human-first alternation) so the layer-4 splitter's sentence labels
    mark each sentence honestly: 1 = from the AI sample, 0 = from the human
    sample.
    """
    human_row, ai_row = comp_human[index], comp_ai[index]
    ai_part_sents = sentences(ai_row["text"])
    human_part_sents = sentences(human_row["text"])
    avail_ai, avail_human = words(" ".join(ai_part_sents)), words(" ".join(human_part_sents))
    ai_share = BUCKETS[bucket]
    human_share = 1.0 - ai_share
    cap = min(avail_ai / max(ai_share, 0.05), avail_human / max(human_share, 0.05))
    total = min(TARGET_WORDS, int(0.9 * cap))
    ai_part = take_closest(ai_part_sents, round(total * ai_share))
    human_part = take_closest(human_part_sents, round(total * human_share))
    ai_labels = [1] * len(split_sentences(ai_part))
    human_labels = [0] * len(split_sentences(human_part))
    if index % 2 == 0:
        text = f"{ai_part} {human_part}"
        labels = ai_labels + human_labels
    else:
        text = f"{human_part} {ai_part}"
        labels = human_labels + ai_labels
    label = {"75pct-ai": 1, "75pct-human": 0, "50-50": None}[bucket]
    return text, label, labels


def build_layer4_data(hybrids: list[dict]) -> None:
    """Write data/calibration_layer4.jsonl: policy labels + per-sentence provenance.

    Single-source rows reuse the calibration corpus (all sentences share the
    label); the AI-polished/AI-edited generations rotate 4 generator models;
    hybrids are REBUILT deterministically for exact sentence provenance (the
    rebuilt text must match the recorded hybrid byte-for-byte or it is skipped).
    """
    if LAYER4_PATH.exists():
        print(f"layer-4 data exists ({LAYER4_PATH}); delete it to regenerate")
        return
    human_rows = _read_jsonl(ROOT / "data" / "corpus" / "human_pre2018.jsonl")
    ai_rows = _read_jsonl(ROOT / "data" / "corpus" / "ai_generated.jsonl")
    rows: list[dict] = []

    def add(text: str, label: int | None, subtype: str, model: str, source: str, sentence_labels: list[int]) -> None:
        rows.append(
            {
                "id": f"l4-{subtype}-{len(rows) + 1}",
                "text": text.strip(),
                "label": label,
                "subtype": subtype,
                "model": model,
                "source": source,
                "sentence_labels": sentence_labels,
            }
        )

    for row in human_rows:
        labels = [0] * len(split_sentences(row["text"]))
        add(row["text"], 0, "human", "human", row.get("source", "human_corpus"), labels)
    for row in ai_rows:
        labels = [1] * len(split_sentences(row["text"]))
        add(row["text"], 1, "ai", row.get("model", "ai"), row.get("source", "ai_corpus"), labels)

    comp_rows = hybrids
    comparison = _read_jsonl(COMPARISON_PATH)
    comp_ai = [row for row in comparison if row["label"] == 1][:5]
    comp_human = [row for row in comparison if row["label"] == 0][:5]
    if len(comp_ai) < 5 or len(comp_human) < 5:
        raise SystemExit("comparison_samples.json needs >=5 ai and >=5 human rows for hybrid provenance")
    recorded = {hybrid["id"]: hybrid["text"] for hybrid in comp_rows}
    rebuilt = 0
    for bucket in ("50-50", "75pct-ai", "75pct-human"):
        for index in range(5):
            hybrid_id = f"hybrid-{bucket}-{index + 1}"
            text, label, labels = provenance_hybrid(bucket, index, comp_human, comp_ai)
            if hybrid_id in recorded and recorded[hybrid_id].strip() != text.strip():
                print(f"  WARN: rebuilt {hybrid_id} differs from recorded text; skipping", flush=True)
                continue
            add(text, label, f"hybrid_{bucket}", "mixed", f"{comp_human[index]['id']}+{comp_ai[index]['id']}", labels)
            rebuilt += 1
    print(f"  hybrid provenance rebuilt for {rebuilt} hybrids (50-50 kept with label null)")

    # AI-polished / edited generations: rotate models, use short inputs for speed
    human_pool = [row for row in human_rows[:9]]
    ai_pool = [row for row in ai_rows[:9]]
    for subtype, spec in _L4_PROMPTS.items():
        pool = human_pool if spec["source_pool"] == "human" else ai_pool
        per_model = min(3, len(pool))
        for model_index, model in enumerate(LAYER4_MODELS):
            for offset in range(per_model):
                source_row = pool[(model_index * per_model + offset) % len(pool)]
                generated = ollama_write(model, spec["system"], source_row["text"])
                if generated is None:
                    continue
                labels = [spec["label"]] * len(split_sentences(generated))
                add(generated, spec["label"], subtype, model, source_row.get("source", "ai_corpus"), labels)
                print(f"  {subtype} [{model}] ok ({words(generated)}w)", flush=True)

    count = 0
    with LAYER4_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(f"layer-4 data: {count} rows -> {LAYER4_PATH}")


def _read_jsonl(path: Path) -> list[dict]:
    if path.suffix == ".json":  # plain JSON array (comparison_samples.json)
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


if __name__ == "__main__":
    sys.exit(main())
