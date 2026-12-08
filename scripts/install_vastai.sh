#!/usr/bin/env bash
# One-shot AI-Sniper install for a fresh vast.ai (or any CUDA Linux box) instance.
#
#   bash scripts/install_vastai.sh
#
# What it does:
#   1. installs uv + python 3.13 if missing
#   2. clones this repo into $DATA_ROOT (or uses the existing copy)
#   3. creates .venv and installs the project
#   4. downloads the stock HF models the served stack needs
#   5. (optional) installs Ollama + judge model, else the judge layer is omitted
#   6. starts uvicorn on 0.0.0.0:8755 and waits until it answers
#
# Env knobs:
#   REPO_URL=...      repo to clone           (default github.com/cold-hand/AI-Sniper)
#   GITHUB_TOKEN=...  clone token for private repos (weaves into the clone URL)
#   TORCH_WHEEL=...   pin torch build (default cu126 for Pascal; "" = PyPI)
#   DATA_ROOT=...     big-disk root           (default /workspace on vast.ai)
#   INSTALL_OLLAMA=0  skip judge layer        (default: install it)
#   HF_TOKEN=...      only needed for gated repos (not required for ours)
#
# Langfuse telemetry: this instance does NOT run the Langfuse stack (no docker).
# If you later tunnel to your home instance, append LANGFUSE_HOST/PUBLIC_KEY/
# SECRET_KEY to the generated .env and restart - the sink picks them up, and
# without them the server simply runs with a no-op sink (never blocks scoring).
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/cold-hand/AI-Sniper.git}"
# private repo? pass GITHUB_TOKEN: we auth with an http extraHeader composed
# at runtime so no credential ever appears in this file or in the clone URL.
GIT_AUTH=()
if [ -n "${GITHUB_TOKEN:-}" ]; then
    BASIC_AUTH=$(printf 'x-access-token:%s' "${GITHUB_TOKEN}" | base64 | tr -d '\n')
    GIT_AUTH=(-c "http.extraHeader=Authorization: Basic ${BASIC_AUTH}")
fi
DATA_ROOT="${DATA_ROOT:-/workspace}"
REPO_DIR="$DATA_ROOT/AI-Sniper"
HF_HOME_DIR="$DATA_ROOT/hf-home"
PYTHON_VERSION="3.13"
INSTALL_OLLAMA="${INSTALL_OLLAMA:-1}"
JUDGE_MODEL="qwen2.5:3b-instruct"
PORT="${PORT:-8755}"
HOST="${HOST:-0.0.0.0}"

log() { printf '\n[vastai] %s\n' "$1"; }

# --- 1. tooling -------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
    log "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

if ! command -v git >/dev/null 2>&1; then
    log "installing git"
    (apt-get update -y && apt-get install -y git curl) >/dev/null 2>&1 || true
fi

# --- 2. code (pull + reexec: never keep reading a file git just rewrote) ----
mkdir -p "$DATA_ROOT"
if [ -d "$REPO_DIR/.git" ]; then
    if [ -z "${_AI_SNIPER_REEXEC:-}" ]; then
        OLD_HEAD=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo none)
        git "${GIT_AUTH[@]}" -C "$REPO_DIR" fetch origin main >/dev/null 2>&1 || true
        git -C "$REPO_DIR" reset --hard -q origin/main 2>/dev/null || true
        NEW_HEAD=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo none)
        if [ "$OLD_HEAD" != "$NEW_HEAD" ] && [ "$NEW_HEAD" != "none" ]; then
            log "script updated ($OLD_HEAD -> $NEW_HEAD) - re-executing fresh copy"
            export _AI_SNIPER_REEXEC=1
            exec bash "$0" "$@"
        fi
    fi
else
    log "cloning into $REPO_DIR"
    git "${GIT_AUTH[@]}" clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

# --- 3. python env: venv, pinned torch FIRST, then project -------------------
if [ -x .venv/bin/python ]; then
    log ".venv already exists - reusing"
else
    log "creating .venv with python $PYTHON_VERSION"
    uv python install "$PYTHON_VERSION"
    uv venv --python "$PYTHON_VERSION" .venv
fi

# cu126 toolchain keeps Pascal (sm_61) support; cu126 wheels cover sm_61..sm_89.
# torch 2.7.1 default: newer cu126 wheels (2.12+) carry nvshmem/nccl
# linker-bundle mismatches (pytorch#183971). Pinning BEFORE the project deps
# gives one coherent resolve (2.7.1 + its cu12 nvidia deps); the later
# `-e .` step sees the pin satisfied and adds only runtime deps.
TORCH_WHEEL="${TORCH_WHEEL:-torch==2.7.1+cu126}"
if [ -n "$TORCH_WHEEL" ]; then
    PIN_VERSION="${TORCH_WHEEL#*==}"
    log "pinning $TORCH_WHEEL (before project deps)"
    # --reinstall-package torch: exact pin must WIN even when a different
    # torch is already installed (rerun after a version change)
    uv pip install --python .venv/bin/python --reinstall-package "torch" \
        "$TORCH_WHEEL" --index-url https://download.pytorch.org/whl/cu126
    .venv/bin/python -c "
import importlib.metadata as m, sys
v = m.version('torch')
print('torch resolved:', v)
sys.exit(0 if v == '$PIN_VERSION' else 1)
" || { log "torch pin did not take (resolved version differs) - aborting"; exit 1; }
fi

uv pip install --python .venv/bin/python -e .

# torch >=2.9 links libtorch_nvshmem.so; template images often carry a system
# nvshmem <=3.4.5 whose loader path shadows the pip wheel -> import dies with
# "undefined symbol: nvshmem_selected_device_transport". Installing the
# 3.6+ pip package (a symbol superset) and putting its lib dir FIRST in
# LD_LIBRARY_PATH at serve time (see below) keeps >=2.9 torch usable.
# (With the default 2.7.1 wheel this library is simply never linked.)
if ! uv pip install --python .venv/bin/python nvidia-nvshmem-cu12==3.6.5 2>/dev/null; then
    log "cu12 nvshmem wheel unavailable - trying cu13 build"
    uv pip install --python .venv/bin/python nvidia-nvshmem-cu13==3.6.5
fi

# --- 4. models --------------------------------------------------------------
log "downloading stock HF models into $HF_HOME_DIR"
HF_HOME="$HF_HOME_DIR" VIRTUAL_ENV="$REPO_DIR/.venv" uv run --project "$REPO_DIR" python - <<'PY'
from huggingface_hub import snapshot_download

for repo in ("Qwen/Qwen2.5-3B", "desklib/ai-text-detector-v1.01"):
    print(f"-> {repo}")
    snapshot_download(repo)
print("models ready")
PY

# --- 5. optional Ollama judge ------------------------------------------------
if [ "$INSTALL_OLLAMA" = "1" ]; then
    if ! command -v ollama >/dev/null 2>&1; then
        log "installing Ollama"
        curl -fsSL https://ollama.com/install.sh | sh || {
            log "ollama install failed - continuing WITHOUT the judge layer"
            INSTALL_OLLAMA=0
        }
    fi
    if [ "$INSTALL_OLLAMA" = "1" ]; then
        log "starting ollama serve + pulling $JUDGE_MODEL"
        (nohup ollama serve >"$DATA_ROOT/ollama.log" 2>&1 &) || true
        for _ in $(seq 1 30); do
            curl -sf http://127.0.0.1:11434/api/health >/dev/null 2>&1 && break
            sleep 1
        done
        ollama pull "$JUDGE_MODEL" || log "judge model pull failed - judge layer will be omitted"
    fi
else
    log "INSTALL_OLLAMA=0 - judge layer omitted (degrades gracefully)"
fi

# --- 6. config ----------------------------------------------------------------
if [ ! -f .env ]; then
    log "creating minimal .env (no secrets needed to serve)"
    cat > .env <<ENV
LANGFUSE_HOST=http://localhost:3000
ENV
    log "note: no LANGFUSE keys set - traces use the no-op sink (server unaffected)"
fi

# --- 7. serve -----------------------------------------------------------------
log "starting server on $HOST:$PORT"
rm -f "$DATA_ROOT/ai-sniper.env"
cat > "$DATA_ROOT/ai-sniper.env" <<ENV
HF_HOME=$HF_HOME_DIR
HF_HUB_ENABLE_HF_TRANSFER=1
DEVICE=${DEVICE:-cuda}
LOAD_IN_4BIT=${LOAD_IN_4BIT:-true}
OPENBLAS_NUM_THREADS=4
OMP_NUM_THREADS=4
MKL_NUM_THREADS=4
ENV
if [ -f "$REPO_DIR/.env" ]; then cat "$REPO_DIR/.env" >> "$DATA_ROOT/ai-sniper.env"; fi

set -a
source "$DATA_ROOT/ai-sniper.env"
set +a

# Vast/host templates often export LD_LIBRARY_PATH with system CUDA dirs that
# carry OLD copies of nvidia libs (nvshmem, nccl, cudnn...). torch's pip wheels
# bundle matching versions under site-packages/nvidia/*/lib, but LD_LIBRARY_PATH
# wins over wheel rpath - so it MUST point at the pip-bundled dirs first, else
# imports die with "undefined symbol" (nvshmem_selected_device_transport,
# ncclCommResume, ...). Prepend every nvidia pip lib dir.
SITE_DIR="$REPO_DIR/.venv/lib/python$PYTHON_VERSION/site-packages"
NVIDIA_LIBS=$(find "$SITE_DIR/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib 2>/dev/null | sort)
if [ -n "$NVIDIA_LIBS" ]; then
    export LD_LIBRARY_PATH="$(printf '%s:' $NVIDIA_LIBS)${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH}"
fi

# fail loudly here (with the full error) instead of deep inside uvicorn startup
log "torch sanity check"
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

nohup .venv/bin/python -m uvicorn --app-dir "$REPO_DIR/src" ai_sniper.main:app \
    --host "$HOST" --port "$PORT" \
    > "$DATA_ROOT/ai-sniper-server.log" 2>&1 &

# --- 8. readiness probe --------------------------------------------------------
log "waiting for /layer1/methods (first boot loads ~6GB of weights)"
READY=0
for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$PORT/layer1/methods" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 5
done

if [ "$READY" != "1" ]; then
    log "server did not become ready - last 30 log lines:"
    tail -30 "$DATA_ROOT/ai-sniper-server.log"
    exit 1
fi

log "AI-Sniper is UP on port $PORT"
.venv/bin/python -c "import json, urllib.request; print(json.load(urllib.request.urlopen('http://127.0.0.1:$PORT/layer1/methods')))"
log "scoring endpoint: POST http://127.0.0.1:$PORT/ensemble/inspect"
log "server log: $DATA_ROOT/ai-sniper-server.log"
log "vast.ai: expose port $PORT as a public URL and point the frontend there"
