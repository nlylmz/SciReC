#!/usr/bin/env bash
set -euo pipefail

# Values supplied by the caller as environment variables should beat values
# loaded from .env or script defaults. Capture them before initializing local
# script variables.
CALLER_EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS-}"
CALLER_MODELS="${MODELS-}"
CALLER_RUNNER_JOBS="${RUNNER_JOBS-}"
CALLER_VLLM_HOST="${VLLM_HOST-}"
CALLER_VLLM_PORT="${VLLM_PORT-}"
CALLER_VLLM_WAIT_SECS="${VLLM_WAIT_SECS-}"
CALLER_INTERNVL_EXTRA_VLLM_ARGS="${INTERNVL_EXTRA_VLLM_ARGS-}"
CALLER_INTERNVL_LOCAL_VLM_MAX_TOKENS="${INTERNVL_LOCAL_VLM_MAX_TOKENS-}"
CALLER_VLLM_STOP_AFTER_RUN="${VLLM_STOP_AFTER_RUN-}"

ENV_FILE=".env"

K_PATH=""
V_PATH=""
R_PATH=""
FIGURE_DIR="figures"
OUTDIR="model_answers_rerun"
HOST=""
PORT=""
WAIT_SECS=""
EXTRA_VLLM_ARGS=""
MODEL_FILTER=""
JOBS_ARG=""
DEBUG_FLAG=0
RUN_LEGACY_DEEPSEEK=0
RESUME_FLAG=0
STOP_AFTER_RUN=0
VLLM_PID=""

usage() {
  cat <<'USAGE'
Run all multimodal relational-reasoning evaluations. If the requested model is
already served on the selected host/port, reuse that server. Otherwise start a
vLLM server and leave it running after evaluation unless --stop-after-run is set.

Required:
  --k PATH              Knowledge JSON file or directory
  --v PATH              Visual JSON file or directory
  --r PATH              Relation JSON file or directory

Optional:
  --f PATH              Figure directory (default: figures)
  --outdir PATH         Output directory (default: model_answers)
  --models LIST         Comma-separated aliases to run, e.g. InternVL3,LLaVA
  --host HOST           vLLM host (default: 127.0.0.1)
  --port PORT           vLLM port (default: 8000)
  --wait-secs SECONDS   Max wait for vLLM startup (default: 900)
  --jobs N              Parallel JSON trio workers per model (default: 1)
  --env-file PATH       Env file to source before running (default: .env)
  --no-env-file         Do not source an env file
  --resume              Skip JSON trios that already have complete scores
  --stop-after-run      Stop vLLM started by this script after evaluation
  --debug               Pass --debug to generate_dynamic_dialogue.py
  --include-legacy-deepseek
                        Also run old deepseek-ai/deepseek-vl-7b-chat via the
                        non-vLLM Transformers setup.
  -h, --help            Show this help

Environment overrides:
  VLLM_HOST, VLLM_PORT, VLLM_WAIT_SECS
  EXTRA_VLLM_ARGS       Extra args appended to every vLLM serve command
  MODELS                Same as --models
  RUNNER_JOBS           Same as --jobs
  RUNNER_RESUME         Set to 1/true/yes to enable --resume
  VLLM_STOP_AFTER_RUN   Set to 1/true/yes to enable --stop-after-run

Default vLLM model aliases:
  Qwen3.5-9B
  Qwen2.5-VL-7B
  Qwen2.5-VL-32B            reasoning-strengthened
  InternVL3
  InternVL3.5-14B           reasoning-oriented
  DeepSeek-VL2-Tiny
  DeepSeek-VL2-Small
  Llama 4
  Gemma3-27B
  Gemma4-26B-A4B
  Mistral 3
  LLaVA
  Molmo2-8B
  MiniCPM-V-4.5             reasoning-oriented
  GLM-4.1V-9B-Thinking      reasoning model
  Phi-4-reasoning-vision-15B reasoning model
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --k)
      K_PATH="$2"
      shift 2
      ;;
    --v)
      V_PATH="$2"
      shift 2
      ;;
    --r)
      R_PATH="$2"
      shift 2
      ;;
    --f)
      FIGURE_DIR="$2"
      shift 2
      ;;
    --outdir)
      OUTDIR="$2"
      shift 2
      ;;
    --models)
      MODEL_FILTER="$2"
      shift 2
      ;;
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --wait-secs)
      WAIT_SECS="$2"
      shift 2
      ;;
    --jobs)
      JOBS_ARG="$2"
      shift 2
      ;;
    --env-file)
      ENV_FILE="$2"
      shift 2
      ;;
    --no-env-file)
      ENV_FILE=""
      shift
      ;;
    --debug)
      DEBUG_FLAG=1
      shift
      ;;
    --resume)
      RESUME_FLAG=1
      shift
      ;;
    --stop-after-run)
      STOP_AFTER_RUN=1
      shift
      ;;
    --include-legacy-deepseek)
      RUN_LEGACY_DEEPSEEK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
  echo "Loading environment from $ENV_FILE"
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
elif [[ -n "$ENV_FILE" ]]; then
  echo "Env file $ENV_FILE not found; continuing with shell/default environment."
fi

if [[ -n "$CALLER_EXTRA_VLLM_ARGS" ]]; then
  EXTRA_VLLM_ARGS="$CALLER_EXTRA_VLLM_ARGS"
fi
if [[ -n "$CALLER_MODELS" ]]; then
  MODELS="$CALLER_MODELS"
fi
if [[ -n "$CALLER_RUNNER_JOBS" ]]; then
  RUNNER_JOBS="$CALLER_RUNNER_JOBS"
fi
if [[ -n "$CALLER_VLLM_HOST" ]]; then
  VLLM_HOST="$CALLER_VLLM_HOST"
fi
if [[ -n "$CALLER_VLLM_PORT" ]]; then
  VLLM_PORT="$CALLER_VLLM_PORT"
fi
if [[ -n "$CALLER_VLLM_WAIT_SECS" ]]; then
  VLLM_WAIT_SECS="$CALLER_VLLM_WAIT_SECS"
fi
if [[ -n "$CALLER_INTERNVL_EXTRA_VLLM_ARGS" ]]; then
  INTERNVL_EXTRA_VLLM_ARGS="$CALLER_INTERNVL_EXTRA_VLLM_ARGS"
fi
if [[ -n "$CALLER_INTERNVL_LOCAL_VLM_MAX_TOKENS" ]]; then
  INTERNVL_LOCAL_VLM_MAX_TOKENS="$CALLER_INTERNVL_LOCAL_VLM_MAX_TOKENS"
fi
if [[ -n "$CALLER_VLLM_STOP_AFTER_RUN" ]]; then
  VLLM_STOP_AFTER_RUN="$CALLER_VLLM_STOP_AFTER_RUN"
fi

HOST="${HOST:-${VLLM_HOST:-127.0.0.1}}"
PORT="${PORT:-${VLLM_PORT:-8000}}"
WAIT_SECS="${WAIT_SECS:-${VLLM_WAIT_SECS:-900}}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:---dtype bfloat16 --gpu-memory-utilization 0.9 --enable-prefix-caching}"
MODEL_FILTER="${MODEL_FILTER:-${MODELS:-}}"
RUNNER_JOBS="${JOBS_ARG:-${RUNNER_JOBS:-1}}"
RUNNER_RESUME="${RUNNER_RESUME:-0}"
VLLM_STOP_AFTER_RUN="${VLLM_STOP_AFTER_RUN:-0}"
INTERNVL_EXTRA_VLLM_ARGS="${INTERNVL_EXTRA_VLLM_ARGS:-}"
INTERNVL_LOCAL_VLM_MAX_TOKENS="${INTERNVL_LOCAL_VLM_MAX_TOKENS:-512}"

# if [[ -z "$INTERNVL_EXTRA_VLLM_ARGS" ]]; then
#   INTERNVL_EXTRA_VLLM_ARGS="--max-model-len 8192"
# fi

case "$RUNNER_RESUME" in
  1|true|TRUE|yes|YES|on|ON)
    RESUME_FLAG=1
    ;;
esac

case "$VLLM_STOP_AFTER_RUN" in
  1|true|TRUE|yes|YES|on|ON)
    STOP_AFTER_RUN=1
    ;;
esac

if [[ -z "$K_PATH" || -z "$V_PATH" || -z "$R_PATH" ]]; then
  echo "Missing required --k, --v, or --r argument." >&2
  usage >&2
  exit 2
fi

command -v python3 >/dev/null 2>&1 || {
  echo "python3 is required but was not found." >&2
  exit 127
}

command -v vllm >/dev/null 2>&1 || {
  echo "vllm is required for the default model runs but was not found." >&2
  exit 127
}

mkdir -p "$OUTDIR"

safe_name() {
  python3 - "$1" <<'PY'
import sys
value = sys.argv[1]
print("".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).strip("_"))
PY
}

models_to_run() {
  cat <<'MODELS'
Qwen3.5-9B|Qwen/Qwen3.5-9B|
Qwen2.5-VL-7B|Qwen/Qwen2.5-VL-7B-Instruct|
Qwen2.5-VL-32B|Qwen/Qwen2.5-VL-32B-Instruct|
InternVL3|OpenGVLab/InternVL3-9B|--trust-remote-code
InternVL3.5-14B|OpenGVLab/InternVL3_5-14B-HF|--trust-remote-code
DeepSeek-VL2-Tiny|deepseek-ai/deepseek-vl2-tiny|--trust-remote-code --hf-overrides '{"architectures":["DeepseekVLV2ForCausalLM"]}'
DeepSeek-VL2-Small|deepseek-ai/deepseek-vl2-small|--trust-remote-code --hf-overrides '{"architectures":["DeepseekVLV2ForCausalLM"]}'
Llama 4|meta-llama/Llama-4-Scout-17B-16E-Instruct|--trust-remote-code
Gemma3-27B|google/gemma-3-27b-it|
Gemma4-26B-A4B|google/gemma-4-26B-A4B-it|--trust-remote-code
Mistral 3|mistralai/Mistral-Small-3.1-24B-Instruct-2503|
LLaVA|llava-hf/llava-onevision-qwen2-7b-ov-hf|
Molmo2-8B|allenai/Molmo2-8B|--trust-remote-code
MiniCPM-V-4.5|openbmb/MiniCPM-V-4_5|--trust-remote-code
GLM-4.1V-9B-Thinking|zai-org/GLM-4.1V-9B-Thinking|--trust-remote-code
Phi-4-reasoning-vision-15B|microsoft/Phi-4-reasoning-vision-15B|--trust-remote-code
MODELS
}

should_run_model() {
  local alias="$1"
  local filter="$MODEL_FILTER"

  if [[ -z "$filter" ]]; then
    return 0
  fi

  IFS=',' read -ra requested <<< "$filter"
  for item in "${requested[@]}"; do
    item="${item#"${item%%[![:space:]]*}"}"
    item="${item%"${item##*[![:space:]]}"}"
    if [[ "$item" == "$alias" ]]; then
      return 0
    fi
  done

  return 1
}

is_internvl_model() {
  [[ "$1" == InternVL* ]]
}

is_molmo_transformers_model() {
  [[ "$1" == "Molmo2-8B" ]]
}

server_ready() {
  local expected_model="$1"
  python3 - "$HOST" "$PORT" "$expected_model" <<'PY'
import json
import sys
import urllib.request

host, port, expected_model = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=2) as response:
        payload = json.loads(response.read().decode("utf-8"))
    model_ids = {
        item.get("id")
        for item in payload.get("data", [])
        if isinstance(item, dict)
    }
    sys.exit(0 if expected_model in model_ids else 1)
except Exception:
    sys.exit(1)
PY
}

server_has_any_model() {
  python3 - "$HOST" "$PORT" <<'PY'
import json
import sys
import urllib.request

host, port = sys.argv[1], sys.argv[2]
try:
    with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=2) as response:
        payload = json.loads(response.read().decode("utf-8"))
    data = payload.get("data", [])
    sys.exit(0 if isinstance(data, list) and len(data) > 0 else 1)
except Exception:
    sys.exit(1)
PY
}

stop_vllm() {
  if [[ -n "${VLLM_PID:-}" ]]; then
    if kill -0 "$VLLM_PID" >/dev/null 2>&1; then
      echo "Stopping vLLM server pid=$VLLM_PID"
      kill "$VLLM_PID" >/dev/null 2>&1 || true
      sleep 2
      pkill -P "$VLLM_PID" >/dev/null 2>&1 || true
      wait "$VLLM_PID" >/dev/null 2>&1 || true
    fi
    VLLM_PID=""
  fi
}

stop_vllm_on_signal() {
  if [[ "$STOP_AFTER_RUN" == "1" ]]; then
    stop_vllm
  fi
}

trap stop_vllm_on_signal INT TERM

start_vllm() {
  local alias="$1"
  local model_id="$2"
  local model_args="$3"
  local served_name="$alias"
  local model_outdir="$OUTDIR/$(safe_name "$alias")"
  local log_dir="$model_outdir/vllm_logs"
  local log_file="$log_dir/$(safe_name "$alias").log"

  if server_ready "$served_name"; then
    echo
    echo "Reusing existing vLLM server for $alias at http://${HOST}:${PORT}/v1"
    VLLM_PID=""
    return
  fi

  if server_has_any_model; then
    echo "A vLLM/OpenAI-compatible server is already running at http://${HOST}:${PORT}/v1," >&2
    echo "but it is not serving expected model '$served_name'." >&2
    echo "Use a different --port/VLLM_PORT, or stop that server explicitly before running." >&2
    exit 1
  fi

  mkdir -p "$log_dir"

  echo
  echo "Starting vLLM for $alias"
  echo "Model id: $model_id"
  echo "Log: $log_file"

  local cmd
  cmd="vllm serve $(printf '%q' "$model_id") --served-model-name $(printf '%q' "$served_name") --host $(printf '%q' "$HOST") --port $(printf '%q' "$PORT")"
  if [[ -n "$model_args" ]]; then
    cmd="$cmd $model_args"
  fi
  if [[ -n "$EXTRA_VLLM_ARGS" ]]; then
    cmd="$cmd $EXTRA_VLLM_ARGS"
  fi
  if is_internvl_model "$alias" && [[ -n "$INTERNVL_EXTRA_VLLM_ARGS" ]]; then
    cmd="$cmd $INTERNVL_EXTRA_VLLM_ARGS"
  fi

  echo "Command: $cmd"
  bash -lc "$cmd" >"$log_file" 2>&1 &
  VLLM_PID="$!"

  local elapsed=0
  until server_ready "$served_name"; do
    if ! kill -0 "$VLLM_PID" >/dev/null 2>&1; then
      echo "vLLM server exited before becoming ready. Last log lines:" >&2
      tail -n 80 "$log_file" >&2 || true
      exit 1
    fi

    if (( elapsed >= WAIT_SECS )); then
      echo "Timed out waiting for vLLM after ${WAIT_SECS}s. Last log lines:" >&2
      tail -n 80 "$log_file" >&2 || true
      exit 1
    fi

    sleep 5
    elapsed=$((elapsed + 5))
    echo "Waiting for vLLM... ${elapsed}s"
  done

  echo "vLLM is ready for $alias"
  if [[ "$STOP_AFTER_RUN" != "1" ]]; then
    disown "$VLLM_PID" >/dev/null 2>&1 || true
  fi
}

run_eval() {
  local alias="$1"
  local -a cmd
  local -a eval_env

  if (( RUNNER_JOBS > 1 )) && ! is_molmo_transformers_model "$alias"; then
    cmd=(
      python3 run_parallel_dynamic_dialogue.py
      --k "$K_PATH"
      --v "$V_PATH"
      --r "$R_PATH"
      --f "$FIGURE_DIR"
      --model "$alias"
      --outdir "$OUTDIR"
      --jobs "$RUNNER_JOBS"
      --no-env-file
    )
  else
    cmd=(
      python3 generate_dynamic_dialogue.py
      --k "$K_PATH"
      --v "$V_PATH"
      --r "$R_PATH"
      --f "$FIGURE_DIR"
      --model "$alias"
      --outdir "$OUTDIR"
    )
  fi

  if [[ "$DEBUG_FLAG" == "1" ]]; then
    cmd+=(--debug)
  fi
  if [[ "$RESUME_FLAG" == "1" ]]; then
    cmd+=(--resume)
  fi

  echo
  echo "Running evaluation for $alias"
  eval_env=()
  if ! is_molmo_transformers_model "$alias"; then
    eval_env+=("LOCAL_VLM_BASE_URL=http://${HOST}:${PORT}/v1" "LOCAL_VLM_MODEL_ID=$alias")
  fi
  if is_internvl_model "$alias" && [[ -n "$INTERNVL_LOCAL_VLM_MAX_TOKENS" ]]; then
    eval_env+=("LOCAL_VLM_MAX_TOKENS=$INTERNVL_LOCAL_VLM_MAX_TOKENS")
  fi
  env "${eval_env[@]}" "${cmd[@]}"
}

while IFS='|' read -r alias model_id model_args; do
  [[ -z "$alias" ]] && continue
  if should_run_model "$alias"; then
    if is_molmo_transformers_model "$alias"; then
      echo
      echo "Running $alias through Transformers directly; skipping vLLM startup."
    else
      start_vllm "$alias" "$model_id" "$model_args"
    fi
    run_eval "$alias"
    if is_molmo_transformers_model "$alias"; then
      :
    elif [[ "$STOP_AFTER_RUN" == "1" ]]; then
      stop_vllm
    elif [[ -n "${VLLM_PID:-}" ]]; then
      echo "Leaving vLLM server running for $alias at http://${HOST}:${PORT}/v1 (pid=$VLLM_PID)"
      VLLM_PID=""
    fi
  else
    echo "Skipping $alias because it is not in --models"
  fi
done < <(models_to_run)

if [[ "$RUN_LEGACY_DEEPSEEK" == "1" ]]; then
  echo
  echo "Running legacy DeepSeek-VL-7B path without vLLM"
  legacy_cmd=(
    python3 generate_dynamic_dialogue.py
    --k "$K_PATH"
    --v "$V_PATH"
    --r "$R_PATH"
    --f "$FIGURE_DIR"
    --model "DeepSeek-VL-7B-Legacy"
    --outdir "$OUTDIR"
  )
  if [[ "$DEBUG_FLAG" == "1" ]]; then
    legacy_cmd+=(--debug)
  fi
  if [[ "$RESUME_FLAG" == "1" ]]; then
    legacy_cmd+=(--resume)
  fi
  "${legacy_cmd[@]}"
fi

echo
echo "All requested runs completed. Outputs are in: $OUTDIR"
