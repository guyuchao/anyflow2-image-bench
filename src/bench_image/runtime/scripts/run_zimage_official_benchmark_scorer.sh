#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 smoke|full BENCHMARK RUN_ROOT SOURCE_ROOT" >&2
  exit 2
fi

MODE=$1
BENCHMARK=$2
RUN_ROOT=$(realpath "$3")
SOURCE_ROOT=$(realpath "$4")
REPO_ROOT=${BENCH_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORKER_ROOT=${BENCH_WORKER_ROOT:?set BENCH_WORKER_ROOT}
INPUT="$RUN_ROOT/scoring_inputs/$BENCHMARK.jsonl"
OUTPUT="$RUN_ROOT/scoring/$BENCHMARK"
LAYOUT="$RUN_ROOT/scorer_layouts/$BENCHMARK"
WORLD_SIZE=${BENCH_SCORER_WORLD_SIZE:-8}
IFS=',' read -r -a BENCH_ALLOCATED_DEVICES <<<"${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
gpu_for_rank() { printf '%s' "${BENCH_ALLOCATED_DEVICES[$1]}"; }
MODEL_NAME=${BENCH_EVAL_MODEL_NAME:-Z-Image-Base-cfg4-nfe50}
SETUP_PYTHON=${BENCH_SETUP_PYTHON:-python}

# Keep compiler and temporary caches local to the scoring node.
SCORER_CACHE_ROOT=${BENCH_SCORER_LOCAL_CACHE_ROOT:-/tmp/zimage-benchmark-${SLURM_JOB_ID:-manual}-$(hostname)}
mkdir -p "$SCORER_CACHE_ROOT"/{tmp,xdg,torchinductor,triton,pycache}
mkdir -p "$SCORER_CACHE_ROOT/xdg/torch/kernels"
export TMPDIR="$SCORER_CACHE_ROOT/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$SCORER_CACHE_ROOT/xdg"
export TORCHINDUCTOR_CACHE_DIR="$SCORER_CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$SCORER_CACHE_ROOT/triton"
export PYTHONPYCACHEPREFIX="$SCORER_CACHE_ROOT/pycache"

[[ "$MODE" == smoke || "$MODE" == full ]] || { echo "mode must be smoke or full" >&2; exit 2; }
((WORLD_SIZE == 1 || WORLD_SIZE == 4 || WORLD_SIZE == 8)) || {
  echo "BENCH_SCORER_WORLD_SIZE must be 1, 4 or 8" >&2
  exit 2
}
mkdir -p "$OUTPUT/logs"
PYTHONPATH="$REPO_ROOT/third_party/benchmark_image:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$SETUP_PYTHON" "$REPO_ROOT/scripts/materialize_zimage_official_scorer.py" \
  --records "$RUN_ROOT/records.jsonl" \
  --generation-manifest "$RUN_ROOT/generation_manifest.jsonl" \
  --image-root "$RUN_ROOT" --benchmark "$BENCHMARK" --input "$INPUT" \
  --layout-root "$LAYOUT" --model-name "$MODEL_NAME" \
  --layout-workers "${BENCH_LAYOUT_WORKERS:-8}" \
  >"$OUTPUT/logs/input_setup.log" 2>&1
[[ -s "$INPUT" ]] || { echo "missing scorer input: $INPUT" >&2; exit 1; }
EXPECTED_COUNT=$(grep -cve '^$' "$INPUT")
PARTIAL_ARGS=()
if [[ "$MODE" == smoke ]]; then
  PARTIAL_ARGS=(--allow-partial)
fi

run_shards() {
  local python=$1
  local worker=$2
  shift 2
  local pids=()
  for ((rank=0; rank<WORLD_SIZE; rank++)); do
    (
      export CUDA_VISIBLE_DEVICES=$(gpu_for_rank "$rank")
      "$python" "$worker" "$@" --rank "$rank" --world-size "$WORLD_SIZE"
    ) >"$OUTPUT/logs/rank_${rank}.log" 2>&1 &
    pids+=("$!")
  done
  local failed=0
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  [[ "$failed" == 0 ]]
}

case "$BENCHMARK" in
  geneval)
    PYTHON=${GENEVAL_PYTHON:?set GENEVAL_PYTHON}
    run_shards "$PYTHON" "$WORKER_ROOT/score_geneval.py" \
      --image-root "$LAYOUT/geneval" --output-dir "$OUTPUT" \
      --geneval-root "$SOURCE_ROOT/geneval" \
      --model-config "${GENEVAL_MODEL_CONFIG:?set GENEVAL_MODEL_CONFIG}" \
      --model-path "${GENEVAL_MODEL_PATH:?set GENEVAL_MODEL_PATH}"
    "$PYTHON" "$WORKER_ROOT/score_geneval.py" --merge \
      --output-dir "$OUTPUT" --world-size "$WORLD_SIZE" "${PARTIAL_ARGS[@]}"
    ;;
  dpgbench)
    PYTHON=${DPGBENCH_PYTHON:?set DPGBENCH_PYTHON}
    DPG_RESOLUTION=$("$SETUP_PYTHON" - "$INPUT" <<'PY'
import json
import sys

sizes = {
    (int(row["height"]), int(row["width"]))
    for line in open(sys.argv[1], encoding="utf-8")
    if line.strip()
    for row in [json.loads(line)]
}
if len(sizes) != 1:
    raise RuntimeError(f"DPG requires one raw image size, got {sorted(sizes)}")
height, width = sizes.pop()
if height != width:
    raise RuntimeError(f"DPG raw images must be square, got {height}x{width}")
print(width)
PY
)
    ACCELERATE_ARGS=(--num_processes "$WORLD_SIZE" --num_machines 1 --mixed_precision no --dynamo_backend no)
    if (( WORLD_SIZE > 1 )); then
      ACCELERATE_ARGS+=(--multi_gpu --main_process_port "${DPGBENCH_PORT:-29500}")
    fi
    # Avoid NVLS initialization hangs on Hopper nodes with an outer NCCL job.
    NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}" "$PYTHON" -m accelerate.commands.launch "${ACCELERATE_ARGS[@]}" \
      "$SOURCE_ROOT/dpgbench/src/eval/dpgbench/step2_compute_dpg_bench.py" \
      --image_root_path "$LAYOUT/dpgbench" --resolution "$DPG_RESOLUTION" \
      --csv "$SOURCE_ROOT/dpgbench_questions/dpgbench.csv" \
      --res_path "$OUTPUT/results.txt" --pic_num 4 --vqa_model mplug \
      --mplug_local_path "${DPGBENCH_MPLUG_MODEL:?set DPGBENCH_MPLUG_MODEL}" \
      >"$OUTPUT/logs/scorer.log" 2>&1
    ;;
  *)
    echo "Unsupported benchmark: $BENCHMARK" >&2
    exit 2
    ;;
esac

echo "official scorer completed: $BENCHMARK ($MODE)"
