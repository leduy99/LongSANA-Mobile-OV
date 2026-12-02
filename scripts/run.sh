#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${ROOT}/.cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT}/.cache}"
export VBENCH_CACHE_DIR="${VBENCH_CACHE_DIR:-${ROOT}/.cache/vbench}"
export TMPDIR="${TMPDIR:-${ROOT}/.cache/tmp}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs "${TMPDIR}" "${VBENCH_CACHE_DIR}"
WORKERS="${WORKERS:-8}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-5}"
FRAMES="${FRAMES:-81}"
read -r -a RESOLUTION_LIST <<< "${RESOLUTIONS:-832x480 512x288}"
RUN_ROOT="${RUN_ROOT:-output/vbench_longsana_native_5x}"
if [[ "${MAX_PROMPTS}" != 0 && "${RUN_ROOT}" == output/vbench_longsana_native_5x ]]; then
    echo "Use a separate RUN_ROOT for smoke/long-video diagnostics." >&2; exit 1
fi
if [[ "${MAX_PROMPTS}" == 0 ]]; then
    bash scripts/setup.sh all
else
    bash scripts/setup.sh inference
fi
"${ROOT}/.envs/inference/bin/python" -u -m longsana_bench.benchmark \
    --source-repo "${ROOT}/third_party/Sana" --vbench-repo "${ROOT}/third_party/VBench" \
    --vbench-python "${ROOT}/scripts/vbench_python.sh" --output-dir "${RUN_ROOT}" --workers "${WORKERS}" \
    --resolutions "${RESOLUTION_LIST[@]}" --frames "${FRAMES}" --samples-per-prompt "${SAMPLES_PER_PROMPT}" \
    --max-prompts "${MAX_PROMPTS}" --seed "${SEED:-2026}"
if [[ "${MAX_PROMPTS}" == 0 ]]; then cat "${RUN_ROOT}/result.md"; fi
