#!/usr/bin/env bash
# Select the scoring C++ runtime before Python or PyTorch can load the host copy.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="${ROOT}/.envs/vbench"
CPP_ROOT="${ROOT}/.envs/vbench-cxx"
CPP_RUNTIME="${CPP_ROOT}/lib/libstdc++.so.6"
if [[ ! -x "${ENV_ROOT}/bin/python" || ! -f "${CPP_RUNTIME}" ]]; then
    echo "VBench Python/C++ runtime missing; run bash scripts/setup.sh vbench first." >&2
    exit 1
fi
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="${CPP_ROOT}/lib:${ENV_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
INHERITED_PRELOAD="${LD_PRELOAD:-}"
read -r -a PRELOADS <<< "${INHERITED_PRELOAD//:/ }"
export LD_PRELOAD="${CPP_RUNTIME}"
for library in "${PRELOADS[@]}"; do
    case "${library##*/}" in
        libstdc++.so*) ;; # Do not preload a second, incompatible C++ runtime.
        *) export LD_PRELOAD="${LD_PRELOAD}:${library}" ;;
    esac
done
exec "${ENV_ROOT}/bin/python" "$@"
