#!/usr/bin/env bash
# Create two fresh Python installations. No legacy environment is activated or cloned.
set -Eeuo pipefail
trap 'rc=$?; echo "Setup failed: line=${LINENO} command=${BASH_COMMAND} exit=${rc}" >&2; exit "$rc"' ERR
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
ONLY="${1:-all}"
case "${ONLY}" in all|inference|vbench) ;; *) echo "Usage: bash scripts/setup.sh [all|inference|vbench]" >&2; exit 1 ;; esac
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH PYTHONHOME
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${ROOT}/.cache/pip}"
export TMPDIR="${TMPDIR:-${ROOT}/.cache/tmp}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${ROOT}/.cache/conda_pkgs}"
mkdir -p "${ROOT}/.envs" "${TMPDIR}" "${ROOT}/output/setup" "${ROOT}/third_party"
exec 8>"${ROOT}/.envs/setup.lock"
flock 8

checkout() {
    local url="$1" path="$2" commit="$3"
    if [[ ! -e "${path}" ]]; then
        git init "${path}"
        git -C "${path}" remote add origin "${url}"
        git -C "${path}" fetch --depth=1 origin "${commit}"
        git -C "${path}" checkout --detach "${commit}"
    fi
    test "$(git -C "${path}" rev-parse HEAD)" = "${commit}"
    test -z "$(git -C "${path}" status --porcelain)" || { echo "Not a clean pinned checkout: ${path}" >&2; exit 1; }
}

create_env() {
    local target="$1"
    if [[ ! -x "${target}/bin/python" ]]; then
        "${CONDA_EXE:-conda}" create --quiet --yes --prefix "${target}" \
            --override-channels --channel conda-forge python=3.10 pip
    fi
    "${CONDA_EXE:-conda}" env config vars set --prefix "${target}" \
        PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
}

# The small metadata checkout is also needed by generation-only smoke runs.
checkout https://github.com/Vchitect/VBench.git "${ROOT}/third_party/VBench" 40e965bb183d44db976cba7d39eeb0eff85fb349
if [[ "${ONLY}" == all || "${ONLY}" == inference ]]; then
    checkout https://github.com/NVlabs/Sana.git "${ROOT}/third_party/Sana" 95c9e7c4a9f4645646b48fb81273af6b30a14246
    create_env "${ROOT}/.envs/inference"
    PY="${ROOT}/.envs/inference/bin/python"
    READY="${ROOT}/.envs/inference/.ready_$(sha256sum requirements/inference.txt requirements/inference.constraints.txt | sha256sum | cut -d' ' -f1)"
    if [[ ! -f "${READY}" ]]; then
        "${PY}" -m pip install pip==25.2 setuptools==75.9.1 wheel==0.45.1
        "${PY}" -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
            --index-url https://download.pytorch.org/whl/cu128
        "${PY}" -m pip install --no-build-isolation -r requirements/inference.txt -c requirements/inference.constraints.txt
    fi
    "${PY}" -m pip install --no-build-isolation --no-deps -e "${ROOT}"
    "${PY}" -m pip check
    "${PY}" -m longsana_bench.check_environment inference --output output/setup/inference_environment.json
    "${PY}" -m pip freeze > output/setup/inference_requirements.lock.txt
    touch "${READY}"
fi

if [[ "${ONLY}" == all || "${ONLY}" == vbench ]]; then
    checkout https://github.com/Vchitect/VBench.git "${ROOT}/third_party/VBench" 40e965bb183d44db976cba7d39eeb0eff85fb349
    checkout https://github.com/facebookresearch/detectron2.git "${ROOT}/third_party/detectron2" e0ec4e189d438848521aee7926f9900e114229f5
    create_env "${ROOT}/.envs/vbench"
    CPP_ROOT="${ROOT}/.envs/vbench-cxx"
    CPP_READY="${CPP_ROOT}/.ready_$(sha256sum requirements/vbench.conda.txt | cut -d' ' -f1)"
    if [[ ! -f "${CPP_READY}" || ! -f "${CPP_ROOT}/lib/libstdc++.so.6" ]]; then
        if [[ -d "${CPP_ROOT}/conda-meta" ]]; then
            "${CONDA_EXE:-conda}" install --quiet --yes --prefix "${CPP_ROOT}" \
                --override-channels --channel conda-forge --file requirements/vbench.conda.txt
        else
            "${CONDA_EXE:-conda}" create --quiet --yes --no-default-packages --prefix "${CPP_ROOT}" \
                --override-channels --channel conda-forge --file requirements/vbench.conda.txt
        fi
        test -f "${CPP_ROOT}/lib/libstdc++.so.6"
        touch "${CPP_READY}"
    fi
    PY="${ROOT}/scripts/vbench_python.sh"
    READY="${ROOT}/.envs/vbench/.ready_$(sha256sum requirements/vbench.txt requirements/vbench.constraints.txt | sha256sum | cut -d' ' -f1)"
    if [[ ! -f "${READY}" ]]; then
        "${PY}" -m pip install pip==24.0 setuptools==75.9.1 wheel==0.45.1 ninja
        "${PY}" -m pip install torch==2.5.1 torchvision==0.20.1 \
            --index-url https://download.pytorch.org/whl/cu121
        "${PY}" -m pip install --no-build-isolation -r requirements/vbench.txt -c requirements/vbench.constraints.txt
        FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;9.0}" MAX_JOBS="${MAX_JOBS:-4}" \
            "${PY}" -m pip install --no-build-isolation --no-deps -e "${ROOT}/third_party/detectron2"
    fi
    "${PY}" -m pip install --no-build-isolation --no-deps -e "${ROOT}"
    "${PY}" -m pip check
    "${PY}" -m longsana_bench.check_environment vbench --output output/setup/vbench_environment.json
    "${PY}" -m pip freeze > output/setup/vbench_requirements.lock.txt
    "${CONDA_EXE:-conda}" list --prefix "${ROOT}/.envs/vbench" --explicit > output/setup/vbench_conda.lock.txt
    "${CONDA_EXE:-conda}" list --prefix "${CPP_ROOT}" --explicit > output/setup/vbench_cpp_runtime.lock.txt
    touch "${READY}"
fi
echo "Fresh ${ONLY} environment(s) ready under ${ROOT}/.envs"
