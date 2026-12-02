# LongSANA Mobile OV

A clean, independent starting point for evaluating LongSANA before compression or
unification. This repository currently benchmarks the **released native generator**;
it does not train a bridge or load any earlier Mobile-OV checkpoint.

## Native Baseline

| Item | Setting |
| --- | --- |
| Model | Final LongSANA 2B LongLive release |
| Source | NVlabs/Sana, `95c9e7c4a9f4645646b48fb81273af6b30a14246` |
| Text encoder / decoder | Native Gemma-2-2B-IT / WanVAE |
| Sampler | Native 4-step LongLive, CFG 1, flow shift 7 |
| Video | 81 frames, 16 FPS, approximately 5 seconds |
| Resolutions | 832x480 and 512x288, independently generated |
| Evaluation | 944 VBench prompts x 5 samples, all 16 dimensions |
| GPU job | One Berzelius node, 8 independent GPU workers |
| Extra models | No SmolVLM2, SSD1B, image bridge or QuickSR |

This establishes a native-resolution baseline and a low-resolution stress test,
not an exact reproduction of a published VBench score. Prompt encoding follows the
native CHI template and `motion score: 10.` suffix, without generating rewritten text.
Each chunk has four denoise calls and a separate cache-update forward. Native BF16
represents the requested timesteps `[1000, 960, 889, 727]` as `[1000, 960, 888, 728]`.

## Fresh Environments

Install from this repository, without activating an older project environment:

```bash
bash scripts/setup.sh all
```

The script creates **two new Conda environments**, using fresh Python 3.10 installs:

- `.envs/inference`: PyTorch 2.8 / CUDA 12.8 and the released LongSANA inference dependencies.
- `.envs/vbench`: PyTorch 2.5.1 / CUDA 12.1, VBench scoring dependencies and compiled Detectron2.

It never clones an older Python environment or adds its site-packages to the path.
Clean, commit-pinned upstream checkouts live in `third_party/`. VBench is imported
directly from its pinned checkout, avoiding its GPU-dependent packaging hook.
`output/setup/` records environment checks and installed package versions.
The checked-in `requirements/*.constraints.txt` files pin transitive dependencies
from the freshly installed environments. Update them intentionally when changing
the dependency set. The scoring environment pins Pip 24.0 for Decord's legacy wheel
metadata; Decord is also tested by actually decoding a video on this Python version.
Setup needs Conda, Git, a C++ compiler and CUDA toolkit/NVCC for Detectron2.
It builds for A100 and H200 by default; set `TORCH_CUDA_ARCH_LIST` if needed.
The scoring env also has a library-only `.envs/vbench-cxx/` prefix, pinned in
`requirements/vbench.conda.txt`, so installing it cannot change Python or PyTorch.
`scripts/vbench_python.sh` preloads its `libstdc++` for scoring and its children,
avoiding old system-library `GLIBCXX` errors on HPC nodes. Setup checks the actual
loaded library and records its hash; it does not change the inference env or system libraries.
For manual scoring commands, use this launcher instead of `.envs/vbench/bin/python`.

To use the inference environment interactively:

```bash
conda activate "$PWD/.envs/inference"
```

Model weights and scoring caches default to `.cache/` inside this project.
`HF_HOME` may point to an existing official-model cache to avoid downloading the same
native weights twice. That does not reuse a Python environment, trained adapter or
old experiment output. Allow roughly 50 GB for environments, packages and model
assets, plus storage for generated videos. The inference CUDA stack also requires a
compatible NVIDIA driver.

## Run on Berzelius

Copy or clone this **new repository** to its own project directory first. From its root:

```bash
SMOKE_ID=$(sbatch --parsable scripts/smoke_longsana_native_1node1gpu.sbatch)
echo "$SMOKE_ID"
tail -F "logs/longsana-smoke-${SMOKE_ID}.out"
```

Smoke generates two prompts at both resolutions and checks every decoded frame.
Once it passes, submit the full benchmark:

```bash
sbatch scripts/vbench_longsana_native_1node8gpu.sbatch
```

The launchers run setup automatically if necessary. Outputs are new files under
`output/vbench_longsana_native_5x/`; nothing is read from previous experiment folders.

```bash
cat output/vbench_longsana_native_5x/result.md
cat output/vbench_longsana_native_5x/performance.json
```

`result.md` contains quality, semantic, total and all dimension scores. Performance
records text encoding, denoising, full VAE decode and GPU memory. These are instrumented
GPU timings, not phone throughput or streaming first-frame latency. Cold first samples
are excluded from steady-state medians when warm samples exist.

Resubmit the same job/output folder to resume. Contracts bind model/source versions,
settings, seeds and video hashes. Changed settings require a new `RUN_ROOT`; stale
videos or scores are rejected rather than silently mixed.

## Local Checks

```bash
.envs/inference/bin/python -s -m pytest -q
sbatch scripts/smoke_longsana_native_local.sbatch
```

The local smoke uses the new inference environment. For a generation-only 30-second
diagnostic on Berzelius, use:

```bash
sbatch --export=ALL,FRAMES=481,RUN_ROOT=output/smoke/30s \
  scripts/smoke_longsana_native_1node1gpu.sbatch
```

Use `FRAMES=961` for 60 seconds. This is not a long-video VBench evaluation or a proof
of constant end-to-end memory.

## Layout

`longsana_bench/` contains the native adapter, benchmark coordinator, protocol checks
and VBench wrapper. `requirements/` defines the two independent environments.
`scripts/` contains setup and Slurm launchers; `tests/` verifies the protocol.
Environments, third-party source checkouts, weights and outputs are excluded from Git.

[Official LongSANA release instructions](https://github.com/NVlabs/Sana/blob/95c9e7c4a9f4645646b48fb81273af6b30a14246/asset/docs/longsana.md)
define the native model and sampler used here.
