"""CPU-only contracts for the unmodified, released LongSANA baseline."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess

from .common import (
    DIMENSIONS, SCORE_COSTS, atomic_json, fingerprint, read_json, sample_items, sha256,
)

SOURCE_COMMIT = "95c9e7c4a9f4645646b48fb81273af6b30a14246"
VBENCH_COMMIT = "40e965bb183d44db976cba7d39eeb0eff85fb349"
CONFIG = "configs/sana_video_config/Sana_2000M_480px_adamW_fsdp_longsana.yaml"
MODEL = ("Efficient-Large-Model/SANA-Video_2B_480p_LongLive",
         "3ae329e6195c5184114e4dd18cb9a3f391197500",
         "checkpoints/SANA_Video_2B_480p_LongLive.pth")
VAE = ("Efficient-Large-Model/SANA-Video_2B_480p",
       "7dd4f2fcddc7db57597238d728e1f430129827ff", "vae/Wan2.1_VAE.pth")
GEMMA = ("Efficient-Large-Model/gemma-2-2b-it", "569d9809d0c8b6722d4d31b5a77a2ec7a400650a")
GEMMA_FILES = (
    "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
    "model.safetensors.index.json", "special_tokens_map.json", "tokenizer.json",
    "tokenizer.model", "tokenizer_config.json",
)
RESOLUTIONS = {"832x480": (832, 480), "512x288": (512, 288)}
TIMESTEPS = [1000, 960, 889, 727]
BF16_TIMESTEPS = [1000, 960, 888, 728]


def validate_settings(frames, resolutions, samples, max_prompts):
    if frames < 41 or (frames - 1) % 40:
        raise ValueError("Native full chunks require frames=40*N+1 (81, 481, 961, ...)")
    if not resolutions or len(set(resolutions)) != len(resolutions):
        raise ValueError("Select each resolution once")
    if any(value not in RESOLUTIONS for value in resolutions):
        raise ValueError("Unsupported resolution")
    if not 1 <= samples <= 5 or max_prompts < 0:
        raise ValueError("Invalid sample count or prompt limit")
    if not max_prompts and (samples != 5 or frames != 81):
        raise ValueError("Full short-video benchmark requires 81 frames and 5 samples; use --max-prompts for diagnostics")


def git_pin(repo, expected):
    repo = Path(repo).resolve()
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    if actual != expected or dirty:
        raise ValueError(f"Need clean pinned source {expected}: {repo}; got {actual}, dirty={bool(dirty)}")
    return actual


def file_record(path):
    path = Path(path).absolute()
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def assets(cache_dir=None, offline=False):
    from huggingface_hub import hf_hub_download

    def download(repo, revision, filename):
        return Path(hf_hub_download(repo, filename, revision=revision,
                                   cache_dir=cache_dir, local_files_only=offline)).absolute()

    model = download(*MODEL)
    vae = download(*VAE)
    gemma_files = [download(*GEMMA, name) for name in GEMMA_FILES]
    return {"model": file_record(model), "vae": file_record(vae),
            "gemma_dir": str(gemma_files[0].parent),
            "gemma_files": [file_record(path) for path in gemma_files],
            "hub_revisions": {"model": list(MODEL[:2]), "vae": list(VAE[:2]), "gemma": list(GEMMA)}}


def plan(prompts, samples, seed):
    return list(sample_items(prompts, samples, seed))


def jobs(resolutions, workers):
    groups, costs = [[] for _ in range(workers)], [0.] * workers
    tasks = [(resolution, index) for resolution in resolutions for index in range(len(DIMENSIONS))]
    for task in sorted(tasks, key=lambda task: -SCORE_COSTS[task[1]]):
        rank = min(range(workers), key=lambda candidate: (costs[candidate], candidate))
        groups[rank].append(task)
        costs[rank] += SCORE_COSTS[task[1]]
    return groups


def validate_trace(trace, frames):
    expected = []
    start = 0
    for chunk in range((frames - 1) // 40):
        end = start + (11 if chunk == 0 else 10)
        expected.extend({"start": start, "end": end, "timestep": timestep, "cache": False}
                        for timestep in BF16_TIMESTEPS)
        expected.append({"start": start, "end": end, "timestep": 0, "cache": True})
        start = end
    if trace != expected:
        mismatch = next((index for index, (actual, wanted) in enumerate(zip(trace, expected))
                         if actual != wanted), min(len(trace), len(expected)))
        actual = trace[mismatch] if mismatch < len(trace) else None
        wanted = expected[mismatch] if mismatch < len(expected) else None
        raise ValueError(f"Native sampler trace differs at call {mismatch}: got {actual}, expected {wanted}; "
                         f"{len(trace)} calls recorded, {len(expected)} expected "
                         "(four denoise calls + one cache update per chunk)")


def receipt_matches(receipt, item, contract_sha, video):
    try:
        value = read_json(receipt)
        return (value["contract_sha256"] == contract_sha and value["sample"] == item
                and value["video_sha256"] == sha256(video))
    except (OSError, KeyError, ValueError):
        return False


def check_video(path, width, height, frames, fps=16):
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        actual_fps = reader.get(cv2.CAP_PROP_FPS)
        count = 0
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if frame.shape != (height, width, 3):
                raise ValueError(f"Wrong video shape: {path}: {frame.shape}")
            count += 1
        if count != frames or not math.isclose(actual_fps, fps, abs_tol=.05):
            raise ValueError(f"Incomplete/wrong-FPS video: {path}: {count} frames, {actual_fps} FPS")
    finally:
        reader.release()


def verify_generation(output, contract):
    output = Path(output)
    digest = fingerprint(contract)
    items = read_json(output / "sample_plan.json")
    if items != plan(contract["prompts"], contract["samples_per_prompt"], contract["seed"]):
        raise ValueError("Sample plan differs from run contract")
    for resolution in contract["resolutions"]:
        folder = output / resolution
        actual = {path.name for path in (folder / "videos").glob("*.mp4") if not path.name.startswith(".")}
        if actual != {item["filename"] for item in items}:
            raise ValueError(f"Incomplete or extra video coverage: {resolution}")
        hashes = []
        for item in items:
            video = folder / "videos" / item["filename"]
            receipt = folder / "receipts" / f"{item['key']}.json"
            if not receipt_matches(receipt, item, digest, video):
                raise ValueError(f"Missing/stale receipt: {receipt}")
            value = read_json(receipt)
            validate_trace(value["forward_trace"], contract["frames"])
            hashes.append({"sample": item["key"], "sha256": value["video_sha256"]})
        generation = {"contract_sha256": digest, "videos": hashes}
        target = folder / "verified_generation.json"
        if target.exists() and read_json(target) != generation:
            raise ValueError("Video bytes changed after verification; use a new output folder, not old scores")
        atomic_json(target, generation)
    return items
