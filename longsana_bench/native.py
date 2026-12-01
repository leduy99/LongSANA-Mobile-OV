#!/usr/bin/env python
"""Generate using the pinned NVlabs model and sampler, without a bridge or anchor."""
from __future__ import annotations

import argparse
from dataclasses import make_dataclass
import gc
from importlib.metadata import version
import os
from pathlib import Path
import random
import sys
import time

from .protocol import (
    CONFIG, RESOLUTIONS, SOURCE_COMMIT, TIMESTEPS, atomic_json, check_video, fingerprint,
    git_pin, read_json, receipt_matches, sha256, validate_trace,
)


def imports(repo):
    git_pin(repo, SOURCE_COMMIT)
    # Native tools.download must resolve inside the clean upstream checkout.
    sys.path.insert(0, str(repo))
    import torch
    import diffusion.model.nets  # noqa: F401; registers the released models
    from diffusion.model.builder import build_model, get_vae, vae_decode
    from diffusion.scheduler.longlive_flow_euler_sampler import LongLiveFlowEuler
    from diffusion.utils.config import SanaVideoConfig, model_video_init_config
    import pyrallis
    import imageio.v2 as imageio
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return locals()


def versions():
    return {name: version(name) for name in
            ("torch", "torchvision", "transformers", "diffusers", "xformers", "pyrallis", "mmcv", "timm",
             "numpy", "opencv-python", "imageio", "imageio-ffmpeg", "sentencepiece", "tokenizers")}


def normalize_state(payload):
    if "generator" in payload:
        payload = payload["generator"]
    if "state_dict" in payload:
        payload = payload["state_dict"]
    return {name.removeprefix("model."): value for name, value in payload.items()
            if name.removeprefix("model.") != "pos_embed"}


def load_native_config(native, repo):
    # These two inference-only fields also extend SanaVideoConfig in the upstream CLI.
    cls = make_dataclass("LongSanaInferenceConfig", [("sampling_algo", str, "longlive_flow_euler"),
                                                  ("cfg_scale", float, 1.)], bases=(native["SanaVideoConfig"],))
    with (repo / CONFIG).open() as stream:
        config = native["pyrallis"].load(cls, stream)
    if config.sampling_algo != "longlive_flow_euler" or config.cfg_scale != 1.:
        raise ValueError("Native release config no longer selects LongLive CFG1")
    return config


def load_dit(native, config, checkpoint):
    model = native["build_model"](
        config.model.model, use_fp32_attention=config.model.fp32_attention,
        **native["model_video_init_config"](config, latent_size=config.model.image_size // 8))
    payload = native["torch"].load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    missing, unexpected = model.load_state_dict(normalize_state(payload), strict=False)
    # Upstream removes this fixed sin/cos buffer; causal Wan RoPE does not use it.
    allowed_missing = {"pos_embed"} if config.model.pos_embed_type == "casual_wan_rope" else set()
    if set(missing) - allowed_missing or unexpected:
        raise ValueError(f"Checkpoint/model mismatch: missing={missing}, unexpected={unexpected}")
    return model.eval().requires_grad_(False)


def register_sampler_trace(solver, trace):
    # SanaMSVideo.__call__ bypasses DiT hooks; its native wrapper calls the DiT once.
    def observe(_module, _inputs, kwargs, _result):
        trace.append({"start": kwargs["start_f"], "end": kwargs["end_f"],
                      "timestep": kwargs["timestep"].flatten()[0].detach().clone(),
                      "cache": kwargs["save_kv_cache"]})

    return solver.generator.register_forward_hook(observe, with_kwargs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", required=True, type=Path)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--check-weights", type=Path, help="Check the released DiT on CPU without generating")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resolution", choices=RESOLUTIONS)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    native = imports(args.source_repo.resolve())
    config = load_native_config(native, args.source_repo.resolve())
    if args.check_imports:
        print(versions(), flush=True)
        return
    if args.check_weights:
        model = load_dit(native, config, args.check_weights)
        print(f"DiT load passed: {sum(p.numel() for p in model.parameters()):,} parameters; "
              "only the upstream-discarded pos_embed buffer is allowed missing", flush=True)
        return
    if args.output_dir is None or args.resolution is None or not 0 <= args.rank < args.workers:
        parser.error("Generation requires output, resolution and a valid worker rank")
    output = args.output_dir.resolve()
    contract = read_json(output / "run_contract.json")
    if contract["runtime"] != versions():
        raise ValueError("Generation environment changed since preflight")
    digest = fingerprint(contract)
    folder = output / args.resolution
    items = read_json(output / "sample_plan.json")[args.rank::args.workers]
    pending = [item for item in items if not receipt_matches(
        folder / "receipts" / f"{item['key']}.json", item, digest, folder / "videos" / item["filename"])]
    if not pending:
        print(f"{args.resolution} rank {args.rank}: all {len(items)} videos already verified", flush=True)
        return
    if (folder / "verified_generation.json").exists():
        raise ValueError("Previously verified videos changed; do not overwrite while retaining scores")
    torch, imageio = native["torch"], native["imageio"]
    import numpy as np

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; launch inside a GPU allocation")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    started = time.perf_counter()
    model = load_dit(native, config, contract["assets"]["model"]["path"])
    model = model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    gemma_dir = contract["assets"]["gemma_dir"]
    tokenizer = native["AutoTokenizer"].from_pretrained(gemma_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    text_encoder = native["AutoModelForCausalLM"].from_pretrained(
        gemma_dir, local_files_only=True, torch_dtype=torch.bfloat16).get_decoder()
    text_encoder = text_encoder.eval().requires_grad_(False).to(device)
    config.vae.vae_pretrained = contract["assets"]["vae"]["path"]
    vae = native["get_vae"]("WanVAE", config.vae.vae_pretrained, device=device,
                             dtype=torch.float32, config=config.vae)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    width, height = RESOLUTIONS[args.resolution]
    hw = torch.tensor([[height, width]], device=device, dtype=torch.float32)
    chi = "\n".join(config.text_encoder.chi_prompt)
    max_length = len(tokenizer.encode(chi)) + config.text_encoder.model_max_length - 2
    selection = [0] + list(range(-config.text_encoder.model_max_length + 1, 0))
    (folder / "videos").mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(pending):
        # The native sampler also uses the GLOBAL RNG for inter-step re-noising.
        seed = item["video_seed"]
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        generator = torch.Generator(device=device).manual_seed(seed)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        conditioned_prompt = item["prompt"] + " motion score: 10."
        with torch.inference_mode():
            tokens = tokenizer([chi + conditioned_prompt], max_length=max_length, padding="max_length",
                               truncation=True, return_tensors="pt").to(device)
            condition = text_encoder(tokens.input_ids, tokens.attention_mask)[0][:, None, selection]
            mask = tokens.attention_mask[:, selection]
            torch.cuda.synchronize()
            text_seconds = time.perf_counter() - t0
            z = torch.randn(1, 16, (contract["frames"] - 1) // 4 + 1, height // 8, width // 8,
                            device=device, generator=generator, dtype=torch.float32)
            solver = native["LongLiveFlowEuler"](
                model, condition=condition, model_kwargs={"data_info": {"img_hw": hw}, "mask": mask},
                flow_shift=7., base_chunk_frames=10, num_cached_blocks=-1,
                denoising_step_list=list(TIMESTEPS))
            trace = []
            hook = register_sampler_trace(solver, trace)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            try:
                latent = solver.sample(z, steps=4, generator=generator)
            finally:
                hook.remove()
            torch.cuda.synchronize()
            sample_seconds = time.perf_counter() - t1
            trace = [{**entry, "timestep": int(entry["timestep"].item())} for entry in trace]
            validate_trace(trace, contract["frames"])
            t2 = time.perf_counter()
            decoded = native["vae_decode"]("WanVAE", vae, latent.to(torch.float32))
            if isinstance(decoded, list):
                decoded = torch.stack(decoded)
            video = (127.5 * decoded + 127.5).clamp(0, 255).permute(0, 2, 3, 4, 1).to("cpu", torch.uint8)[0].numpy()
            torch.cuda.synchronize()
            decode_seconds = time.perf_counter() - t2
            generate_decode_seconds = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30
        target = folder / "videos" / item["filename"]
        temporary = target.with_name(f".{item['key']}.{os.getpid()}.partial.mp4")
        try:
            with imageio.get_writer(temporary, fps=16, codec="libx264", quality=8, macro_block_size=None) as writer:
                for frame in video:
                    writer.append_data(frame)
            check_video(temporary, width, height, contract["frames"])
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        receipt = {"contract_sha256": digest, "sample": item, "video_sha256": sha256(target),
                   "conditioned_prompt": conditioned_prompt, "forward_trace": trace,
                   "gpu": torch.cuda.get_device_name(), "model_load_seconds": load_seconds,
                   "cold_first_sample": index == 0, "text_seconds": text_seconds,
                   "denoise_seconds": sample_seconds, "vae_decode_and_to_cpu_seconds": decode_seconds,
                   "generate_decode_seconds": generate_decode_seconds,
                   "wall_seconds_including_encode_and_check": time.perf_counter() - t0,
                   "peak_allocated_gib": peak, "frames": contract["frames"], "fps": 16,
                   "model_parameters": sum(p.numel() for p in model.parameters())}
        atomic_json(folder / "receipts" / f"{item['key']}.json", receipt)
        print(f"{args.resolution} rank {args.rank}: {index+1}/{len(pending)} {item['key']} "
              f"denoise={sample_seconds:.2f}s decode={decode_seconds:.2f}s peak={peak:.2f}GiB", flush=True)
        del z, latent, decoded, video, condition, mask, tokens, solver


if __name__ == "__main__":
    main()
