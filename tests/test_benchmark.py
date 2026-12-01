"""Protocol tests do not need CUDA, LongSANA assets, PyAV or VBench models."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from longsana_bench import benchmark as runner
from longsana_bench import protocol
from longsana_bench.native import normalize_state


def native_trace(frames=81):
    result, start = [], 0
    for chunk in range((frames - 1) // 40):
        end = start + (11 if chunk == 0 else 10)
        result.extend({"start": start, "end": end, "timestep": t, "cache": False}
                      for t in protocol.BF16_TIMESTEPS)
        result.append({"start": start, "end": end, "timestep": 0, "cache": True})
        start = end
    return result


@pytest.mark.parametrize("frames", [41, 81, 481, 961])
def test_native_chunks_include_cache_forward(frames):
    trace = native_trace(frames)
    protocol.validate_trace(trace, frames)
    assert len(trace) == 5 * ((frames - 1) // 40)
    assert sum(row["cache"] for row in trace) == (frames - 1) // 40
    with pytest.raises(ValueError, match="sampler trace"):
        protocol.validate_trace(trace[:-1], frames)


@pytest.mark.parametrize("change", ["timestep", "cache", "start", "end", "extra", "missing"])
def test_sampler_trace_rejects_wrong_schedule_and_cache_calls(change):
    trace = native_trace()
    if change == "extra":
        trace.append(dict(trace[-1]))
    elif change == "missing":
        trace.clear()
    elif change == "cache":
        trace[0][change] = True
    else:
        trace[0][change] += 1
    with pytest.raises(ValueError, match="sampler trace differs at call"):
        protocol.validate_trace(trace, 81)


@pytest.mark.parametrize("frames,samples,limit", [(49, 5, 0), (81, 1, 0), (481, 5, 0), (81, 6, 2)])
def test_diagnostics_cannot_be_claimed_as_full_benchmark(frames, samples, limit):
    with pytest.raises(ValueError):
        protocol.validate_settings(frames, ["832x480"], samples, limit)


def test_sample_seeds_survive_worker_count_and_sample_count_changes():
    prompts = ["A red panda", "A toy car"]
    one = protocol.plan(prompts, 1, 42)
    five = protocol.plan(prompts, 5, 42)
    assert one == [row for row in five if row["sample_index"] == 0]
    assert sorted(five, key=lambda row: row["key"]) == sorted(
        [row for rank in range(3) for row in five[rank::3]], key=lambda row: row["key"])
    assert len({row["video_seed"] for row in five}) == 10
    assert all("anchor_seed" not in row for row in five)


def test_score_work_is_complete_without_duplication():
    groups = protocol.jobs(list(protocol.RESOLUTIONS), 8)
    tasks = [item for group in groups for item in group]
    assert len(tasks) == len(set(tasks)) == 32
    assert all(group for group in groups)


def test_checkpoint_loading_only_normalizes_native_prefix():
    assert normalize_state({"generator": {"model.a": 1, "model.b": 2, "pos_embed": 3}}) == {"a": 1, "b": 2}
    assert normalize_state({"state_dict": {"a": 1}}) == {"a": 1}


def test_receipts_bind_exact_video_and_sample(tmp_path):
    item = protocol.plan(["A panda"], 1, 42)[0]
    video, receipt = tmp_path / "v.mp4", tmp_path / "r.json"
    video.write_bytes(b"verified sample")
    protocol.atomic_json(receipt, {"sample": item, "contract_sha256": "contract",
                                  "video_sha256": protocol.sha256(video)})
    assert protocol.receipt_matches(receipt, item, "contract", video)
    assert not protocol.receipt_matches(receipt, item, "other", video)
    assert not protocol.receipt_matches(receipt, {**item, "video_seed": 0}, "contract", video)
    video.write_bytes(b"replacement")
    assert not protocol.receipt_matches(receipt, item, "contract", video)


def test_verification_rejects_missing_coverage_and_modified_media(tmp_path):
    contract = {"prompts": ["A panda"], "samples_per_prompt": 1, "seed": 42,
                "resolutions": ["512x288"], "frames": 81}
    items = protocol.plan(contract["prompts"], 1, 42)
    protocol.atomic_json(tmp_path / "sample_plan.json", items)
    with pytest.raises(ValueError, match="coverage"):
        protocol.verify_generation(tmp_path, contract)
    folder, item = tmp_path / "512x288", items[0]
    (folder / "videos").mkdir(parents=True)
    video = folder / "videos" / item["filename"]
    video.write_bytes(b"video bytes")
    receipt = {"sample": item, "contract_sha256": protocol.fingerprint(contract),
               "video_sha256": protocol.sha256(video), "forward_trace": native_trace()}
    protocol.atomic_json(folder / "receipts" / f"{item['key']}.json", receipt)
    assert protocol.verify_generation(tmp_path, contract) == items
    video.write_bytes(b"regenerated after scoring")
    with pytest.raises(ValueError, match="receipt"):
        protocol.verify_generation(tmp_path, contract)
    receipt["video_sha256"] = protocol.sha256(video)
    protocol.atomic_json(folder / "receipts" / f"{item['key']}.json", receipt)
    with pytest.raises(ValueError, match="bytes changed"):
        protocol.verify_generation(tmp_path, contract)


def test_score_contract_refuses_stale_assets(tmp_path):
    args = SimpleNamespace(output_dir=tmp_path)
    protocol.atomic_json(tmp_path / "512x288/verified_generation.json", {"videos": ["a"]})
    protocol.atomic_json(tmp_path / "score_assets.json", ["assets-v1"])
    protocol.atomic_json(tmp_path / "score_environment.json", {"torch": "2.5.1"})
    runner.verify_score_inputs(args, "512x288")
    protocol.atomic_json(tmp_path / "score_assets.json", ["assets-v2"])
    with pytest.raises(ValueError, match="inputs changed"):
        runner.verify_score_inputs(args, "512x288")


def test_asset_contract_survives_json_round_trip(tmp_path, monkeypatch):
    from unittest.mock import Mock

    source = tmp_path / "config.json"
    source.write_text("asset")
    fake_hub = SimpleNamespace(hf_hub_download=Mock(return_value=str(source)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    value = protocol.assets(offline=True)
    assert value == json.loads(json.dumps(value))
    assert fake_hub.hf_hub_download.call_count == 2 + len(protocol.GEMMA_FILES)


def test_video_check_decodes_all_frames_at_exact_resolution(tmp_path):
    imageio = pytest.importorskip("imageio.v2")
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    path = tmp_path / "synthetic.mp4"
    with imageio.get_writer(path, fps=16, codec="libx264", macro_block_size=None) as writer:
        for value in range(81):
            writer.append_data(np.full((32, 64, 3), value, dtype=np.uint8))
    protocol.check_video(path, 64, 32, 81)
    with pytest.raises(ValueError, match="Incomplete"):
        protocol.check_video(path, 64, 32, 80)
    with pytest.raises(ValueError, match="shape"):
        protocol.check_video(path, 32, 64, 81)


def test_score_worker_uses_only_existing_vbench_interface(tmp_path, monkeypatch):
    protocol.atomic_json(tmp_path / "run_contract.json", {"resolutions": ["512x288"]})
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kwargs: calls.append(command))
    args = SimpleNamespace(output_dir=tmp_path, vbench_repo=tmp_path, rank=0, workers=1)
    runner.score_worker(args)
    assert len(calls) == 16
    for command in calls:
        assert command[1:3] == ["-m", "longsana_bench.score"]
        assert command[command.index("--expected-samples-per-prompt") + 1] == "5"
        assert "quicksr" not in " ".join(command).lower()


def test_cli_help_needs_no_training_or_model_dependencies(tmp_path):
    # -S removes all third-party site-packages, including torch, av and vbench.
    for module in ("longsana_bench.benchmark", "longsana_bench.native"):
        subprocess.run([sys.executable, "-S", "-m", module, "--help"],
                       cwd=ROOT, check=True, capture_output=True)


def test_launcher_shell_syntax_and_smoke_resources():
    for name in ("setup.sh", "vbench_longsana_native_1node8gpu.sbatch",
                 "smoke_longsana_native_1node1gpu.sbatch", "smoke_longsana_native_local.sbatch"):
        subprocess.run(["bash", "-n", str(ROOT / "scripts" / name)], check=True)
    smoke = (ROOT / "scripts/smoke_longsana_native_1node1gpu.sbatch").read_text()
    main = (ROOT / "scripts/vbench_longsana_native_1node8gpu.sbatch").read_text()
    assert "#SBATCH --gres=gpu:1" in smoke and "WORKERS=1" in smoke
    assert "#SBATCH --gres=gpu:8" in main
    assert "scripts/run.sh" in main
    shared = (ROOT / "scripts/run.sh").read_text()
    assert "setup.sh all" in shared and "setup.sh inference" in shared


def test_new_repo_has_no_legacy_runtime_dependency():
    for folder in (ROOT / "longsana_bench", ROOT / "scripts"):
        for path in folder.iterdir():
            if path.suffix not in (".py", ".sh", ".sbatch"):
                continue
            text = path.read_text()
            for legacy in ("neo_mobileov", "neo_vbench", "pure_sana", "New-Mobile-OV",
                           "benchmark_joint_v2_native", "vbench_joint_native_protocol"):
                assert legacy not in text, f"Legacy dependency in {path}: {legacy}"
    setup = (ROOT / "scripts/setup.sh").read_text()
    assert "--channel conda-forge python=3.10 pip" in setup
    assert "--clone" not in setup and "system-site-packages" not in setup
