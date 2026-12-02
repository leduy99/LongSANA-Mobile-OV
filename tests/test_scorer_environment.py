"""CPU smoke checks for the independent scoring environment."""
import json
import math
import os
from pathlib import Path
import subprocess

import pytest

decord = pytest.importorskip("decord", reason="Scoring-only dependencies are in .envs/vbench")
from longsana_bench.score import DIMENSIONS, tabulate

ROOT = Path(__file__).resolve().parents[1]


def test_detectron_import_uses_private_cpp_runtime_in_parent_and_child():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for candidate in (ROOT / ".cache/test-old-cxx/lib/libstdc++.so.6",
                      "/lib64/libstdc++.so.6", "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"):
        if Path(candidate).is_file():
            env["LD_PRELOAD"] = candidate
            env["LD_LIBRARY_PATH"] = str(Path(candidate).parent)
            break
    probe = ("import json, torch, detectron2._C; "
             "from longsana_bench.runtime import scoring_cpp_runtime; "
             "print(json.dumps(scoring_cpp_runtime()))")
    code = ("import json, subprocess, sys; " + probe + "; "
            "print(subprocess.check_output([sys.executable, '-c', " + repr(probe) + "], text=True))")
    result = subprocess.run([str(ROOT / "scripts/vbench_python.sh"), "-c", code],
                            env=env, check=True, capture_output=True, text=True)
    records = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    assert len(records) == 2 and records[0] == records[1]
    assert Path(records[0]["path"]).resolve().is_relative_to(ROOT / ".envs/vbench-cxx")


def test_detectron_cpp_operator_runs_on_cpu():
    import torch
    from detectron2.layers import nms_rotated

    boxes = torch.tensor([[0., 0., 4., 4., 0.], [0., 0., 4., 4., 0.], [20., 20., 4., 4., 0.]])
    scores = torch.tensor([.9, .8, .7])
    assert nms_rotated(boxes, scores, .5).tolist() == [0, 2]


def test_decord_actually_decodes_video_on_this_python(tmp_path):
    import imageio.v2 as imageio
    import numpy as np

    path = tmp_path / "decode.mp4"
    with imageio.get_writer(path, fps=16, codec="libx264", macro_block_size=None) as writer:
        for index in range(81):
            writer.append_data(np.full((32, 64, 3), index, dtype=np.uint8))
    reader = decord.VideoReader(str(path), ctx=decord.cpu(0), num_threads=1)
    assert len(reader) == 81 and reader.get_avg_fps() == pytest.approx(16)
    assert reader.get_batch([0, 40, 80]).asnumpy().shape == (3, 32, 64, 3)


def test_all_dimensions_are_aggregated_without_gpu_models(tmp_path):
    for dimension in DIMENSIONS:
        (tmp_path / f"{dimension}_eval_results.json").write_text(json.dumps({dimension: [.5, []]}))
    result = tabulate(tmp_path)
    assert set(result["raw"]) == set(DIMENSIONS)
    assert math.isfinite(result["total_score"])
    assert result["total_score"] == pytest.approx((4 * result["quality_score"] + result["semantic_score"]) / 5)
    assert (tmp_path / "summary.json").is_file()
