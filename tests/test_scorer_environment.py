"""CPU smoke checks for the independent scoring environment."""
import json
import math

import pytest

decord = pytest.importorskip("decord", reason="Scoring-only dependencies are in .envs/vbench")
from longsana_bench.score import DIMENSIONS, tabulate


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
