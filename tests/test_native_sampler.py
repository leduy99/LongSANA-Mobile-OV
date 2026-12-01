"""Exercise the actual released sampler on CPU with a lightweight stand-in DiT."""
from pathlib import Path

import pytest

from longsana_bench.native import imports, load_native_config
from longsana_bench.protocol import validate_trace

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "third_party/Sana/diffusion").is_dir(), reason="Run setup inference first")
def test_actual_upstream_sampler_cache_calls_and_rng_are_reproducible():
    pytest.importorskip("xformers")
    native = imports(ROOT / "third_party/Sana")
    config = load_native_config(native, ROOT / "third_party/Sana")
    assert config.model.attn_type == "cachedcausal"
    torch = native["torch"]

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            self.blocks = torch.nn.ModuleList([torch.nn.Identity()])
            self.trace = []

        def forward(self, x, t, y, **kwargs):
            self.trace.append({"start": kwargs["start_f"], "end": kwargs["end_f"],
                               "timestep": int(t[0]), "cache": kwargs["save_kv_cache"]})
            return torch.zeros_like(x, dtype=torch.bfloat16), [[torch.ones(1), torch.ones(1), None]]

    def sample(seed):
        torch.manual_seed(seed)
        model = Stub()
        initial = torch.randn(1, 16, 21, 2, 2, generator=torch.Generator().manual_seed(seed))
        solver = native["LongLiveFlowEuler"](
            model, condition=torch.ones(1, 1, 4, 8), model_kwargs={"mask": torch.ones(1, 4)},
            flow_shift=7, base_chunk_frames=10, num_cached_blocks=-1)
        output = solver.sample(initial)
        validate_trace(model.trace, 81)
        assert output.shape == initial.shape and torch.isfinite(output).all()
        assert len(model.trace) == 10
        return output

    first = sample(42)
    torch.randn(137)
    assert torch.equal(first, sample(42))
    assert not torch.equal(first, sample(43))
