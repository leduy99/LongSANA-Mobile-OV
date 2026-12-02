"""Check scoring loader isolation without importing any GPU dependencies."""
import os
from pathlib import Path
import subprocess

import pytest

from longsana_bench.benchmark import parse_args
from longsana_bench.runtime import scoring_cpp_runtime

ROOT = Path(__file__).resolve().parents[1]


def cpp_files(tmp_path):
    prefix = tmp_path / "vbench"
    library = tmp_path / "vbench-cxx/lib/libstdc++.so.6.0.33"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"private C++ runtime")
    library.with_name("libstdc++.so.6").symlink_to(library.name)
    maps = tmp_path / "maps"
    maps.write_text(f"0000-1000 r-xp 0000 00:00 0 {library}\n" * 2)
    return prefix, library, maps


def test_cpp_runtime_records_the_loaded_private_library(tmp_path):
    prefix, library, maps = cpp_files(tmp_path)
    record = scoring_cpp_runtime(prefix, maps)
    assert Path(record["path"]).resolve() == library
    assert record["bytes"] == len(b"private C++ runtime")
    assert len(record["sha256"]) == 64


@pytest.mark.parametrize("loaded", ["none", "system", "both"])
def test_cpp_runtime_refuses_host_or_duplicate_libraries(tmp_path, loaded):
    prefix, library, maps = cpp_files(tmp_path)
    entries = [str(library)] if loaded == "both" else []
    if loaded in ("system", "both"):
        entries.append("/lib64/libstdc++.so.6")
    maps.write_text("".join(f"0000-1000 r-xp 0000 00:00 0 {path}\n" for path in entries))
    with pytest.raises(RuntimeError, match="Use scripts/vbench_python.sh"):
        scoring_cpp_runtime(prefix, maps)


def test_cpp_runtime_missing_gives_setup_instruction(tmp_path):
    with pytest.raises(RuntimeError, match="setup.sh vbench"):
        scoring_cpp_runtime(tmp_path / "vbench", tmp_path / "maps")


def test_missing_runtime_launcher_fails_before_starting_python(tmp_path):
    script = tmp_path / "scripts/vbench_python.sh"
    script.parent.mkdir()
    script.write_text((ROOT / "scripts/vbench_python.sh").read_text())
    result = subprocess.run(["bash", str(script), "--version"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "run bash scripts/setup.sh vbench first" in result.stderr


def test_scoring_entrypoints_use_isolated_runtime_launcher():
    launcher = ROOT / "scripts/vbench_python.sh"
    assert os.access(launcher, os.X_OK)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    assert parse_args([]).vbench_python == str(launcher)
    setup = (ROOT / "scripts/setup.sh").read_text()
    run = (ROOT / "scripts/run.sh").read_text()
    assert 'PY="${ROOT}/scripts/vbench_python.sh"' in setup
    assert '--vbench-python "${ROOT}/scripts/vbench_python.sh"' in run
    assert 'CPP_ROOT="${ROOT}/.envs/vbench-cxx"' in setup
    assert '--no-default-packages --prefix "${CPP_ROOT}"' in setup
    assert 'install --quiet --yes --prefix "${CPP_ROOT}"' in setup
    assert 'install --quiet --yes --prefix "${ROOT}/.envs/vbench"' not in setup
