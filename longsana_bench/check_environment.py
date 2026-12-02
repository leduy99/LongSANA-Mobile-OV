"""Check a fresh environment without requiring a CUDA allocation."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import site
import sys

from .common import DIMENSIONS, atomic_json
from .protocol import SOURCE_COMMIT, VBENCH_COMMIT, git_pin
from .runtime import scoring_cpp_runtime

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("inference", "vbench"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = [str(Path(value).resolve()) for value in sys.path if "site-packages" in value]
    if site.ENABLE_USER_SITE or any(not Path(value).is_relative_to(Path(sys.prefix).resolve()) for value in paths):
        raise RuntimeError(f"Environment leaks external site-packages: {paths}")
    if args.backend == "inference":
        from .native import imports, load_native_config, versions

        repo = ROOT / "third_party/Sana"
        native = imports(repo)
        load_native_config(native, repo)
        git_pin(repo, SOURCE_COMMIT)
        packages = versions()
    else:
        repo = ROOT / "third_party/VBench"
        git_pin(repo, VBENCH_COMMIT)
        cpp_runtime = scoring_cpp_runtime()
        import torch
        import detectron2
        import detectron2._C

        packages = {"torch": torch.__version__, "detectron2": detectron2.__version__,
                    "cpp_runtime": cpp_runtime,
                    "detectron2_compiler": detectron2._C.get_compiler_version(),
                    "detectron2_cuda": detectron2._C.get_cuda_version()}
        sys.path.insert(0, str(repo))
        for dimension in DIMENSIONS:
            import_module(f"vbench.{dimension}")
    result = {"backend": args.backend, "python": sys.executable, "prefix": sys.prefix,
              "external_site_packages": False, "packages": packages}
    if args.output:
        atomic_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
