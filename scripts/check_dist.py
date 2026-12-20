"""Install and exercise each distribution in its own clean environment."""

import argparse
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import venv
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "milligrad"


def check_contents(wheel, source):
    """Check the installed library stays small and the source examples stay runnable."""
    modules = {p.relative_to(ROOT).as_posix() for p in (ROOT / PACKAGE).glob("*.py")}
    with zipfile.ZipFile(wheel) as archive:
        files = {name for name in archive.namelist() if ".dist-info/" not in name}
        if files != modules:
            raise ValueError(f"Unexpected or missing wheel files: {sorted(files ^ modules)}")
        for module in modules:
            if archive.read(module) != (ROOT / module).read_bytes():
                raise ValueError(f"Wheel differs from the checkout: {module}")
        if not any(name.endswith(".dist-info/licenses/LICENSE") for name in archive.namelist()):
            raise ValueError("Missing wheel license")
    required = modules | {"pyproject.toml", "MANIFEST.in", "LICENSE", "README.md", "CHANGELOG.md", "demo.py",
                          "scripts/check_dist.py", "benchmarks/tensor_ops.py"}
    for pattern in ("docs/*.md", "tests/*.py", "examples/*.py", "examples/*.ipynb",
                    "examples/*.svg", "examples/data/*.csv", "examples/data/*.md"):
        required.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    with tarfile.open(source) as archive:
        prefix = source.name.removesuffix(".tar.gz")
        for name in sorted(required):
            member = archive.extractfile(f"{prefix}/{name}")
            if member is None or member.read() != (ROOT / name).read_bytes():
                raise ValueError(f"Source archive differs from the checkout: {name}")


# Run with the new environment's interpreter in isolated mode so the checkout
# and the user's PYTHONPATH cannot mask a broken installation.
SMOKE = """
from importlib.metadata import distribution
from pathlib import Path
import sys

import milligrad as mg

dist = distribution(mg.__name__)
assert dist.version == mg.__version__ == sys.argv[1]
assert Path(mg.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert all(hasattr(mg, name) for name in mg.__all__)
x = mg.Tensor([2, 3], requires_grad=True)
(x ** 2).sum().backward()
assert x.grad.to_list() == [4, 6]
print(f"Imported {dist.name} {dist.version} from {mg.__file__}")
"""


def check_install(artifact, version):
    with tempfile.TemporaryDirectory() as folder:
        venv.create(folder, with_pip=True)
        python = Path(folder) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*args):
            subprocess.run([python, "-I", *args], check=True, cwd=folder)

        run("-m", "pip", "install", "--no-deps", "--no-cache-dir", artifact)
        run("-m", "pip", "check")
        run("-c", SMOKE, version)
        run(ROOT / "examples" / "iris.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "dist")
    directory = parser.parse_args().directory.resolve()
    wheels = list(directory.glob("*.whl"))
    sources = list(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        parser.error("Build one wheel and one source archive in a clean directory")
    wheel, source = wheels[0], sources[0]
    version = wheel.name.removeprefix(f"{PACKAGE}-").removesuffix("-py3-none-any.whl")
    if (wheel.name != f"{PACKAGE}-{version}-py3-none-any.whl"
            or source.name != f"{PACKAGE}-{version}.tar.gz"):
        parser.error(f"Expected a matching {PACKAGE} universal wheel and source archive")
    check_contents(wheel, source)
    for artifact in (wheel, source):
        print(f"Checking {artifact.name}", flush=True)
        check_install(artifact, version)


if __name__ == "__main__":
    main()
