"""Install and exercise each distribution in its own clean environment."""

import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen
import venv
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "stdgrad"
INDEXES = {
    "testpypi": ("test.pypi.org", "test-files.pythonhosted.org"),
    "pypi": ("pypi.org", "files.pythonhosted.org"),
}


def check_release_notes(version, changelog):
    """Keep unreleased builds out of both public indexes."""
    heading = rf"^## {re.escape(version)} \(([0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}})\)$"
    match = re.search(heading, changelog, re.MULTILINE)
    if not match:
        raise ValueError(f"Expected a dated changelog entry for {version}")
    date.fromisoformat(match.group(1))


def check_index(index, version, artifacts):
    """Confirm both published files are byte-for-byte copies of the local build."""
    host, files_host = INDEXES[index]
    with urlopen(f"https://{host}/pypi/{PACKAGE}/{version}/json", timeout=30) as response:
        files = json.load(response)["urls"]
    if sorted(f["filename"] for f in files) != sorted(path.name for path in artifacts):
        raise ValueError(f"Unexpected files for {PACKAGE} {version} on {host}")
    for artifact in artifacts:
        entry = next(f for f in files if f["filename"] == artifact.name)
        expected = artifact.read_bytes()
        digest = hashlib.sha256(expected).hexdigest()
        if entry["yanked"] or entry["digests"]["sha256"] != digest:
            raise ValueError(f"Yanked or mismatched file on {host}: {artifact.name}")
        url = urlsplit(entry["url"])
        if url.scheme != "https" or url.netloc != files_host:
            raise ValueError(f"Unexpected download location for {artifact.name}")
        with urlopen(entry["url"], timeout=30) as response:
            if response.read(len(expected) + 1) != expected:
                raise ValueError(f"Download differs from {artifact.name}")
        print(f"Verified {artifact.name} on {host} (SHA256 {digest})")


def check_contents(wheel, source):
    """Check the installed library stays small and the source examples stay runnable."""
    modules = {p.relative_to(ROOT).as_posix() for p in (ROOT / PACKAGE).glob("*.py")}
    modules.add(f"{PACKAGE}/py.typed")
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
                          "scripts/check_dist.py", "benchmarks/tensor_ops.py", "mkdocs.yml"}
    for pattern in ("docs/*.md", "docs/assets/*.js", "docs/assets/*.css", "docs/assets/*.svg",
                    "tests/*.py", "examples/*.py", "examples/*.ipynb",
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

import stdgrad as sg

dist = distribution(sg.__name__)
assert dist.version == sg.__version__ == sys.argv[1]
assert Path(sg.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert Path(sg.__file__).with_name("py.typed").is_file()
assert all(hasattr(sg, name) for name in sg.__all__)
x = sg.Tensor([2, 3], requires_grad=True)
(x ** 2).sum().backward()
assert x.grad.to_list() == [4, 6]
print(f"Imported {dist.name} {dist.version} from {sg.__file__}")
"""


def check_install(artifact, version):
    with tempfile.TemporaryDirectory() as folder:
        # Match python -m venv. Relocatable POSIX builds can lose the path to
        # their standard library when the executable is copied.
        venv.create(folder, with_pip=True, symlinks=os.name != "nt")
        python = Path(folder) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*args):
            subprocess.run([python, "-I", *args], check=True, cwd=folder)

        run("-m", "pip", "install", "--no-deps", "--no-cache-dir", artifact)
        run("-m", "pip", "check")
        run("-c", SMOKE, version)
        run("-m", "doctest", ROOT / "docs" / "pypi.md")
        run(ROOT / "examples" / "iris.py")


def distributions(directory, expected_version=None):
    """Only the verified pair may reach the upload step."""
    wheels = list(directory.glob("*.whl"))
    sources = list(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1 or len(list(directory.iterdir())) != 2:
        raise ValueError("Build one wheel and one source archive in a clean directory")
    wheel, source = wheels[0], sources[0]
    version = wheel.name.removeprefix(f"{PACKAGE}-").removesuffix("-py3-none-any.whl")
    if (wheel.name != f"{PACKAGE}-{version}-py3-none-any.whl"
            or source.name != f"{PACKAGE}-{version}.tar.gz"):
        raise ValueError(f"Expected a matching {PACKAGE} universal wheel and source archive")
    if expected_version is not None and version != expected_version:
        raise ValueError(f"Expected {PACKAGE} {expected_version}, found {version}")
    return version, wheel, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "dist")
    parser.add_argument("--version", help="Require this exact release version")
    parser.add_argument("--require-dated-notes", action="store_true",
                        help="Require a dated changelog entry before publishing")
    parser.add_argument("--index", choices=INDEXES, help="Compare both files with a live index")
    args = parser.parse_args()
    version, wheel, source = distributions(args.directory.resolve(), args.version)
    if args.require_dated_notes:
        check_release_notes(version, (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    check_contents(wheel, source)
    if args.index:
        check_index(args.index, version, (wheel, source))
    for artifact in (wheel, source):
        print(f"Checking {artifact.name}", flush=True)
        check_install(artifact, version)


if __name__ == "__main__":
    main()
