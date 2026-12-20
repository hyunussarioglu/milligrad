"""Make sure the public documentation stays runnable and easy to navigate."""

import doctest
from pathlib import Path
import random
import re
import subprocess
import sys

import pytest

import stdgrad as sg


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = [ROOT / "README.md", ROOT / "CHANGELOG.md", *sorted(DOCS.glob("*.md"))]


@pytest.mark.parametrize("page", [p for p in PAGES if "```pycon" in p.read_text(encoding="utf-8")],
                         ids=lambda p: p.name)
def test_documented_examples(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = random.getstate()
    try:
        result = doctest.testfile(str(page), module_relative=False, encoding="utf-8", raise_on_error=True)
        assert result.attempted > 0
    finally:
        random.setstate(state)


@pytest.mark.parametrize("page", [ROOT / "README.md", DOCS / "index.md"], ids=lambda p: p.name)
def test_five_minute_example_runs_as_printed(page):
    text = page.read_text(encoding="utf-8")
    code = text.split("```python\n", 1)[1].split("```", 1)[0]
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True,
                            capture_output=True, text=True)
    assert result.stdout.strip() == "7.0"


def test_api_index_covers_public_exports():
    index = (DOCS / "api.md").read_text(encoding="utf-8")
    names = {name for row in index.splitlines() if row.startswith("|")
             for name in re.findall(r"`(\w+)`", row)}
    assert names == set(sg.__all__)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_local_documentation_links(page):
    text = page.read_text(encoding="utf-8")
    for url in re.findall(r"\]\(([^)\s]+)\)", text):
        if "://" in url:
            continue
        filename, _, anchor = url.partition("#")
        target = page.parent / filename if filename else page
        assert target.is_file(), f"Broken link in {page.name}: {url}"
        if anchor and target.suffix == ".md":
            headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE)
            slugs = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings}
            assert anchor in slugs, f"Missing section in {page.name}: {url}"
