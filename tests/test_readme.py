"""Keep the README's gradient unbroadcasting example executable."""

import doctest
from pathlib import Path


def test_readme_examples():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    result = doctest.testfile(str(readme), module_relative=False, raise_on_error=True)
    assert result.attempted > 0
