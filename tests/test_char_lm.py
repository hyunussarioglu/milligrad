"""Exercise the character model in a fresh process with its own random seed."""

import subprocess
import sys
from pathlib import Path


def test_character_model_learns_different_continuations_after_a_space():
    result = subprocess.run(
        [sys.executable, "-m", "examples.char_lm"],
        cwd=Path(__file__).resolve().parents[1],
        check=True, capture_output=True, text=True,
    )
    assert "'one ' -> 'one two one two'" in result.stdout
    assert "'two ' -> 'two one two one'" in result.stdout
