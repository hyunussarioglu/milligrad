"""Exercise the character model in a fresh process with its own random seed."""

import json
import subprocess
import sys
from pathlib import Path


def run_example(*args):
    return subprocess.run(
        [sys.executable, "-m", "examples.char_lm", *args],
        cwd=Path(__file__).resolve().parents[1],
        check=True, capture_output=True, text=True,
    ).stdout


def test_character_model_learns_different_continuations_after_a_space():
    output = run_example()
    assert "'one ' -> 'one two one two'" in output
    assert "'two ' -> 'two one two one'" in output


def test_resume_and_generate_in_fresh_processes(tmp_path):
    direct, split = tmp_path / "direct.json", tmp_path / "split.json"
    output = run_example("--steps", "2", "--save", direct)
    run_example("--steps", "1", "--save", split)
    run_example("--resume", split, "--steps", "1", "--save", split)
    expected = json.loads(direct.read_text(encoding="utf-8"))
    assert expected["step"] == 2
    assert json.loads(split.read_text(encoding="utf-8")) == expected
    assert run_example("--load", split) == output.split("\n", 1)[1]
