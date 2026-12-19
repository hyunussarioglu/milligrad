"""Check the bundled UCI data and the handwritten digit classifier."""

from collections import Counter
from pathlib import Path
import subprocess
import sys

from examples.digits import load_digits


def test_offline_digit_splits_are_balanced_and_disjoint():
    def pixels(split, per_class):
        images, labels = load_digits(split).tensors
        assert images.shape == (10 * per_class, 1, 8, 8)
        assert images.min().item() == 0 and images.max().item() == 1
        assert Counter(labels.to_list()) == {i: per_class for i in range(10)}
        return {tuple(row) for row in images.reshape((10 * per_class, 64)).to_list()}

    assert pixels("train", 40).isdisjoint(pixels("test", 20))


def test_digits_example_learns_to_classify_unseen_writers():
    result = subprocess.run(
        [sys.executable, "-m", "examples.digits"],
        cwd=Path(__file__).resolve().parents[1],
        check=True, capture_output=True, text=True,
    )
    lines = result.stdout.splitlines()
    losses = [float(line.split()[-1]) for line in lines if line.startswith("Epoch ")]
    assert losses[-1] < losses[0]
    assert "200 digits from unseen writers" in lines[-1]
    assert 90 <= float(lines[-1].split()[2].rstrip("%")) <= 100
