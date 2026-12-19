"""Run the bundled classifier in a fresh Python process."""

import subprocess
import sys
from pathlib import Path


def test_iris_example_trains_and_reports_held_out_metrics():
    result = subprocess.run(
        [sys.executable, "-m", "examples.iris"],
        cwd=Path(__file__).resolve().parents[1],
        check=True, capture_output=True, text=True,
    )
    lines = result.stdout.splitlines()
    assert "120 training flowers, 30 validation flowers" in lines[0]
    assert "8 shuffled training batches" in lines[1]
    rows = [line.split() for line in lines[3:]]
    assert [int(row[0]) for row in rows] == list(range(1, 7))
    assert float(rows[-1][1]) < float(rows[0][1])  # Training loss
    assert float(rows[-1][2]) < float(rows[0][2])  # Validation loss
    assert 90 <= float(rows[-1][3].rstrip("%")) <= 100
