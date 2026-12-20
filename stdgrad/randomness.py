"""Reproduce initialization and dropout using Python's random state."""

import random
from collections.abc import Iterator
from contextlib import contextmanager


def manual_seed(seed: int) -> None:
    """Seed the shared Python generator used for random tensors and dropout.

    Shuffled DataLoader instances and random_split use independent generators.
    Pass their seed arguments explicitly to reproduce a full training run.
    """
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    random.seed(seed)


@contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Temporarily seed Python's process-wide generator, restoring it on exit."""
    state = random.getstate()
    try:
        manual_seed(seed)
        yield
    finally:
        random.setstate(state)
