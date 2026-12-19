"""Indexable datasets, reproducible splits and mini-batches."""

import random
from typing import Callable, Iterable, Iterator

from milligrad._state import require_keys
from milligrad.engine import Tensor


class Dataset:
    """Define length and integer indexing to supply samples on demand."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int):
        raise NotImplementedError


class TensorDataset(Dataset):
    """Return a tuple of aligned first-axis slices, even for a single tensor."""

    def __init__(self, *tensors: Tensor) -> None:
        if not tensors:
            raise ValueError("TensorDataset needs at least one tensor")
        if not all(isinstance(t, Tensor) for t in tensors):
            raise TypeError("TensorDataset expects Tensor inputs")
        if any(t.ndim == 0 for t in tensors):
            raise ValueError("Each tensor needs a sample dimension")
        if any(t.shape[0] != tensors[0].shape[0] for t in tensors):
            raise ValueError("All tensors must have the same number of samples")
        self.tensors = tensors

    def __len__(self) -> int:
        return self.tensors[0].shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        if type(index) is not int:
            raise TypeError("Dataset indices must be integers")
        return tuple(t[index] for t in self.tensors)


class Subset(Dataset):
    """Select samples by index without copying or fetching them up front."""

    def __init__(self, dataset: Dataset, indices: Iterable[int]) -> None:
        self.dataset = dataset
        self.indices = tuple(indices)
        size = len(dataset)
        for i in self.indices:
            if type(i) is not int:
                raise TypeError("Subset indices must be integers")
            if not -size <= i < size:
                raise IndexError(f"Subset index {i} out of bounds for {size} samples")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        if type(index) is not int:
            raise TypeError("Dataset indices must be integers")
        return self.dataset[self.indices[index]]


def _check_seed(seed: int | None) -> None:
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer or None")


def random_split(dataset: Dataset, lengths: Iterable[int], *, seed: int | None = None) -> list[Subset]:
    """Shuffle indices once and divide them into disjoint subsets of exact lengths."""
    _check_seed(seed)
    lengths = tuple(lengths)
    size = len(dataset)
    if any(type(n) is not int or n < 0 for n in lengths) or sum(lengths) != size:
        raise ValueError("Split lengths must be nonnegative integers summing to the dataset length")

    # Keep sampling independent of model initialization and dropout.
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    subsets = []
    start = 0
    for length in lengths:
        subsets.append(Subset(dataset, indices[start:start + length]))
        start += length
    return subsets


def _collate(samples: list):
    """Batch matching fields without detaching tensor inputs from autograd."""
    first = samples[0]
    if isinstance(first, Tensor):
        return Tensor.stack(samples)
    if isinstance(first, tuple):
        if any(not isinstance(s, tuple) or len(s) != len(first) for s in samples):
            raise ValueError("Each sample must have the same number of fields")
        return tuple(_collate(list(field)) for field in zip(*samples))
    if all(type(s) in (int, float) for s in samples):
        return Tensor(samples)
    raise TypeError("Use tensors, numbers, or tuples of these, or provide a collate_fn")


class DataLoader:
    """Read mini-batches lazily from an indexable dataset.

    A loader owns one cursor. Iterating again continues a partially consumed
    epoch. After the last batch, the next iteration starts a new epoch.
    len(loader) always counts the batches in a full epoch.
    """

    def __init__(self, dataset: Dataset, batch_size: int = 1, *, shuffle: bool = False,
                 drop_last: bool = False, seed: int | None = None,
                 collate_fn: Callable | None = None) -> None:
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(shuffle, bool) or not isinstance(drop_last, bool):
            raise TypeError("shuffle and drop_last must be booleans")
        if collate_fn is not None and not callable(collate_fn):
            raise TypeError("collate_fn must be callable")
        _check_seed(seed)
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.collate_fn = _collate if collate_fn is None else collate_fn
        if seed is None:
            seed = random.SystemRandom().getrandbits(64) if shuffle else 0
        self.seed = seed
        self.epoch = 0
        self._next_batch = 0
        self._order = None

    def _dataset_size(self) -> int:
        size = len(self.dataset)
        if self._order is not None and len(self._order) != size:
            raise RuntimeError("Dataset size changed during an epoch")
        return size

    def __len__(self) -> int:
        full, remainder = divmod(self._dataset_size(), self.batch_size)
        return full + int(bool(remainder) and not self.drop_last)

    def _make_order(self, seed: int, epoch: int) -> range | list[int]:
        indices = range(len(self.dataset))
        if not self.shuffle:
            return indices
        # Reconstruct any epoch directly, without replaying earlier ones
        # or drawing from the random stream used by dropout.
        order = list(indices)
        random.Random(seed + epoch).shuffle(order)
        return order

    def __iter__(self) -> Iterator:
        if not len(self):
            return iter(())
        if self._order is None:
            self._order = self._make_order(self.seed, self.epoch)
        return self._batches(self._order)

    def _batches(self, order) -> Iterator:
        # Old iterators stop when another iterator finishes the epoch or a
        # checkpoint replaces its cursor. A failed fetch leaves the cursor intact.
        while self._order is order:
            batch_count = len(self)
            start = self._next_batch * self.batch_size
            indices = order[start:start + self.batch_size]
            batch = self.collate_fn([self.dataset[i] for i in indices])
            # Advance before yield so a checkpoint inside the loop records
            # the next batch, including at the boundary between epochs.
            self._next_batch += 1
            if self._next_batch == batch_count:
                self.epoch += 1
                self._next_batch = 0
                self._order = None
            yield batch

    def state_dict(self) -> dict:
        """Snapshot the cursor and shuffle seed without serializing samples."""
        return {
            "dataset_size": self._dataset_size(), "batch_size": self.batch_size,
            "shuffle": self.shuffle, "drop_last": self.drop_last,
            "seed": self.seed, "epoch": self.epoch, "next_batch": self._next_batch,
        }

    def _prepare_state(self, state: dict) -> Callable[[], None]:
        current = self.state_dict()
        require_keys(state, current, "data loader state")
        for key in ("dataset_size", "batch_size", "shuffle", "drop_last"):
            if type(state[key]) is not type(current[key]) or state[key] != current[key]:
                raise ValueError(f"Data loader {key} does not match the checkpoint")
        seed, epoch, cursor = state["seed"], state["epoch"], state["next_batch"]
        if type(seed) is not int:
            raise ValueError("Data loader seed must be an integer")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Data loader epoch must be a nonnegative integer")
        if type(cursor) is not int or not 0 <= cursor < max(1, len(self)):
            raise ValueError("Data loader next_batch is out of range")
        order = self._make_order(seed, epoch) if cursor else None

        def commit():
            self.seed, self.epoch, self._next_batch = seed, epoch, cursor
            self._order = order

        return commit

    def load_state_dict(self, state: dict) -> None:
        """Continue from a snapshot with the same dataset and batching options."""
        apply = self._prepare_state(state)
        apply()
