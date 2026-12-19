"""Lazy sample access and reproducible, non-overlapping dataset splits."""

import random

import pytest

from milligrad.data import Dataset, Subset, TensorDataset, random_split
from milligrad.engine import Tensor


def test_tensor_dataset_keeps_alignment_and_view_gradients():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
    data = TensorDataset(x.transpose(0, 1), Tensor([7, 8, 9]))
    assert len(data) == 3
    row, label = data[-1]
    assert row.to_list() == [3, 6] and row.storage is x.storage
    assert label.shape == () and label.item() == 9
    row.sum().backward()
    assert x.grad.to_list() == [[0, 0, 1], [0, 0, 1]]
    with pytest.raises(IndexError):
        data[3]


def test_single_tensor_returns_one_element_tuple():
    sample = TensorDataset(Tensor([1, 2]))[0]
    assert isinstance(sample, tuple) and len(sample) == 1
    assert sample[0].item() == 1


def test_invalid_tensor_dataset_inputs():
    with pytest.raises(ValueError, match="at least one"):
        TensorDataset()
    with pytest.raises(TypeError):
        TensorDataset([1, 2])
    with pytest.raises(ValueError, match="dimension"):
        TensorDataset(Tensor(1))
    with pytest.raises(ValueError, match="same number"):
        TensorDataset(Tensor([1, 2]), Tensor([1]))


def test_subset_copies_indices_and_fetches_only_requested_samples():
    calls = []

    class Samples(Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, index):
            calls.append(index)
            return index * 10

    data = Samples()
    indices = [3, 1, 3]
    subset = Subset(data, indices)
    indices.clear()
    assert subset.dataset is data and subset.indices == (3, 1, 3)
    assert len(subset) == 3 and calls == []
    assert subset[-1] == 30 and Subset(subset, [1])[0] == 10
    assert calls == [3, 1]


@pytest.mark.parametrize("index, error", [(True, TypeError), (0.5, TypeError),
                                          (2, IndexError), (-3, IndexError)])
def test_invalid_indices(index, error):
    data = TensorDataset(Tensor([10, 20]))
    with pytest.raises(error):
        Subset(data, [index])
    for dataset in (data, Subset(data, [1, 0])):
        with pytest.raises(error):
            dataset[index]


def test_split_is_reproducible_disjoint_and_independent_of_global_random():
    data = TensorDataset(Tensor(list(range(150))))
    before = random.getstate()
    train, valid = random_split(data, [120, 30], seed=42)
    assert train.dataset is valid.dataset is data
    assert (len(train), len(valid)) == (120, 30)
    assert sorted(train.indices + valid.indices) == list(range(150))
    assert train.indices == random_split(data, [120, 30], seed=42)[0].indices
    assert train.indices != random_split(data, [120, 30], seed=43)[0].indices
    random_split(data, [150])
    assert random.getstate() == before


def test_empty_dataset_allows_empty_splits():
    data = TensorDataset(Tensor.zeros((0, 3)))
    assert [len(part) for part in random_split(data, [0, 0])] == [0, 0]


@pytest.mark.parametrize("lengths", [[1], [2, 1], [3, -1], [True, 1], [1.0, 1]])
def test_invalid_lengths(lengths):
    with pytest.raises(ValueError, match="lengths"):
        random_split(range(2), lengths)


@pytest.mark.parametrize("seed", [True, 0.5, "42"])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        random_split(range(2), [1, 1], seed=seed)
