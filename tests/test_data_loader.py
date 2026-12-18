"""Lazy batching, reproducible sampling and the next-batch cursor."""

import json
import random

import pytest

from milligrad import DataLoader, Dataset, Subset, Tensor, TensorDataset


@pytest.mark.parametrize("size,batch_size,drop_last,expected", [
    (0, 3, False, []),
    (1, 3, False, [[0]]),
    (1, 3, True, []),
    (4, 2, True, [[0, 1], [2, 3]]),
    (5, 2, True, [[0, 1], [2, 3]]),
    (5, 2, False, [[0, 1], [2, 3], [4]]),
])
def test_epoch_size_and_partial_batches(size, batch_size, drop_last, expected):
    loader = DataLoader(range(size), batch_size, drop_last=drop_last)
    assert len(loader) == len(expected)
    for _ in range(2):
        assert [x.to_list() for x in loader] == expected


def test_shuffled_batches_keep_fields_aligned_without_touching_global_random():
    dataset = TensorDataset(Tensor(list(range(13))), Tensor([[2 * i] for i in range(13)]))
    before = random.getstate()

    def epochs(seed):
        loader = DataLoader(dataset, 4, shuffle=True, seed=seed)
        orders = []
        for _ in range(2):
            ids = []
            for x, y in loader:
                assert y.to_list() == [[2 * i] for i in x.to_list()]
                ids.extend(x.to_list())
            assert sorted(ids) == list(range(13))
            orders.append(ids)
        return orders

    first, second = epochs(5)
    assert first != second
    assert epochs(5) == [first, second]
    assert epochs(6)[0] != first
    assert random.getstate() == before


def test_repeated_subset_samples_contribute_to_source_gradients():
    source = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
    dataset = TensorDataset(source.transpose(0, 1))
    batch, = next(iter(DataLoader(Subset(dataset, [2, 0, 2]), 3)))
    assert batch.to_list() == [[3, 6], [1, 4], [3, 6]]
    batch.sum().backward()
    assert source.grad.to_list() == [[1, 0, 2], [1, 0, 2]]


def test_custom_dataset_reads_only_needed_samples_and_skips_dropped_tail():
    reads = []

    class Samples(Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, i):
            reads.append(i)
            return Tensor([i, -i]), i % 2

    loader = DataLoader(Samples(), 2, drop_last=True)
    batches = iter(loader)
    assert reads == []
    x, y = next(batches)
    assert reads == [0, 1]
    assert x.to_list() == [[0, 0], [1, -1]] and y.to_list() == [0, 1]
    assert len(list(batches)) == 1
    assert reads == [0, 1, 2, 3]


def test_custom_collation_failure_does_not_advance_cursor():
    calls = []

    def combine(samples):
        calls.append(samples)
        if len(calls) == 1:
            raise ValueError("retry")
        return "".join(samples)

    loader = DataLoader(["a", "b", "c"], 2, collate_fn=combine)
    with pytest.raises(ValueError, match="retry"):
        next(iter(loader))
    assert list(loader) == ["ab", "c"]
    assert calls == [["a", "b"], ["a", "b"], ["c"]]


def test_cursor_is_shared_and_restore_invalidates_existing_iterators():
    loader = DataLoader(range(7), 2)
    first = iter(loader)
    assert next(first).to_list() == [0, 1]
    state = json.loads(json.dumps(loader.state_dict()))
    assert next(iter(loader)).to_list() == [2, 3]
    loader.load_state_dict(state)
    assert list(first) == []
    assert [x.to_list() for x in loader] == [[2, 3], [4, 5], [6]]
    assert loader.epoch == 1 and len(loader) == 4


@pytest.mark.parametrize("restore", [False, True])
def test_dataset_resize_mid_epoch_fails_before_reading_wrong_samples(restore):
    data = list(range(6))
    loader = DataLoader(data, 2)
    batches = iter(loader)
    next(batches)
    if restore:
        loader.load_state_dict(loader.state_dict())
    data.extend([6, 7])
    with pytest.raises(RuntimeError, match="size"):
        if restore:
            batches = iter(loader)
        next(batches)
    with pytest.raises(RuntimeError, match="size"):
        loader.state_dict()


@pytest.mark.parametrize("field,value", [
    ("next_batch", 3), ("next_batch", -1), ("next_batch", False),
    ("epoch", 0.5), ("epoch", -1), ("seed", None),
    ("shuffle", 1), ("batch_size", 2.0), ("unexpected", 2),
])
def test_invalid_snapshot_keeps_live_iterator(field, value):
    loader = DataLoader(range(5), 2, shuffle=True, seed=37)
    batches = iter(loader)
    next(batches)
    before = loader.state_dict()
    with pytest.raises(ValueError):
        loader.load_state_dict({**before, field: value})
    assert loader.state_dict() == before
    assert len(list(batches)) == 2


@pytest.mark.parametrize("options, error", [
    ({"batch_size": 0}, ValueError), ({"batch_size": True}, ValueError),
    ({"batch_size": 1.5}, ValueError), ({"seed": True}, ValueError),
    ({"shuffle": 1}, TypeError), ({"drop_last": "false"}, TypeError),
    ({"collate_fn": 1}, TypeError),
])
def test_invalid_loader_options(options, error):
    with pytest.raises(error):
        DataLoader(range(2), **options)


def test_inconsistent_sample_structure_is_not_silently_truncated():
    with pytest.raises(ValueError, match="fields"):
        list(DataLoader([(1, 2), (3,)], 2))
    with pytest.raises(TypeError, match="collate_fn"):
        list(DataLoader(["text"]))
