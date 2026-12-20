"""Seed both model randomness and data order to reproduce a training run."""

import random

import pytest

import stdgrad as sg


def test_manual_seed_replays_initialization_and_dropout():
    def sample():
        return (sg.Tensor.randn((3,)).to_list(), sg.Linear(5, 3).state_dict(),
                sg.Dropout(0.5)(sg.Tensor.ones((12,))).to_list())

    with sg.seeded(1):
        sg.manual_seed(42)
        first = sample()
        assert sample() != first
        sg.manual_seed(42)
        assert sample() == first


def test_seeded_restores_nested_state_and_gaussian_cache_on_error():
    before = random.getstate()
    with sg.seeded(11):
        sg.Tensor.randn((1,))
        inner = random.getstate()
        with pytest.raises(RuntimeError):
            with sg.seeded(22):
                sg.Tensor.randn((3,))
                raise RuntimeError("stop")
        assert random.getstate() == inner
    assert random.getstate() == before


@pytest.mark.parametrize("bad", [True, False, "7", 0.5, None])
def test_invalid_seed_does_not_change_state(bad):
    before = random.getstate()
    with pytest.raises(TypeError, match="integer"):
        sg.manual_seed(bad)
    with pytest.raises(TypeError, match="integer"):
        with sg.seeded(bad):
            pytest.fail("invalid seed entered the block")
    assert random.getstate() == before


def test_seeded_training_repeats_with_independent_shuffle_and_split_seeds():
    def run():
        with sg.seeded(7):
            x = sg.Tensor([[i / 10] for i in range(12)])
            data = sg.TensorDataset(x, x * 2)
            train, _ = sg.random_split(data, [10, 2], seed=11)
            batches = sg.DataLoader(train, batch_size=2, shuffle=True, seed=13)
            model = sg.Sequential(sg.Linear(1, 4), sg.Dropout(0.3), sg.Linear(4, 1))
            opt = sg.SGD(model.parameters(), lr=0.05)
            history = sg.fit(model, batches, opt, sg.MSELoss(), epochs=3)
            return history.epochs, model.state_dict()

    start = random.getstate()
    assert run() == run()
    assert random.getstate() == start
