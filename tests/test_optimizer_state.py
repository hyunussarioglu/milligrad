"""Optimizer snapshots are independent, portable, and validated before use."""

import json
import math

import pytest

from milligrad import Adam, SGD, Tensor


@pytest.mark.parametrize("kind, options, buffers", [
    (SGD, {"momentum": 1.0}, ("velocities",)),
    (Adam, {"betas": (0.6, 0.8), "eps": 1e-5}, ("m", "v")),
])
def test_json_round_trip_resumes_on_new_parameters(kind, options, buffers):
    x, y = Tensor([1, -2]), Tensor(3)
    original = kind([x, y, x], lr=0.15, **options)
    x.grad, y.grad = Tensor([4, -1]), Tensor(-0.5)
    original.step()

    state = original.state_dict()
    assert state["type"] == kind.__name__
    for name in buffers:
        assert [record["shape"] for record in state[name]] == [[2], []]
    if kind is Adam:
        assert state["t"] == 1 and state["betas"] == [0.6, 0.8]
    encoded = json.dumps(state, allow_nan=False)

    new_x, new_y = Tensor(x), Tensor(y)
    resumed = kind([new_x, new_y])
    resumed.load_state_dict(json.loads(encoded))
    assert resumed.params == [new_x, new_y]
    assert resumed.state_dict() == state
    for opt in (original, resumed):
        opt.params[0].grad = Tensor([-2, 3])
        opt.params[1].grad = Tensor(1.5)
        opt.step()
    assert new_x.to_list() == x.to_list() and new_y.item() == y.item()
    assert resumed.state_dict() == original.state_dict()
    assert state == json.loads(encoded)  # Later updates cannot change the snapshot.


@pytest.mark.parametrize("kind, buffer", [(SGD, "velocities"), (Adam, "m")])
def test_prepared_state_is_independent_and_waits_for_commit(kind, buffer):
    p = Tensor(1)
    opt = kind([p])
    before = opt.state_dict()
    state = kind([p], lr=0.2).state_dict()
    state[buffer][0]["data"][0] = -3
    commit = opt._prepare_state(state)
    assert opt.state_dict() == before
    state["lr"] = 0
    state[buffer][0]["data"][0] = 7
    commit()
    assert opt.lr == 0.2 and opt.state_dict()[buffer][0]["data"] == [-3]


@pytest.mark.parametrize("kind, field, invalid", [
    (SGD, "lr", -1), (SGD, "momentum", -0.1), (SGD, "momentum", True),
    (Adam, "lr", math.inf), (Adam, "eps", 0), (Adam, "eps", math.nan),
    (Adam, "betas", [0.9]), (Adam, "betas", [-0.1, 0.5]), (Adam, "betas", [0.5, 1]),
    (Adam, "t", True), (Adam, "t", 0.5), (Adam, "t", -1),
])
def test_invalid_settings_fail_on_both_load_and_save(kind, field, invalid):
    opt = kind([Tensor(1)])
    before = opt.state_dict()
    with pytest.raises(ValueError, match=field):
        opt.load_state_dict({**before, field: invalid})
    assert opt.state_dict() == before
    setattr(opt, field, invalid)
    with pytest.raises(ValueError, match=field):
        opt.state_dict()


@pytest.mark.parametrize("kind, buffer", [(SGD, "velocities"), (Adam, "m"), (Adam, "v")])
def test_invalid_buffer_cannot_partially_restore(kind, buffer):
    params = [Tensor(1), Tensor([2, 3])]
    opt = kind(params)
    before = opt.state_dict()
    state = kind(params, lr=0.4).state_dict()
    state[buffer][0]["data"][0] = 9
    for invalid in ([], [{"shape": [1, 2], "data": [0, 1]}],
                    [{"shape": [2], "data": [0, math.nan]}]):
        state[buffer][1:] = invalid
        with pytest.raises(ValueError, match=buffer):
            opt.load_state_dict(state)
        assert opt.state_dict() == before


def test_adam_rejects_incompatible_state_and_negative_second_moment():
    opt = Adam([Tensor(0)])
    before = opt.state_dict()
    for invalid in ({"type": "SGD"}, {"extra": 1}, {"v": [{"shape": [], "data": [-1]}]}):
        with pytest.raises(ValueError):
            opt.load_state_dict({**before, "lr": 0.5, **invalid})
        assert opt.state_dict() == before
    opt.v[id(opt.params[0])].storage[0] = -1
    with pytest.raises(ValueError, match="second moment"):
        opt.state_dict()


@pytest.mark.parametrize("kind, expected", [(SGD, [9, 2.9, 3.8]), (Adam, [9, 2.9, 3.9])])
def test_contiguous_views_respect_parameter_and_gradient_offsets(kind, expected):
    base = Tensor([9, 3, 4])
    p = base[1:].detach()
    p.requires_grad = True
    opt = kind([p], lr=0.1)
    opt.load_state_dict(opt.state_dict())
    p.grad = Tensor([8, 7, 1, 2])[2:]
    opt.step()
    assert base.to_list() == pytest.approx(expected)


@pytest.mark.parametrize("kind, options", [(SGD, {"momentum": 0.7}), (Adam, {})])
def test_strided_updates_match_dense_run_through_resume(kind, options):
    base = Tensor([[9, 1, 4], [9, 2, 5], [9, 3, 6]])
    view = base[:, 1:].transpose(0, 1).detach()
    dense = Tensor(view.to_list())
    opt = kind([view], lr=0.1, **options)
    reference = kind([dense], lr=0.1, **options)
    for step in range(3):
        if step == 1:
            state = opt.state_dict()
            opt = kind([view])
            opt.load_state_dict(state)
        view.grad = Tensor([[1, 2, -3], [step, -4, 5]])[:, ::-1]
        dense.grad = Tensor(view.grad.to_list())
        opt.step()
        reference.step()
        assert base[:, 0].to_list() == [9, 9, 9]
        assert view.to_list() == dense.to_list()
        assert opt.state_dict() == reference.state_dict()
