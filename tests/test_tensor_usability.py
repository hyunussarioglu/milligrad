"""Tensors should be inspectable and explain mistakes in terms of logical shapes."""

import pytest

from stdgrad import Tensor


def test_numeric_sequences_match_annotated_tensor_inputs():
    x = Tensor([range(3), range(3, 6)])
    assert x.shape == (2, 3)
    assert (x + range(3)).to_list() == [[0, 2, 4], [3, 5, 7]]


def test_repr_preserves_logical_order_and_autograd_state():
    x = Tensor([[1, 2], [3, 4]], requires_grad=True)
    y = x[:, ::-1]
    assert repr(y) == (
        "Tensor([[2.0, 1.0], [4.0, 3.0]], shape=(2, 2), requires_grad=True, op='Slice')"
    )
    assert repr(Tensor(0)) == "Tensor(0.0, shape=(), requires_grad=False)"
    assert x.grad is y.grad is None
    y.sum().backward()
    assert x.grad.to_list() == [[1, 1], [1, 1]]


def test_repr_samples_both_ends_of_a_large_noncontiguous_view():
    x = Tensor(list(range(30)), (5, 6))[1:4, 5:1:-1].transpose(0, 1)
    assert repr(x) == (
        "Tensor([11.0, 17.0, 23.0, ..., 8.0, 14.0, 20.0], "
        "shape=(4, 3), requires_grad=False)"
    )


def test_repr_bounds_work_on_repeated_empty_and_deep_views(monkeypatch):
    def forbid_full_copy(self):
        pytest.fail("A preview should not materialize this view")

    monkeypatch.setattr(Tensor, "to_list", forbid_full_copy)
    repeated = Tensor([7], (10**12,), strides=(0,))
    empty = Tensor([], (10**12, 0))
    deep = Tensor([2], (1,) * 2000)
    assert "7.0, ..., 7.0" in repr(repeated)
    assert "Tensor([], shape=(1000000000000, 0)" in repr(empty)
    assert "shape=(1, 1, 1, ..., 1, 1, 1)" in repr(deep)
    assert all(len(repr(x)) < 120 for x in (repeated, empty, deep))


@pytest.mark.parametrize("method", ["sum", "mean", "min", "max", "argmax", "softmax"])
def test_dim_alias_matches_axis_and_positional_calls(method):
    x = Tensor([[1, 2, 4], [0, 2, 3]])
    operation = getattr(x, method)
    assert operation(dim=0).to_list() == operation(axis=0).to_list() == operation(0).to_list()
    with pytest.raises(TypeError, match="axis or dim"):
        operation(axis=-1, dim=0)
    with pytest.raises(TypeError, match="axis or dim"):
        operation(0, dim=0)


@pytest.mark.parametrize("method", ["sum", "mean", "min", "max"])
def test_dim_alias_preserves_multi_axis_gradients(method):
    x = Tensor(list(range(12)), (2, 3, 2), requires_grad=True)
    operation = getattr(x, method)
    y = operation(dim=(0, -1), keepdim=True)
    assert y.shape == (1, 3, 1)
    y.sum().backward()
    dx = x.grad.to_list()
    x.grad = None
    reference = operation((0, -1), True)
    reference.sum().backward()
    assert y.to_list() == reference.to_list()
    assert x.grad.to_list() == dx


def test_scalar_operations_explain_how_to_handle_multiple_elements():
    x = Tensor([1, 2], requires_grad=True)
    with pytest.raises(ValueError, match=r"item\(\).*shape \(2,\).*to_list\(\)"):
        x.item()
    with pytest.raises(RuntimeError, match=r"backward\(\).*shape \(2,\).*sum\(\).*mean\(\)"):
        x.backward()
    assert x.grad is None


def test_broadcast_error_shows_original_shapes_before_alignment():
    with pytest.raises(ValueError, match=r"broadcast \(2, 3\) and \(4,\).*Axis -1.*3 and 4.*one must be 1"):
        Tensor.ones((2, 3)) + Tensor.ones((4,))


def test_matmul_errors_distinguish_scalar_inner_and_batch_dimensions():
    with pytest.raises(ValueError, match=r"Use \* for scalar"):
        Tensor(3) @ Tensor([1, 2])
    with pytest.raises(ValueError, match=r"\(2, 3\) and \(4,\).*inner dimensions.*3 and 4"):
        Tensor.ones((2, 3)) @ Tensor.ones((4,))
    with pytest.raises(ValueError, match=r"batch dimensions.*\(3, 2, 1\).*\(2, 1, 4\).*broadcast"):
        Tensor.ones((3, 2, 1)) @ Tensor.ones((2, 1, 4))


def test_shape_errors_explain_bad_counts_and_ragged_inputs():
    with pytest.raises(ValueError, match=r"2 values.*\(2, 2\).*4 values"):
        Tensor([1, 2], (2, 2))
    with pytest.raises(ValueError, match=r"item 1.*\(1,\).*expected \(2,\)"):
        Tensor([[1, 2], [3]])
    with pytest.raises(ValueError, match=r"Item 1.*\(1,\).*expected \(2,\)"):
        Tensor.stack([Tensor([1, 2]), Tensor([3])])
    with pytest.raises(ValueError, match=r"reshape \(3, 2\).*6 elements.*\(2, 2\).*4 elements"):
        Tensor.ones((2, 3)).transpose(0, 1).reshape((2, 2))
    assert Tensor([1, 2]).reshape(iter([1, 2])).to_list() == [[1, 2]]
