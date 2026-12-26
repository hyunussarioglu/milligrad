"""DOT export should be readable without Graphviz or a recursive traversal."""

import math
import sys

import pytest

from stdgrad import Tensor, to_dot


def test_shared_tensor_and_repeated_inputs():
    x = Tensor(2, requires_grad=True)
    square = x * x
    loss = square + x
    dot = to_dot(loss, names={x: "input", square: "square"})
    assert dot.count("input · Leaf") == 1
    assert dot.count("square · *") == 1
    assert dot.count(" -> ") == 4
    assert 'n2 -> n1 [label="1"]' in dot
    assert 'n2 -> n1 [label="2"]' in dot


def test_values_and_gradients_follow_view_order():
    x = Tensor([[1, 2], [3, 4]], requires_grad=True)
    view = x.transpose(0, 1)
    loss = (view ** 2).sum()
    assert "grad=" not in to_dot(loss)
    loss.backward()
    dot = to_dot(loss)
    assert r"Permute\nshape=(2, 2)\nvalue=[1, 3, 2, 4]\ngrad=[2, 6, 4, 8]" in dot
    assert r"Sum\nshape=()\nvalue=30\ngrad=1" in dot


def test_stable_ids_and_escaped_names():
    def build():
        x = Tensor(2, requires_grad=True)
        return to_dot(x / 3, names={x: 'α "quoted"\\N\ninput'})

    dot = build()
    assert dot == build()
    assert r'α \"quoted\"\\N\ninput' in dot
    assert r"Constant\nshape=()\nvalue=3" in dot


def test_large_tensor_shows_shape_only():
    dot = to_dot(Tensor.ones((100, 50)))
    assert "shape=(100, 50)" in dot
    assert "value=" not in dot


def test_detached_branch_stops_at_constant():
    x = Tensor(2, requires_grad=True)
    detached = (x * x).detach()
    output = Tensor(1, requires_grad=True) + detached
    dot = to_dot(output, names={x: "hidden", detached: "fixed"})
    assert "hidden" not in dot
    assert "fixed · Constant" in dot
    assert dot.count(" -> ") == 2


def test_deep_graph():
    x = Tensor(1, requires_grad=True)
    depth = sys.getrecursionlimit() + 10
    for _ in range(depth):
        x = x.relu()
    assert to_dot(x).count(" -> ") == depth


def test_stats_follow_large_strided_view_and_leave_backprop_intact():
    x = Tensor([99, 3, 0, 0, 0, 4, 88], requires_grad=True)
    view = x[-2:0:-1]
    loss = (view ** 2).sum()
    assert "grad_norm" not in to_dot(loss, show_stats=True)
    loss.backward()
    dot = to_dot(loss, names={view: "slice"}, show_stats=True)
    line = next(line for line in dot.splitlines() if "slice ·" in line)
    assert "min=0 max=4 mean=1.4" in line and "grad_norm=10" in line
    assert "value=" not in line and "grad=" not in line
    assert "mean=" not in to_dot(loss)
    loss.backward()
    assert x.grad.to_list() == [0, 12, 0, 0, 0, 16, 0]


def test_nonfinite_values_and_gradients_stand_out_even_without_previews():
    x = Tensor([math.nan, 1, math.inf, -math.inf, 5])
    dot = to_dot(x, show_stats=True)
    assert "min=1 max=5 mean=3" in dot
    assert "nonfinite=3" in dot and 'fillcolor="#fee2e2"' in dot
    y = Tensor.ones((5,))
    y.grad = Tensor([1, math.inf, 0, 0, 0])
    dot = to_dot(y, show_stats=True)
    assert "grad_norm=inf" in dot and "grad_nonfinite=1" in dot
    assert 'fillcolor="#fee2e2"' in dot
    assert "min=" not in to_dot(Tensor([math.nan]), show_stats=True)
    assert 'fillcolor="#fee2e2"' not in to_dot(Tensor([]), show_stats=True)


def test_limit_visits_nearest_nodes_first_and_marks_omitted_inputs():
    x, y = Tensor(3, requires_grad=True), Tensor(4, requires_grad=True)
    a, b = x.relu(), y.relu()
    result = a.tanh() + b.tanh()
    names = {a: "left", b: "right", x: "x", y: "y"}
    dot = to_dot(result, names=names, max_nodes=5)
    assert dot.count(r"\nshape=") == 5
    assert dot.count(" -> ") == 4
    assert "left ·" in dot and "right ·" in dot and "Leaf" not in dot
    assert dot.count("inputs omitted=1") == 2
    smaller = to_dot(result, names=names, max_nodes=4)
    assert "left ·" in smaller and "right ·" not in smaller


def test_limit_preserves_each_use_of_visible_tensors_and_skips_hidden_values(monkeypatch):
    x, y = Tensor(3, requires_grad=True), Tensor(4, requires_grad=True)
    result = (y * x) + x

    def forbid_scan():
        pytest.fail("should not scan an omitted tensor")

    monkeypatch.setattr(y, "_values", forbid_scan)
    dot = to_dot(result, max_nodes=3, show_stats=True)
    assert "inputs omitted=1" in dot
    assert 'n2 -> n1 [label="2"]' in dot and 'n2 -> n0 [label="2"]' in dot
    square = x * x
    single = to_dot(square, max_nodes=1)
    assert "inputs omitted=2" in single and " -> " not in single
    complete = to_dot(square, max_nodes=2)
    assert "omitted" not in complete and complete.count(" -> ") == 2


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_limit_must_be_a_positive_integer(limit):
    with pytest.raises(ValueError, match="max_nodes"):
        to_dot(Tensor(1), max_nodes=limit)


def test_stats_require_explicit_boolean():
    with pytest.raises(TypeError, match="show_stats"):
        to_dot(Tensor(1), show_stats=1)
