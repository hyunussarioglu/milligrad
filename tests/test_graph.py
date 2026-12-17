"""DOT export should be readable without Graphviz or a recursive traversal."""

import sys

from milligrad import Tensor, to_dot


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
