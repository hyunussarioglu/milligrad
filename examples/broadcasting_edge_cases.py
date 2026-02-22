"""
Examples of edge-case broadcasting in Milligrad Tensors.
"""
from milligrad import Tensor

def demo_broadcasting_edge_cases():
    print("== Broadcasting Edge Cases ==")
    # Same shapes
    a = Tensor([[1, 2, 3]])
    b = Tensor([[4, 5, 6]])
    print("Same shape, a + b:", (a + b).to_list())

    # Dimension mismatch with leading 1s
    a = Tensor([[1, 2, 3]])           # (1, 3)
    b = Tensor([[4], [5], [6]])       # (3, 1)
    print("(1, 3) + (3, 1):", (a + b).to_list())

    # Scalar broadcasting
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5]])
    print("(2, 2) + (1, 1) (scalar):", (a + b).to_list())

    # Trailing 1s
    a = Tensor([1, 2, 3])             # (3,)
    b = Tensor([[10], [20], [30]])    # (3, 1)
    print("(3,) + (3, 1):", (a + b).to_list())

    # Zero-size tensors
    try:
        a = Tensor([], (0, 3))
        b = Tensor([1, 2, 3])
        print("Zero-size: (0,3) + (3,):", (a + b).to_list())
    except Exception as e:
        print("Correctly caught zero-size broadcasting error:", e)

    # Incompatible shapes (should raise ValueError)
    try:
        a = Tensor([1, 2])   # (2,)
        b = Tensor([1, 2, 3])    # (3,)
        c = a + b
        print("(2,) + (3,):", c.to_list())
    except Exception as e:
        print("Correctly caught incompatible shape error:", e)

if __name__ == "__main__":
    demo_broadcasting_edge_cases()
