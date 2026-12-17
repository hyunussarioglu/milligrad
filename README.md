# Milligrad

A **tensor-based autograd engine** with full support for **n-dimensional arrays**, **batched operations**, and **advanced neural network features**. Milligrad extends [Micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy with tensor operations, broadcasting, slicing, and multiple optimizers, while maintaining an educational, readable codebase.

## Features

- **Scalar-free Tensors**: N-dimensional tensor support from the ground up (unlike Micrograd's scalar-only design)
- **Broadcasting**: Automatic shape broadcasting following NumPy conventions
- **Tensor Slicing**: Efficient slicing with proper gradient propagation
- **Advanced Operations**: Matrix multiplication, reshaping, permutations, reductions (sum, max, mean)
- **Contiguity Handling**: Safe reshape with automatic contiguous copies for non-contiguous tensors
- **Gradient Control**: `requires_grad` flag for selective gradient computation (like PyTorch)
- **Activation Functions**: ReLU, Tanh, Sigmoid
- **Loss Functions**: MSE Loss and Cross-Entropy Loss with numerical stability
- **Optimizers**: SGD with momentum and Adam optimizer
- **Neural Network Modules**: Linear layers, Sequential containers, activation layers
- **Educational Design**: Clean, well-commented code optimized for learning

## Architecture

Milligrad is inspired by the design principles from:
- [Micrograd](https://github.com/karpathy/micrograd) - Andrej Karpathy's minimal autograd engine
- [PyTorch Internals](http://blog.ezyang.com/2019/05/pytorch-internals/) - Edward Z. Yang's deep dive into tensor implementation

```
milligrad/
├── __init__.py        # Package initialization and exports
├── engine.py          # Core Tensor class with autograd and utilities
├── nn.py              # Neural network modules
├── optim.py           # Optimizers (SGD, Adam)
└── losses.py          # Loss functions
examples/
├── basic_usage.py     # Basic usage examples
├── broadcasting_edge_cases.py # Broadcasting demonstrations
└── notebook_tutorial.ipynb    # Interactive tutorial notebook
tests/
└── test_milligrad.py  # Comprehensive test suite
demo.py                # PyTorch comparison script
README.md              # Examples documentation
```

## Installation

```bash
git clone https://github.com/hyunussarioglu/milligrad.git
cd milligrad
pip install -e .
```

## Quick Start

### Basic Tensor Operations

```python
from milligrad.engine import Tensor

# Create tensors (set requires_grad=True to track gradients)
a = Tensor([[1.0, 2.0], [3.0, 4.0]])
a.requires_grad = True
b = Tensor([[5.0, 6.0], [7.0, 8.0]])

# Perform operations
c = a + b
loss = (c ** 2).sum()

# Backpropagation
loss.backward()
print(a.grad)  # Gradient of loss w.r.t. a
```

### Building a Neural Network

```python
from milligrad.engine import Tensor
from milligrad.nn import Sequential, Linear, Tanh
from milligrad.optim import Adam
from milligrad.losses import CrossEntropyLoss

# Define x and y here

# Define model
model = Sequential(
    Linear(10, 64),
    Tanh(),
    Linear(64, 32),
    Tanh(),
    Linear(32, 2)
)

# Create optimizer and loss
optimizer = Adam(model.parameters(), lr=0.001)
criterion = CrossEntropyLoss()

# Training loop
for epoch in range(100):
    # Forward pass
    output = model(x)
    loss = criterion(output, y)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
```

## Key Differences from Micrograd

| Feature | Micrograd | Milligrad |
|---------|-----------|-----------|
| **Tensor Type** | Scalars only | N-dimensional tensors |
| **Broadcasting** | Not supported | Full NumPy-style broadcasting |
| **Slicing** | Not supported | Efficient strided slicing |
| **Matrix Ops** | Manual via loops | Native `@` operator with matmul |
| **Reductions** | Manual via loops | Built-in sum, max, mean |
| **Gradient Control** | All values tracked | Selective via `requires_grad` flag |
| **Contiguity** | N/A (scalar) | Safe reshape with contiguous copies |
| **Optimizers** | Not included | SGD (with momentum) and Adam |
| **Loss Functions** | Not included | MSE, CrossEntropy (numerically stable) |
| **Gradient Storage** | Implicit | Explicit strided layout |

## How It Works

### 1. Storage and Strides

Tensors use a **contiguous storage** model with **stride-based indexing**, similar to PyTorch:

```python
# 2x3 tensor with standard row-major layout
t = Tensor([[1, 2, 3], [4, 5, 6]])
# storage: [1, 2, 3, 4, 5, 6]
# shape: (2, 3)
# strides: (3, 1)
```

When you supply a shape for dense data, the element counts must match.
For example, `Tensor([1, 2, 3], (2,))` raises `ValueError`. A slice can use a
subset of its parent's storage, including elements in reverse order.

### 2. Broadcasting

Automatic broadcasting follows NumPy conventions:

```python
a = Tensor([[1, 2, 3]])           # shape (1, 3)
b = Tensor([[1], [2], [3]])       # shape (3, 1)
c = a + b                          # broadcasts to shape (3, 3)
```

### 3. Backpropagation

Uses topological sorting for correct gradient computation. Only tensors with `requires_grad=True` will have their gradients computed:

```python
a = Tensor([[1.0, 2.0]])
a.requires_grad = True  # Opt in to gradient tracking
b = Tensor([[3.0, 4.0]])
b.requires_grad = True

# Build computation graph
c = a + b
d = c * a
loss = d.sum()

# Backpropagate
loss.backward()  # Computes gradients for a, b, c, d
print(a.grad)    # Gradient of loss w.r.t. a
```

When several elements tie for the maximum, `Tensor.max()` divides the
incoming gradient equally among them within each reduction group. For
example, the gradient of `max([4, 4, 1])` is `[0.5, 0.5, 0.0]`.

### 4. Gradient Unbroadcasting

Adding a row of shape `(1, 2)` to a column of shape `(3, 1)` uses each
row element three times and each column element twice. The backward pass
sums those contributions into each input's original shape.

```pycon
>>> from milligrad import Tensor
>>> a = Tensor([[1, 2]], requires_grad=True)
>>> b = Tensor([[1], [2], [3]], requires_grad=True)
>>> c = a + b
>>> c.shape
(3, 2)
>>> c.sum().backward()
>>> a.grad.to_list()
[[3.0, 3.0]]
>>> b.grad.to_list()
[[2.0], [2.0], [2.0]]

```

## Performance Notes

Milligrad prioritizes **educational clarity** over performance:
- Uses Python loops instead of vectorized operations
- All operations iterate over tensor elements
- Ideal for learning, not production

For production use, use [PyTorch](https://pytorch.org/).

## Testing

From the repository root, install pytest and run the suite.

```bash
python -m pip install pytest
python -m pytest tests/
```

The [gradient checks](tests/test_gradcheck.py) compare `backward()` with
central differences. They perturb each input element by a small amount
in both directions and estimate the derivative from the change in loss.
This works for smooth functions. At a tie, the [max tests](tests/test_max.py)
check the chosen gradient rule directly.

```bash
python -m pytest tests/test_gradcheck.py -q
```

PyTorch is optional. Install it with `python -m pip install torch` to run
the PyTorch comparison test and the demo below.

## Demo: Milligrad vs PyTorch

Compare Milligrad's training dynamics with PyTorch on identical architectures:

```bash
python demo.py
```

Output:
```
--- Milligrad vs PyTorch Comparison ---
Step  | Milligrad Loss    | PyTorch Loss      | Diff
---------------------------------------------------
0     | 0.68931234        | 0.68931234        | 0.00000000
1     | 0.67432123        | 0.67432145        | 0.00000022
...
```

## Examples

The `examples/` directory contains runnable scripts and tutorials:

- **`basic_usage.py`** - Essential operations: tensors, neural networks, training loops
- **`broadcasting_edge_cases.py`** - Broadcasting behavior and error cases
- **`notebook_tutorial.ipynb`** - Interactive Jupyter notebook tutorial

Run any example with:
```bash
python examples/basic_usage.py
```

## References

- **Micrograd**: [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd)
  - Andrej Karpathy's minimal autograd engine for educational purposes
  
- **PyTorch Internals**: [blog.ezyang.com/2019/05/pytorch-internals/](http://blog.ezyang.com/2019/05/pytorch-internals/)
  - Edward Z. Yang's comprehensive guide to PyTorch's tensor implementation and autograd design
  
- **NumPy Broadcasting**: [numpy.org/doc/stable/user/basics.broadcasting.html](https://numpy.org/doc/stable/user/basics.broadcasting.html)
  - Official NumPy documentation on broadcasting semantics

## Educational Resources

### Understanding the Code

1. **Start with `engine.py`**: Learn about strides, broadcasting, and the Tensor class
2. **Study the backward passes**: Each operation has a `_backward` function showing the gradient computation
3. **Explore `nn.py`**: See how neural network modules compose tensors
4. **Examine `optim.py`**: Learn how gradient updates work
5. **Review `losses.py`**: Understand loss functions and numerical stability

### Building Intuition

- **Strides**: Think of them as "steps" to move between adjacent elements along each dimension
- **Broadcasting**: Prepend dimensions of size 1 to smaller shapes, then expand to match
- **Backward Pass**: Every forward operation has a corresponding gradient rule (chain rule)
- **Topological Sort**: Ensures gradients flow in the correct order during backpropagation

## License

MIT License - feel free to use for educational purposes.
