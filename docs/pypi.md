# Milligrad

Follow a gradient from a scalar loss through a neural network, down to the
individual tensor operations that computed it. Milligrad runs on the CPU
with Python 3.10 or newer and has no required third-party dependencies.

The distribution and Python import use the same name. To install the
library from a source checkout, run `python -m pip install .` in the
repository root.

## Differentiate a batch

Both rows share a bias. Its gradient is the sum of the two contributions.

```pycon
>>> import milligrad as mg
>>> x = mg.Tensor([[1], [2]], requires_grad=True)
>>> bias = mg.Tensor(0.5, requires_grad=True)
>>> loss = ((x + bias) ** 2).sum()
>>> loss.backward()
>>> x.grad.to_list(), bias.grad.item()
([[3.0], [5.0]], 8.0)

```

## Continue learning

- [Work through a classifier in Jupyter](https://github.com/hyunussarioglu/milligrad/blob/main/examples/notebook_tutorial.ipynb).
- [Explore the API](https://github.com/hyunussarioglu/milligrad/blob/main/docs/api.md) for layers, attention, optimizers and training.
- [Run the examples from a source checkout](https://github.com/hyunussarioglu/milligrad#examples) to classify flowers, recognize handwritten digits or train a character Transformer.

The library uses the [MIT license](https://github.com/hyunussarioglu/milligrad/blob/main/LICENSE).
The source archive also includes [Iris](https://github.com/hyunussarioglu/milligrad/blob/main/examples/data/README.md)
and [handwritten digit data](https://github.com/hyunussarioglu/milligrad/blob/main/examples/data/digits.md)
under CC BY 4.0.
