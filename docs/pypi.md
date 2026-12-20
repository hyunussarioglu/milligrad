# StdGrad

Follow a gradient from a scalar loss through a neural network, down to the
individual tensor operations that computed it. StdGrad runs on the CPU
with Python 3.10 or newer and has no required third-party dependencies.

## Installation

For a production release on PyPI, run `python -m pip install stdgrad` in a
virtual environment. If you are testing the candidate on TestPyPI, follow
the [TestPyPI installation instructions](https://github.com/hyunussarioglu/stdgrad#try-the-010-wheel).
For examples with the bundled datasets, follow the
[source checkout instructions](https://github.com/hyunussarioglu/stdgrad#installation).

## Differentiate a batch

Both rows share a bias. Its gradient is the sum of the two contributions.

```pycon
>>> import stdgrad as sg
>>> x = sg.Tensor([[1], [2]], requires_grad=True)
>>> bias = sg.Tensor(0.5, requires_grad=True)
>>> loss = ((x + bias) ** 2).sum()
>>> loss.backward()
>>> x.grad.to_list(), bias.grad.item()
([[3.0], [5.0]], 8.0)

```

## Continue learning

- [Work through a classifier in Jupyter](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/notebook_tutorial.ipynb).
- [Explore the API](https://github.com/hyunussarioglu/stdgrad/blob/main/docs/api.md) for layers, attention, optimizers and training.
- [Run the examples from a source checkout](https://github.com/hyunussarioglu/stdgrad#examples) to classify flowers, recognize handwritten digits or train a character Transformer.

The library uses the [MIT license](https://github.com/hyunussarioglu/stdgrad/blob/main/LICENSE).
The source archive also includes [Iris](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/data/README.md)
and [handwritten digit data](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/data/digits.md)
under CC BY 4.0.
