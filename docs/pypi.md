# StdGrad

Follow a gradient from a scalar loss through a neural network, down to the
individual tensor operations that computed it. StdGrad runs on the CPU
with Python 3.10 or newer and has no required third-party dependencies.

## Installation

```bash
python -m pip install --upgrade stdgrad
```

Version 0.2.0 adds [model summaries](https://hyunussarioglu.github.io/stdgrad/modules/#inspect-a-model),
seed helpers, progress callbacks and type hints for editors. Checkpoints
from 0.1.0 work without conversion.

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

## Track training progress

Train a linear layer on five examples of `y = 2x + 1`. Set a seed for
initialization and use a callback to print the first and last losses.

```pycon
>>> import stdgrad as sg
>>> x = sg.Tensor([[-2], [-1], [0], [1], [2]])
>>> batches = sg.DataLoader(sg.TensorDataset(x, 2 * x + 1), batch_size=5)
>>> with sg.seeded(7):
...     model = sg.Linear(1, 1)
>>> optimizer = sg.SGD(model.parameters(), lr=0.2)
>>> def report(row):
...     if row["epoch"] in (1, 20):
...         print(f"Epoch {row['epoch']}, loss {row['train_loss']:.4f}")
>>> history = sg.fit(model, batches, optimizer, sg.MSELoss(), epochs=20,
...                  on_epoch_end=report)
Epoch 1, loss 12.0670
Epoch 20, loss 0.0000

```

Try `print(model.summary())` to inspect the learned weight and bias shapes.

## Continue learning

- [Work through a classifier in Jupyter](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/notebook_tutorial.ipynb).
- [Explore the API](https://hyunussarioglu.github.io/stdgrad/api/) for layers, attention, optimizers and training.
- [Run the examples from a source checkout](https://github.com/hyunussarioglu/stdgrad#examples) to classify flowers, recognize handwritten digits or train a character Transformer.

The library uses the [MIT license](https://github.com/hyunussarioglu/stdgrad/blob/main/LICENSE).
The source archive also includes [Iris](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/data/README.md)
and [handwritten digit data](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/data/digits.md)
under CC BY 4.0.
