# Learn automatic differentiation with StdGrad

Trace a loss back to its inputs, train a small model, and inspect every
operation in Python. StdGrad runs on the CPU with Python 3.10 or later
and uses only the standard library.

## Install

```bash
python -m pip install --upgrade stdgrad
python -c "import stdgrad as sg; print(sg.__version__)"
```

The examples on this page work with StdGrad 0.1.0 and later.
[Model summaries](modules.md#inspect-a-model), [seed helpers](reproducibility.md)
and [progress callbacks](training.md#report-progress) require 0.2.0 or later.
To try the [debugging tools and training charts](debugging.md) in the
unreleased 0.3.0, [install from source](https://github.com/hyunussarioglu/stdgrad#install-from-source).

## Follow a gradient

Start with a single prediction `x` and a target of 3. The loss is the
squared distance from the target. At `x = 1`, its derivative is −4.
Subtracting a quarter of the gradient moves the prediction from 1 to 2.

```pycon
>>> import stdgrad as sg
>>> x = sg.Tensor(1.0, requires_grad=True)
>>> loss = (x - 3) ** 2
>>> loss.backward()
>>> loss.item(), x.grad.item()
(4.0, -4.0)
>>> x.item() - 0.25 * x.grad.item()
2.0

```

<div id="gradient-step"></div>

Try a learning rate of 0.5 to reach the target in one step. A rate above 1
makes this particular loss larger, even though the update starts in the
right direction.

## Train a model

Now let an optimizer update both a weight and a bias. The five examples
follow `y = 2x + 1`. Each row contains one input feature. The target has
the same shape as the prediction, `(5, 1)`.

```python
import stdgrad as sg

x = sg.Tensor([[-2], [-1], [0], [1], [2]])
y = 2 * x + 1
batches = sg.DataLoader(sg.TensorDataset(x, y), batch_size=5)
model = sg.Linear(1, 1)
optimizer = sg.SGD(model.parameters(), lr=0.2)
history = sg.fit(model, batches, optimizer, sg.MSELoss(), epochs=20)
with sg.no_grad():
    prediction = model(sg.Tensor([[3]])).item()
print(round(prediction, 2))
```

The model predicts 7 for an input it never saw during training.
Pass `verbose=True` to [fit](training.md#fit-and-history) to watch the loss
change, or [follow one update](api.md#follow-one-update) without the training loop.

## Go further

- [Inspect a model](modules.md#inspect-a-model) to check parameter shapes and counts.
- [Repeat an experiment](reproducibility.md) with separate seeds for weights and data order.
- [Train a classifier in Jupyter](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/notebook_tutorial.ipynb) and restart it from a checkpoint.
- [Browse the API](api.md) for tensor operations, layers, optimizers and metrics.
