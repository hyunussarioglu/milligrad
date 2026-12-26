# Debugging and training insights

These tools are part of the unreleased 0.3.0. From a [source checkout](https://github.com/hyunussarioglu/stdgrad#install-from-source),
run the [worked example](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/debug_training.py)
to inspect one batch and plot a full run.

```bash
python -m examples.debug_training
```

| Symptom | First check |
| --- | --- |
| A custom operation gives unexpected updates | [Compare derivatives against finite differences](#check-a-backward-rule). |
| Loss is NaN or infinite | [Trace the first invalid operation](#find-the-first-invalid-operation). |
| A parameter barely changes or jumps | [Read the gradient before clipping](#inspect-one-batch). |
| One layer seems to block learning | [Compare local input and output gradients](#observe-a-layer). |
| A gradient is larger than expected | [Look for repeated paths through the graph](#inspect-a-graph). |
| Training improves while validation stalls | [Compare the learning curves](#plot-a-training-run). |

## Check a backward rule

A missing path through `detach()` can change the derivative while leaving
the forward values intact. Here both functions compute the square of 2.
Only the first propagates a gradient through both factors.

```pycon
>>> import stdgrad as sg
>>> x = sg.Tensor(2.0)
>>> sg.gradcheck(lambda a: a * a, x)
True
>>> sg.gradcheck(lambda a: a * a.detach(), x, raise_on_error=False)
False

```

`sg.gradcheck(fn, inputs, *, eps=1e-6, atol=1e-5, rtol=1e-3, raise_on_error=True)`
compares **each output element** against a central difference for each
checked input element. For a coordinate `v` the step is `eps * max(1, abs(v))`.
The allowed error is `atol + rtol * abs(numerical)`. By default a mismatch
raises `RuntimeError` with the coordinates and both derivatives. Set
`raise_on_error=False` to get a boolean. Errors raised by `fn` still propagate.

Pass one tensor or a sequence of positional arguments. If any inputs have
`requires_grad=True`, only those are checked. This lets you keep integer
labels fixed. Otherwise the checker differentiates every argument.
Each argument gets its own copy. Use `contiguous()` on overlapping views.

```pycon
>>> scores = sg.Tensor([[1.0, 2.0]], requires_grad=True)
>>> sg.gradcheck(sg.CrossEntropyLoss(), (scores, sg.Tensor([1])))
True
>>> scores.grad is None
True

```

Use a small, smooth example away from corners like ReLU at zero. The
checker runs two extra forwards per input coordinate and a backward pass
per output coordinate. It restores existing gradients and Python's random
state. Use a pure function or call `model.eval()` first. Buffer updates
and other side effects of your function or hooks can persist.

## Find the first invalid operation

The square root of zero is finite, but its derivative is infinite. Check
the forward and backward passes together to see where the operation began.

```pycon
>>> x = sg.Tensor([1, 0], requires_grad=True)
>>> try:
...     with sg.detect_anomaly():
...         x.sqrt().sum().backward()
... except RuntimeError as error:
...     print(str(error).split(" (forward at")[0])
Backward Sqrt input 0 produced a non-finite value inf at index (1,) of shape (2,)
>>> sg.is_anomaly_enabled()
False

```

`sg.detect_anomaly(enabled=True)` checks forward operation results while
gradient recording is enabled, then checks gradients as each backward
rule contributes them. Reports include the operation and, for nonfinite
values, the logical tensor index and shape. Including the forward pass
also captures the calling file and line when Python makes them available.
Entering the context just for `backward()` still checks gradients.
Clear any partial gradients and rerun the forward pass after a failure.

Checks cost extra scans, so start with a single failing batch.
`sg.is_anomaly_enabled()` reports the current thread or task's setting.
Use `with sg.detect_anomaly(False):` around an intentional infinity such
as an attention mask. StdGrad's built-in causal attention already makes
this exception for the mask addition. The probabilities and backward
pass remain checked. Operations under `sg.no_grad()` skip forward checks.

## Inspect one batch

The following model sees all-zero inputs. Its weight gradient is zero
even though the bias can still learn. Inspect gradients **after backward
and before clipping, stepping or clearing them**.

```pycon
>>> model = sg.Linear(1, 1)
>>> sg.check_gradients(model)
{'w': 'missing', 'b': 'missing'}
>>> prediction = model(sg.Tensor([[0], [0]]))
>>> loss = sg.MSELoss()(prediction, sg.Tensor([[1], [1]]))
>>> loss.backward()
>>> sg.check_gradients(model)
{'w': 'zero', 'b': 'ok'}
>>> sg.gradient_stats(model)["b"].norm
2.0
>>> sg.parameter_stats(model)["w"].shape
(1, 1)

```

`sg.tensor_stats(tensor)` returns an immutable `TensorStats` snapshot.
`shape`, `count` and `nonfinite` describe all logical elements. `min`,
`max`, `mean` and `std` (population standard deviation) use finite entries
and are NaN if none exist. `norm` is the L2 norm over **all** elements,
including NaNs and infinities, and is zero for an empty tensor.

`sg.parameter_stats(model)` and `sg.gradient_stats(model)` map the first
name of each unique parameter to a snapshot. A missing gradient maps to
`None`. These functions leave the model and its gradients untouched.

`sg.check_gradients(model, *, vanishing=1e-7, exploding=1e3)` uses the same
names. It distinguishes `frozen`, `missing`, `empty`, `nonfinite` and `zero`.
Positive norms at or below `vanishing` or at or above `exploding` receive
the corresponding label. Others return `ok`. Set
`0 <= vanishing < exploding`. Choose thresholds based on typical values
for your model and loss. A single small gradient can be entirely expected.

## Observe a layer

Follow the derivative through a ReLU. The loss gives both outputs a
gradient of 1, but the negative input receives zero.

```pycon
>>> layer = sg.ReLU()
>>> def activation(module, inputs, output):
...     print("Output", output.to_list())
>>> def gradients(module, grad_inputs, grad_outputs):
...     print("From loss", grad_outputs[0].to_list())
...     print("To inputs", grad_inputs[0].to_list())
>>> x = sg.Tensor([-1, 2], requires_grad=True)
>>> with layer.register_forward_hook(activation), layer.register_backward_hook(gradients):
...     layer(x).sum().backward(retain_graph=False)
Output [0.0, 2.0]
From loss [1.0, 1.0]
To inputs [0.0, 1.0]

```

- Call `layer(...)` to run hooks. Calling `layer.forward(...)` directly
  bypasses them. Both hooks receive positional arguments only, in order.
- Forward hooks run after a successful call, even during evaluation.
  Treat the original inputs and output as read-only. Log a statistic
  instead of keeping the live graph.
- Register backward hooks before the forward pass and keep them active
  through `backward()`. They run once per connected call per pass, after
  all branches contribute. A shared layer reports each call separately.
  Tracked inputs and outputs pass through views that share their storage.
- Gradient tuples contain independent snapshots. An unused, untracked or
  non-tensor input has a `None` entry. The output tuple holds one tensor.
  Hooks receive local derivatives even if other paths feed the same leaf.
- Each registration returns a handle. Use a `with` block or call
  `handle.remove()`. Hook return values are ignored and exceptions propagate.

## Inspect a graph

Use the retained loss from the zero-input example. The graph shows both
the connection to the weight and the zero gradient that reached it.

```pycon
>>> from pathlib import Path
>>> dot = sg.to_dot(loss, names={model.w: "weight", loss: "loss"},
...                 show_stats=True, max_nodes=20)
>>> "weight" in dot and "grad_norm=0" in dot
True
>>> _ = Path("batch.dot").write_text(dot, encoding="utf-8")

```

[`to_dot`](tensors.md#to_dot) highlights NaNs and infinities in red.
Use `max_nodes` to focus on the operations nearest the loss. Export
before releasing the graph. With [Graphviz](https://graphviz.org/) installed,
render the worked example's file using the following command.

```bash
dot -Tsvg build/debug/batch.dot -o build/debug/batch.svg
```

## Plot a training run

`sg.plot_history(history, *, metric="loss")` returns a standalone SVG
string. Choose `loss`, `accuracy`, `precision`, `recall`, `f1_score` or `lr`.
A nonempty [History](training.md#fit-and-history) must contain that metric
for every epoch. The chart includes resumed epochs and a dashed validation
curve when recorded. Classification scores appear as percentages. The
learning rate is the value at the start of each epoch.

```pycon
>>> x = sg.Tensor([[-1], [0], [1]])
>>> data = sg.DataLoader(sg.TensorDataset(x, 2 * x + 1), batch_size=3)
>>> optimizer = sg.SGD(model.parameters(), lr=0.1)
>>> history = sg.fit(model, data, optimizer, sg.MSELoss(), epochs=5)
>>> _ = Path("loss.svg").write_text(sg.plot_history(history), encoding="utf-8")

```

Open the SVG directly in a browser. In the worked example the validation
inputs lie outside the training range. Early weight errors matter more
on those larger inputs. Both losses fall as the model learns the slope.

![Training loss falls from 12.07 to 0.021 and validation loss from 33.57 to 0.022 over 20 epochs.](assets/training_history.svg)
