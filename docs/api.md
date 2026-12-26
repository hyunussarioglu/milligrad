# StdGrad API

[Getting started](index.md) · [Tutorial notebook](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/notebook_tutorial.ipynb) · [Changelog](https://github.com/hyunussarioglu/stdgrad/blob/main/CHANGELOG.md)

Use `import stdgrad as sg`. All the names below are available directly on
`sg`. Follow the topic links for signatures, shapes, return values and examples.

This reference tracks the main branch. Run `print(sg.__version__)` to
check your installed version. The [installation guide](index.md#install)
lists version requirements. The [debugging guide](debugging.md) covers
the additions in the unreleased 0.3.0.

| Topic | Public names |
| --- | --- |
| [Tensor operations](tensors.md#tensor) | `Tensor` |
| [Gradient recording](tensors.md#no_grad) | `no_grad`, `is_grad_enabled` |
| [Reproducible experiments](reproducibility.md) | `manual_seed`, `seeded` |
| [Graph inspection](tensors.md#to_dot) | `to_dot` |
| [Numerical derivatives](debugging.md#check-a-backward-rule) | `gradcheck` |
| [Anomaly detection](debugging.md#find-the-first-invalid-operation) | `detect_anomaly`, `is_anomaly_enabled` |
| [Parameters and gradients](debugging.md#inspect-one-batch) | `TensorStats`, `tensor_stats`, `parameter_stats`, `gradient_stats`, `check_gradients` |
| [Model composition and state](modules.md#module-and-sequential) | `Module`, `Sequential` |
| [Dense layers and activations](modules.md#linear-and-activations) | `Linear`, `ReLU`, `Tanh`, `Sigmoid`, `Softmax` |
| [Embeddings and regularization](modules.md#embedding-normalization-and-dropout) | `Embedding`, `LayerNorm`, `Dropout` |
| [Images](modules.md#images) | `Conv2d`, `MaxPool2d`, `AvgPool2d`, `BatchNorm2d`, `Flatten` |
| [Attention and Transformers](modules.md#attention-and-transformers) | `scaled_dot_product_attention`, `MultiHeadAttention`, `TransformerEncoderBlock` |
| [Losses](modules.md#losses) | `MSELoss`, `CrossEntropyLoss` |
| [Datasets and batches](training.md#datasets-and-loaders) | `Dataset`, `TensorDataset`, `Subset`, `random_split`, `DataLoader` |
| [Optimizers](optimization.md#optimizers) | `Optimizer`, `SGD`, `Adam`, `AdamW` |
| [Gradient clipping](optimization.md#gradient-clipping) | `clip_grad_norm_`, `clip_grad_value_` |
| [Learning rate schedules](optimization.md#learning-rate-schedulers) | `LRScheduler`, `StepLR`, `CosineAnnealingLR`, `LinearWarmup` |
| [One epoch](training.md#train_epoch-and-evaluate) | `train_epoch`, `evaluate` |
| [Training runs and early stopping](training.md#fit-and-history) | `fit`, `History` |
| [Learning curves](debugging.md#plot-a-training-run) | `plot_history` |
| [Classification metrics](training.md#classification-metrics) | `ClassificationMetrics`, `accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix` |
| [Saving and resuming](training.md#checkpoints) | `save_checkpoint`, `load_checkpoint` |

## Follow one update

Predict the sum of two input features. A batch of three rows has shape
`(3, 2)`. The single output per row keeps its last dimension, so the target
shape must be `(3, 1)` for mean squared error.

```pycon
>>> import stdgrad as sg
>>> sg.manual_seed(42)
>>> x = sg.Tensor([[1, 0], [0, 1], [1, 1]])
>>> y = sg.Tensor([[1], [1], [2]])
>>> model = sg.Linear(2, 1)
>>> opt = sg.SGD(model.parameters(), lr=0.1)
>>> mse = sg.MSELoss()
>>> opt.zero_grad()
>>> loss = mse(model(x), y)
>>> loss.backward(retain_graph=False)
>>> model.w.grad.shape
(2, 1)
>>> opt.step()
>>> with sg.no_grad():
...     improved = mse(model(x), y).item() < loss.item()
>>> improved
True

```

To repeat this update across a dataset, use [`train_epoch`](training.md#train_epoch-and-evaluate).
To monitor a validation split and save the best model, use [`fit`](training.md#fit-and-history).
