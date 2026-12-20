# Reproducible experiments

StdGrad uses Python's `random` module for tensor factories, parameter
initialization and dropout. A shuffled loader and a dataset split each
have their own generator. Seeding them separately keeps the data order
stable even when you change the size of a layer.

## Set a seed

Call `manual_seed(seed: int) -> None` **before** you build a model.
It sets the process-wide Python random state. The same sequence of
operations on the same Python version will produce the same draws.

```pycon
>>> import stdgrad as sg
>>> sg.manual_seed(42)
>>> original = sg.Linear(2, 3)
>>> sg.manual_seed(42)
>>> repeat = sg.Linear(2, 3)
>>> original.state_dict() == repeat.state_dict()
True

```

## Isolate an experiment

Use `with sg.seeded(seed):` in a notebook or test to restore the previous
random state on exit, even if the block raises an exception. Both helpers
accept integers, including zero and negative seeds. Booleans are rejected.
The generator is process-wide, so other threads or tasks can consume
draws while the block is active.

```pycon
>>> def experiment():
...     with sg.seeded(7):
...         x = sg.Tensor([[0], [1], [2], [3], [4], [5]])
...         data = sg.TensorDataset(x, x * 2)
...         train, valid = sg.random_split(data, [4, 2], seed=11)
...         batches = sg.DataLoader(train, batch_size=2, shuffle=True, seed=13)
...         model = sg.Sequential(sg.Linear(1, 4), sg.Dropout(0.2), sg.Linear(4, 1))
...         optimizer = sg.SGD(model.parameters(), lr=0.01)
...         history = sg.fit(model, batches, optimizer, sg.MSELoss(), epochs=3,
...                          val_loader=sg.DataLoader(valid, batch_size=2))
...         return history.epochs, model.state_dict()
>>> experiment() == experiment()
True

```

A seed starts a new run. To continue a partially trained model, restore
a [checkpoint](training.md#checkpoints) with the original data and loader
settings. Reseeding after restoring would change the next dropout mask.
