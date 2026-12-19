"""Classify Iris flowers from four measurements. Run with python -m examples.iris."""

import csv
from pathlib import Path
import random

import milligrad as mg


def load_iris():
    """Read the bundled UCI data. See data/README.md for attribution."""
    species = ("Iris-setosa", "Iris-versicolor", "Iris-virginica")
    features, labels = [], []
    path = Path(__file__).parent / "data" / "iris.csv"
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file)
        next(rows)  # Column names
        for *measurements, name in rows:
            features.append([float(v) for v in measurements])
            labels.append(species.index(name))
    return mg.TensorDataset(mg.Tensor(features), mg.Tensor(labels))


def make_model(train):
    # Fit the per-feature scaling on the training rows alone. Both splits
    # then use these same statistics whenever they pass through the model.
    x, _ = next(iter(mg.DataLoader(train, batch_size=len(train))))
    mean = x.mean(axis=0)
    std = ((x - mean) ** 2).mean(axis=0) ** 0.5

    def standardize(x):
        return (x - mean) / std

    return mg.Sequential(standardize, mg.Linear(4, 8), mg.Tanh(), mg.Linear(8, 3))


def main():
    random.seed(42)
    train, valid = mg.random_split(load_iris(), [120, 30], seed=42)
    batches = mg.DataLoader(train, batch_size=16, shuffle=True, seed=42)
    validation = mg.DataLoader(valid, batch_size=16)
    model = make_model(train)
    optimizer = mg.AdamW(model.parameters(), lr=0.04, weight_decay=0.01)
    epochs = 6
    # Warm up over the first epoch, then anneal over the remaining five.
    scheduler = mg.CosineAnnealingLR(
        optimizer, warmup_steps=len(batches), T_max=(epochs - 1) * len(batches), eta_min=0.004
    )
    criterion = mg.CrossEntropyLoss()

    print(f"Iris with {len(train)} training flowers, {len(valid)} validation flowers")
    print(f"{len(batches)} shuffled training batches per epoch")
    print("Epoch   Training loss   Validation loss   Validation accuracy")
    history = mg.fit(model, batches, optimizer, criterion, epochs, val_loader=validation,
                     scheduler=scheduler, max_grad_norm=1.0)
    for row in history.epochs:
        print(f"{row['epoch']:5d}   {row['train_loss']:13.4f}   "
              f"{row['val_loss']:15.4f}   {row['val_accuracy']:19.1%}")


if __name__ == "__main__":
    main()
