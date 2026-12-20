"""Classify Iris flowers from four measurements. Run with python -m examples.iris."""

import csv
from pathlib import Path

import stdgrad as sg


def load_iris() -> sg.TensorDataset:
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
    return sg.TensorDataset(sg.Tensor(features), sg.Tensor(labels))


def make_model(train: sg.Dataset[tuple[sg.Tensor, ...]]) -> sg.Sequential:
    # Fit the per-feature scaling on the training rows alone. Both splits
    # then use these same statistics whenever they pass through the model.
    x, _ = next(iter(sg.DataLoader(train, batch_size=len(train))))
    mean = x.mean(axis=0)
    std = ((x - mean) ** 2).mean(axis=0) ** 0.5

    def standardize(x: sg.Tensor) -> sg.Tensor:
        return (x - mean) / std

    return sg.Sequential(standardize, sg.Linear(4, 8), sg.Tanh(), sg.Linear(8, 3))


def main() -> None:
    sg.manual_seed(42)
    train, valid = sg.random_split(load_iris(), [120, 30], seed=42)
    batches = sg.DataLoader(train, batch_size=16, shuffle=True, seed=42)
    validation = sg.DataLoader(valid, batch_size=16)
    model = make_model(train)
    optimizer = sg.AdamW(model.parameters(), lr=0.04, weight_decay=0.01)
    epochs = 6
    # Warm up over the first epoch, then anneal over the remaining five.
    scheduler = sg.CosineAnnealingLR(
        optimizer, warmup_steps=len(batches), T_max=(epochs - 1) * len(batches), eta_min=0.004
    )
    criterion = sg.CrossEntropyLoss()

    print(f"Iris with {len(train)} training flowers, {len(valid)} validation flowers")
    print(f"{len(batches)} shuffled training batches per epoch")
    print("Epoch   Training loss   Validation loss   Validation accuracy")
    history = sg.fit(model, batches, optimizer, criterion, epochs, val_loader=validation,
                     scheduler=scheduler, max_grad_norm=1.0)
    for row in history.epochs:
        print(f"{row['epoch']:5d}   {row['train_loss']:13.4f}   "
              f"{row['val_loss']:15.4f}   {row['val_accuracy']:19.1%}")


if __name__ == "__main__":
    main()
