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


@mg.no_grad()
def evaluate(model, loader):
    """Return the mean cross entropy and the fraction of correct predictions."""
    model.eval()
    loss_sum = 0.0
    correct = count = 0
    for x, y in loader:
        logits = model(x)
        # The final batch can be smaller, so give each flower equal weight.
        loss_sum += mg.CrossEntropyLoss()(logits, y).item() * y.size
        predictions = logits.argmax(axis=-1).to_list()
        correct += sum(pred == label for pred, label in zip(predictions, y.to_list()))
        count += y.size
    return loss_sum / count, correct / count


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
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in batches:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward(retain_graph=False)
            mg.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * y.size
        val_loss, accuracy = evaluate(model, validation)
        print(f"{epoch:5d}   {total_loss / len(train):13.4f}   {val_loss:15.4f}   {accuracy:19.1%}")


if __name__ == "__main__":
    main()
