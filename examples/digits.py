"""Recognize handwritten digits offline. Run with python -m examples.digits."""

import csv
from pathlib import Path
import random

import milligrad as mg


def load_digits(split):
    """Read a UCI split as single-channel images. See data/digits.md for attribution."""
    images, labels = [], []
    path = Path(__file__).parent / "data" / f"digits_{split}.csv"
    with path.open(encoding="ascii", newline="") as file:
        for *pixels, label in csv.reader(file):
            images.append([int(value) / 16 for value in pixels])
            labels.append(int(label))
    return mg.TensorDataset(mg.Tensor(images, (len(images), 1, 8, 8)), mg.Tensor(labels))


def make_model():
    return mg.Sequential(
        # Padding keeps each of the six feature maps at 8x8.
        mg.Conv2d(1, 6, kernel_size=3, padding=1, bias=False),
        mg.BatchNorm2d(6),
        mg.ReLU(),
        mg.MaxPool2d(2),  # Each map shrinks to 4x4.
        mg.Flatten(),
        mg.Linear(6 * 4 * 4, 10),
    )


@mg.no_grad()
def accuracy(model, batches):
    model.eval()  # Use the channel statistics learned during training.
    correct = count = 0
    for images, labels in batches:
        predicted = model(images).argmax(axis=1).to_list()
        correct += sum(p == y for p, y in zip(predicted, labels.to_list()))
        count += labels.size
    return correct / count


def main():
    random.seed(42)
    train = load_digits("train")
    batches = mg.DataLoader(train, batch_size=16, shuffle=True, seed=42)
    model = make_model()
    optimizer = mg.Adam(model.parameters(), lr=0.02)
    criterion = mg.CrossEntropyLoss()

    print(f"Training on {len(train)} handwritten digits")
    model.train()
    for epoch in range(1, 6):
        total = 0.0
        for images, labels in batches:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward(retain_graph=False)
            optimizer.step()
            total += loss.item() * labels.size
        print(f"Epoch {epoch}   Training loss {total / len(train):.4f}")

    # UCI collected the test digits from a separate group of writers.
    test = load_digits("test")
    score = accuracy(model, mg.DataLoader(test, batch_size=32))
    print(f"Test accuracy {score:.1%} on {len(test)} digits from unseen writers")


if __name__ == "__main__":
    main()
