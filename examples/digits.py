"""Recognize handwritten digits offline. Run with python -m examples.digits."""

import csv
from pathlib import Path

import stdgrad as sg


def load_digits(split: str) -> sg.TensorDataset:
    """Read a UCI split as single-channel images. See data/digits.md for attribution."""
    images, labels = [], []
    path = Path(__file__).parent / "data" / f"digits_{split}.csv"
    with path.open(encoding="ascii", newline="") as file:
        for *pixels, label in csv.reader(file):
            images.append([int(value) / 16 for value in pixels])
            labels.append(int(label))
    return sg.TensorDataset(sg.Tensor(images, (len(images), 1, 8, 8)), sg.Tensor(labels))


def make_model() -> sg.Sequential:
    return sg.Sequential(
        # Padding keeps each of the six feature maps at 8x8.
        sg.Conv2d(1, 6, kernel_size=3, padding=1, bias=False),
        sg.BatchNorm2d(6),
        sg.ReLU(),
        sg.MaxPool2d(2),  # Each map shrinks to 4x4.
        sg.Flatten(),
        sg.Linear(6 * 4 * 4, 10),
    )


def main() -> None:
    sg.manual_seed(42)
    train = load_digits("train")
    batches = sg.DataLoader(train, batch_size=16, shuffle=True, seed=42)
    model = make_model()
    optimizer = sg.Adam(model.parameters(), lr=0.02)
    criterion = sg.CrossEntropyLoss()

    print(f"Training on {len(train)} handwritten digits")
    for epoch in range(1, 6):
        stats = sg.train_epoch(model, batches, optimizer, criterion)
        print(f"Epoch {epoch}   Training loss {stats['loss']:.4f}")

    # UCI collected the test digits from a separate group of writers.
    test = load_digits("test")
    # Evaluation uses the channel statistics learned during training.
    stats = sg.evaluate(model, sg.DataLoader(test, batch_size=32), criterion)
    print(f"Test accuracy {stats['accuracy']:.1%} on {len(test)} digits from unseen writers")


if __name__ == "__main__":
    main()
