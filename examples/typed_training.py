"""Inspect a model and track its loss. Run with python -m examples.typed_training."""

import stdgrad as sg


def report(row: dict[str, int | float]) -> None:
    if row["epoch"] in (1, 5, 10, 20):
        print(f"Epoch {row['epoch']:2}   loss {row['train_loss']:.6f}")


def main() -> None:
    sg.manual_seed(7)
    x = sg.Tensor([[-2], [-1], [0], [1], [2]])
    data = sg.TensorDataset(x, 2 * x + 1)
    batches = sg.DataLoader(data, batch_size=5)
    model = sg.Linear(1, 1)
    print(model.summary())

    optimizer = sg.SGD(model.parameters(), lr=0.2)
    sg.fit(model, batches, optimizer, sg.MSELoss(), epochs=20, on_epoch_end=report)

    with sg.no_grad():
        prediction = model(sg.Tensor([[3]]))
    print(f"Prediction for x = 3: {prediction.item():.2f}")


if __name__ == "__main__":
    main()
