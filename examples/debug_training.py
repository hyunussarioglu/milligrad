"""Inspect one batch, then plot the learning curves. Run with python -m examples.debug_training."""

from pathlib import Path
from typing import Any

import stdgrad as sg


def show_activation(layer: sg.Module, inputs: tuple[Any, ...], output: sg.Tensor) -> None:
    stats = sg.tensor_stats(output)
    print(f"{type(layer).__name__} output {stats.shape}   mean {stats.mean:.3f}   std {stats.std:.3f}")


def show_gradient(layer: sg.Module, inputs: tuple[sg.Tensor | None, ...],
                  outputs: tuple[sg.Tensor]) -> None:
    print(f"{type(layer).__name__} output gradient norm {sg.tensor_stats(outputs[0]).norm:.3f}")


def main() -> None:
    sg.manual_seed(7)
    x = sg.Tensor([[-2], [-1], [0], [1], [2]])
    y = 2 * x + 1
    model = sg.Linear(1, 1)
    criterion = sg.MSELoss()
    sg.gradcheck(model.eval(), x)
    print("Input derivatives agree with finite differences.")

    # Inspect the first batch without taking an optimizer step.
    model.train()
    with (sg.detect_anomaly(), model.register_forward_hook(show_activation),
          model.register_backward_hook(show_gradient)):
        loss = criterion(model(x), y)
        loss.backward()

    status = sg.check_gradients(model)
    for name, stats in sg.gradient_stats(model).items():
        if stats is not None:
            print(f"{name} gradient norm {stats.norm:.3f}   {status[name]}")

    folder = Path("build/debug")
    folder.mkdir(parents=True, exist_ok=True)
    names = {x: "input", y: "target", model.w: "weight", model.b: "bias", loss: "loss"}
    graph = sg.to_dot(loss, names=names, show_stats=True, max_nodes=20)
    (folder / "batch.dot").write_text(graph, encoding="utf-8")
    model.zero_grad()

    # Track the same model on inputs held out of the optimizer updates.
    val = sg.Tensor([[-3.5], [-2.5], [2.5], [3.5]])
    train = sg.DataLoader(sg.TensorDataset(x, y), batch_size=5)
    validation = sg.DataLoader(sg.TensorDataset(val, 2 * val + 1), batch_size=4)
    optimizer = sg.SGD(model.parameters(), lr=0.05)
    history = sg.fit(model, train, optimizer, criterion, epochs=20, val_loader=validation)
    (folder / "loss.svg").write_text(sg.plot_history(history), encoding="utf-8")
    print(f"Wrote {folder / 'batch.dot'} and {folder / 'loss.svg'}")


if __name__ == "__main__":
    main()
