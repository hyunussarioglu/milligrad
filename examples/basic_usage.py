"""
Milligrad Basic Usage Example

Demonstrates:
- Tensor creation and ops
- Mini neural network (Sequential, Linear, Tanh)
- Inference without graph recording and training with a fresh graph per step
"""
from milligrad import Tensor, Sequential, Linear, Tanh, Adam, MSELoss, no_grad


def main():
    # 1. Tensors and Operations
    print("== Basic Tensor Operations ==")
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])

    c = a + b
    d = a @ b
    e = a.relu()

    print("a + b:\n", c.to_list())
    print("a @ b:\n", d.to_list())
    print("ReLU(a):\n", e.to_list())

    # 2. Neural Network Model
    print("\n== Simple Neural Network ==")
    model = Sequential(
        Linear(2, 4),
        Tanh(),
        Linear(4, 1)
    )
    
    # Random small data: 3 examples, 2 features
    data_x = Tensor([[0.5, -0.2], [0.1, 0.4], [-0.3, 0.2]])
    data_y = Tensor([[1.0], [0.0], [1.0]])

    # Inference does not need a computation graph.
    with no_grad():
        pred = model(data_x)
    print("Predictions before training:\n", pred.to_list())

    # 3. Training with Optimizer and Loss
    optimizer = Adam(model.parameters(), lr=0.05)
    criterion = MSELoss()

    for epoch in range(10):
        # Forward
        output = model(data_x)
        loss = criterion(output, data_y)
        # Backward
        optimizer.zero_grad()
        loss.backward(retain_graph=False)
        optimizer.step()

        if (epoch+1) % 2 == 0:
            print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

    with no_grad():
        print("Predictions after training:\n", model(data_x).to_list())


if __name__ == "__main__":
    main()
