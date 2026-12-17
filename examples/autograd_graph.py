"""Print a computation graph. Pipe the output to dot -Tsvg -o graph.svg."""

from milligrad import Tensor, to_dot


def main():
    x = Tensor([1, 2], requires_grad=True)
    bias = Tensor(0.5, requires_grad=True)
    shifted = x + bias
    squared = shifted * shifted
    loss = squared.sum()
    loss.backward()

    # Two paths contribute to shifted.grad. The broadcast bias then receives
    # the sum of those elementwise gradients, 3 + 5 = 8.
    names = {x: "x", bias: "bias", shifted: "shifted", squared: "squared", loss: "loss"}
    print(to_dot(loss, names=names))


if __name__ == "__main__":
    main()
