"""Run with python -m benchmarks.tensor_ops from a source checkout."""

import argparse
from contextlib import redirect_stdout
import io
import platform
import random
from statistics import median
from timeit import Timer
import tracemalloc

from milligrad import Tensor


def cases():
    random.seed(42)
    x = Tensor.randn((64, 64))
    y = Tensor.uniform((64, 64), 1.0, 2.0)
    bias = y[0]
    columns = y[:, :1]
    transposed = y.transpose(0, 1)
    left = x.reshape((8, 8, 64))
    right = Tensor.randn((1, 64, 16))
    # Construct views outside the timed region. Each operation creates its output.
    yield "zeros 64x64", lambda: Tensor.zeros(x.shape), 10
    yield "add 64x64", lambda: x + y, 10
    yield "subtract 64x64", lambda: x - y, 10
    yield "add row bias", lambda: x + bias, 10
    yield "divide by column", lambda: x / columns, 10
    yield "multiply transposed", lambda: x * transposed, 10
    yield "tanh 64x64", x.tanh, 10
    yield "sum rows", lambda: x.sum(axis=1), 10
    yield "matmul 64x64", lambda: x @ y, 2
    yield "batched matmul", lambda: left @ right, 5


def examples():
    from examples.char_lm import train
    from examples.iris import main

    def iris():
        with redirect_stdout(io.StringIO()):
            main()

    yield "Iris (6 epochs)", iris, 1
    yield "CharLM (12 updates)", train, 1


def main():
    parser = argparse.ArgumentParser(description="Median wall time per operation after one warmup.")
    parser.add_argument("--repeat", type=int, default=5, help="number of timed samples")
    parser.add_argument("--examples", action="store_true", help="also run two training workloads")
    parser.add_argument("--memory", action="store_true", help="measure peak traced memory separately")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    print(f"{platform.python_implementation()} {platform.python_version()} on {platform.platform()}")
    print(f"Median of {args.repeat} samples, time per call")
    workloads = list(cases())
    if args.examples:
        workloads.extend(examples())
    for name, run, count in workloads:
        run()
        samples = Timer(run).repeat(repeat=args.repeat, number=count)
        result = f"{name:24} {median(samples) * 1000 / count:10.4f} ms"
        if args.memory:
            tracemalloc.start()
            try:
                run()
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            result += f"   {peak / 1024:9.1f} KiB peak"
        print(result)


if __name__ == "__main__":
    main()
