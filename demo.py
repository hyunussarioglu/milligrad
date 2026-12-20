"""
Demo: StdGrad vs PyTorch comparison on identical architectures.

This script trains identical neural networks using both StdGrad and PyTorch
on the same data with synchronized weights and optimizers to compare gradients
and loss values.

To run: python demo.py
Requires: PyTorch (for comparison)
"""

import random
from stdgrad.engine import Tensor
from stdgrad.nn import Sequential, Linear, Tanh
from stdgrad.optim import Adam
from stdgrad.losses import CrossEntropyLoss
import torch
import torch.nn as nn
import torch.optim as optim


def demo_compare():
    """Train identical models in StdGrad and PyTorch for comparison."""
    print("--- StdGrad vs PyTorch Comparison ---")
    
    # --- Configuration ---
    torch.manual_seed(42)
    random.seed(42)

    # 1. Identical Data
    # 5 samples, 3 features, 2 classes
    data_x = [[0.5, -0.1, 1.0], [1.0, 0.2, -0.5], [-0.5, 0.5, 0.5], [0.1, 0.2, 0.3], [-1.0, -1.0, 1.0]]
    data_y = [0, 1, 0, 1, 0]  # Classes

    # StdGrad Tensors
    sg_x = Tensor(data_x, (5, 3))
    sg_y = Tensor(data_y, (5, 1))

    # PyTorch Tensors
    pt_x = torch.tensor(data_x, dtype=torch.float32)
    pt_y = torch.tensor(data_y, dtype=torch.long)

    # 2. Architectures (Linear -> Tanh -> Linear)
    # StdGrad
    sg_model = Sequential(
        Linear(3, 4),
        Tanh(),
        Linear(4, 2)
    )

    # PyTorch
    pt_model = nn.Sequential(
        nn.Linear(3, 4),
        nn.Tanh(),
        nn.Linear(4, 2)
    )

    # 3. Synchronize Weights (Critical Step)
    # StdGrad stores Linear as (in, out). PyTorch stores as (out, in).
    with torch.no_grad():
        # Layer 0: Linear(3, 4)
        sg_w0 = sg_model.layers[0].w
        pt_model[0].weight.copy_(torch.tensor(sg_w0.storage.data).reshape(3, 4).T)

        sg_b0 = sg_model.layers[0].b
        pt_model[0].bias.copy_(torch.tensor(sg_b0.storage.data))

        # Layer 2: Linear(4, 2) (Layer 1 is Tanh, which has no parameters)
        sg_w1 = sg_model.layers[2].w
        pt_model[2].weight.copy_(torch.tensor(sg_w1.storage.data).reshape(4, 2).T)

        sg_b1 = sg_model.layers[2].b
        pt_model[2].bias.copy_(torch.tensor(sg_b1.storage.data))

    # 4. Optimizers
    lr = 0.1
    sg_optim = Adam(sg_model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    pt_optim = optim.Adam(pt_model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)

    # 5. Training Loop
    print(f"{'Step':<5} | {'StdGrad Loss':<15} | {'PyTorch Loss':<15} | {'Diff':<15}")
    print("-" * 55)

    sg_criterion = CrossEntropyLoss()
    pt_criterion = nn.CrossEntropyLoss()

    for i in range(20):
        # --- StdGrad Step ---
        sg_out = sg_model(sg_x)
        sg_loss = sg_criterion(sg_out, sg_y)

        sg_optim.zero_grad()
        sg_loss.backward()
        sg_optim.step()

        # --- PyTorch Step ---
        pt_out = pt_model(pt_x)
        pt_loss = pt_criterion(pt_out, pt_y)

        pt_optim.zero_grad()
        pt_loss.backward()
        pt_optim.step()

        # Compare
        diff = abs(sg_loss.item() - pt_loss.item())
        print(f"{i:<5} | {sg_loss.item():.8f}        | {pt_loss.item():.8f}        | {diff:.8f}")

    print("-" * 55)
    print("Comparison complete.")


if __name__ == "__main__":
    demo_compare()
