"""
Milligrad package initialization.
"""

from milligrad.engine import Tensor
from milligrad.nn import Module, Linear, Sequential, ReLU, Tanh, Sigmoid
from milligrad.optim import Optimizer, SGD, Adam
from milligrad.losses import MSELoss, CrossEntropyLoss

__version__ = "0.1.0"
__author__ = "Hasan Yunus Sarıoğlu"
__description__ = "A tiny tensor-based autograd engine with a small PyTorch-like neural network library on top."

__all__ = [
    'Tensor',
    'Module', 'Linear', 'Sequential', 'ReLU', 'Tanh', 'Sigmoid',
    'Optimizer', 'SGD', 'Adam',
    'MSELoss', 'CrossEntropyLoss',
]
