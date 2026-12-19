"""
Milligrad package initialization.
"""

from milligrad.engine import Tensor
from milligrad.grad_mode import is_grad_enabled, no_grad
from milligrad.graph import to_dot
from milligrad.nn import (
    Module, Linear, Sequential, Embedding, LayerNorm, Dropout,
    Conv2d, MaxPool2d, AvgPool2d, BatchNorm2d, Flatten,
    ReLU, Tanh, Sigmoid, Softmax,
    scaled_dot_product_attention, MultiHeadAttention, TransformerEncoderBlock,
)
from milligrad.optim import Optimizer, SGD, Adam, AdamW
from milligrad.clip import clip_grad_norm_, clip_grad_value_
from milligrad.lr_scheduler import LRScheduler, StepLR, CosineAnnealingLR, LinearWarmup
from milligrad.losses import MSELoss, CrossEntropyLoss
from milligrad.data import Dataset, TensorDataset, Subset, random_split, DataLoader
from milligrad.checkpoint import save_checkpoint, load_checkpoint
from milligrad.metrics import ClassificationMetrics, accuracy, precision, recall, f1_score, confusion_matrix
from milligrad.training import History, train_epoch, evaluate, fit

__version__ = "0.1.0"
__author__ = "Hasan Yunus Sarıoğlu"
__description__ = "A tiny tensor-based autograd engine with a small PyTorch-like neural network library on top."

__all__ = [
    'Tensor', 'is_grad_enabled', 'no_grad', 'to_dot',
    'Module', 'Linear', 'Sequential', 'Embedding', 'LayerNorm', 'Dropout',
    'Conv2d', 'MaxPool2d', 'AvgPool2d', 'BatchNorm2d', 'Flatten',
    'ReLU', 'Tanh', 'Sigmoid', 'Softmax',
    'scaled_dot_product_attention', 'MultiHeadAttention', 'TransformerEncoderBlock',
    'Optimizer', 'SGD', 'Adam', 'AdamW',
    'clip_grad_norm_', 'clip_grad_value_',
    'LRScheduler', 'StepLR', 'CosineAnnealingLR', 'LinearWarmup',
    'MSELoss', 'CrossEntropyLoss',
    'Dataset', 'TensorDataset', 'Subset', 'random_split', 'DataLoader',
    'save_checkpoint', 'load_checkpoint',
    'ClassificationMetrics', 'accuracy', 'precision', 'recall', 'f1_score', 'confusion_matrix',
    'History', 'train_epoch', 'evaluate', 'fit',
]
