"""Tensors, automatic differentiation and neural networks in pure Python."""

from stdgrad.engine import Tensor
from stdgrad.grad_mode import is_grad_enabled, no_grad
from stdgrad.randomness import manual_seed, seeded
from stdgrad.anomaly import detect_anomaly, is_anomaly_enabled
from stdgrad.gradcheck import gradcheck
from stdgrad.nn import (
    Module, Linear, Sequential, Embedding, LayerNorm, Dropout,
    Conv2d, MaxPool2d, AvgPool2d, BatchNorm2d, Flatten,
    ReLU, Tanh, Sigmoid, Softmax,
    scaled_dot_product_attention, MultiHeadAttention, TransformerEncoderBlock,
)
from stdgrad.diagnostics import TensorStats, tensor_stats, parameter_stats, gradient_stats, check_gradients
from stdgrad.graph import to_dot
from stdgrad.optim import Optimizer, SGD, Adam, AdamW
from stdgrad.clip import clip_grad_norm_, clip_grad_value_
from stdgrad.lr_scheduler import LRScheduler, StepLR, CosineAnnealingLR, LinearWarmup
from stdgrad.losses import MSELoss, CrossEntropyLoss
from stdgrad.data import Dataset, TensorDataset, Subset, random_split, DataLoader
from stdgrad.checkpoint import save_checkpoint, load_checkpoint
from stdgrad.metrics import ClassificationMetrics, accuracy, precision, recall, f1_score, confusion_matrix
from stdgrad.training import History, train_epoch, evaluate, fit
from stdgrad.plot import plot_history

__version__ = "0.3.0"
__author__ = "Hasan Yunus Sarıoğlu"
__description__ = "A tiny tensor-based autograd engine with a small PyTorch-like neural network library on top."

__all__ = [
    'Tensor', 'is_grad_enabled', 'no_grad', 'to_dot', 'manual_seed', 'seeded',
    'gradcheck', 'detect_anomaly', 'is_anomaly_enabled',
    'TensorStats', 'tensor_stats', 'parameter_stats', 'gradient_stats', 'check_gradients',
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
    'History', 'train_epoch', 'evaluate', 'fit', 'plot_history',
]
