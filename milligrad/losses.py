"""
Loss functions for Milligrad.

Provides common loss functions used in machine learning:
- MSELoss: Mean squared error for regression
- CrossEntropyLoss: Classification loss with numerical stability
"""

from milligrad.engine import Tensor
from typing import Any


class MSELoss:
    """
    Mean Squared Error Loss: (1/n) * sum((pred - target)^2)
    
    Commonly used for regression tasks.
    """
    def __call__(self, pred: Tensor, target: Tensor) -> Tensor:
        """
        Compute MSE loss.
        
        Args:
            pred: Predicted values
            target: Target values (same shape as pred)
        
        Returns:
            Scalar loss value
        """
        return ((pred - target) ** 2).sum() / Tensor([float(pred.size)], (1,))


class CrossEntropyLoss:
    """
    Cross-Entropy Loss with numerical stability using LogSumExp trick.
    
    Combines softmax and negative log-likelihood into one stable operation.
    
    Args:
        logits: Raw output scores, shape (batch_size, num_classes)
        targets: Ground truth class indices, shape (batch_size,) or (batch_size, 1)
    
    Returns:
        Scalar loss value (averaged over batch)
    
    Implementation details:
    - Uses LogSumExp trick for numerical stability
    - Equivalent to: -log(exp(logits[i, y_i]) / sum_j(exp(logits[i, j])))
    """
    def __call__(self, logits: Tensor, targets: Tensor) -> Tensor:
        # 1. LogSoftmax using LogSumExp trick for stability
        # m = max(logits, axis=-1) prevents exp overflow
        m = logits.max(axis=-1, keepdim=True)
        shifted_logits = logits - m
        exp_logits = shifted_logits.exp()
        sum_exp = exp_logits.sum(axis=-1, keepdim=True)
        log_sum_exp = m + sum_exp.log()
        log_probs = logits - log_sum_exp

        # 2. Negative Log Likelihood (NLL)
        batch_size, C = logits.shape
        
        loss_accum = Tensor.zeros((1,))
        for i in range(batch_size):
            # Extract target class index using proper strided indexing
            if targets.ndim > 1:
                t_idx = int(targets.storage[targets._get_physical_index([i, 0])])
            elif targets.ndim == 1:
                t_idx = int(targets.storage[targets._get_physical_index([i])])
            else:
                t_idx = int(targets.item())
            
            # Create one-hot mask for target class
            mask_data = [0.0] * C
            mask_data[t_idx] = 1.0
            mask = Tensor(mask_data, (1, C))

            # Select row i from log_probs
            row = log_probs[i:i+1, 0:C]
            
            # Accumulate negative log probability
            loss_accum = loss_accum - (row * mask).sum()

        return loss_accum / Tensor([float(batch_size)], (1,))
