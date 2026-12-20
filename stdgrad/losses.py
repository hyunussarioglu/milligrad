"""
Loss functions for StdGrad.

Provides common loss functions used in machine learning:
- MSELoss: Mean squared error for regression
- CrossEntropyLoss: Classification loss with numerical stability
"""

from stdgrad.engine import Tensor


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
        if pred.shape != target.shape:
            message = (f"MSE requires matching shapes, got prediction shape {pred.shape} "
                       f"and target shape {target.shape}.")
            if pred.shape == (*target.shape, 1) or target.shape == (*pred.shape, 1):
                message += f" For one output per example, use target.reshape({pred.shape})."
            raise ValueError(message)
        return ((pred - target) ** 2).mean()


class CrossEntropyLoss:
    """
    Cross-Entropy Loss with numerical stability using LogSumExp trick.
    
    Combines softmax and negative log-likelihood into one stable operation.
    
    Args:
        logits: Raw output scores, shape (batch_size, num_classes)
        targets: Integer class indices in [0, num_classes), shape (batch_size,)
            or (batch_size, 1). A scalar is also valid for one example.
    
    Returns:
        Scalar loss value (averaged over batch)
    
    Implementation details:
    - Uses LogSumExp trick for numerical stability
    - Equivalent to: -log(exp(logits[i, y_i]) / sum_j(exp(logits[i, j])))
    """
    def __call__(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim != 2 or 0 in logits.shape:
            raise ValueError(f"Expected non-empty logits of shape (batch_size, num_classes), "
                             f"got {logits.shape}")
        batch_size, num_classes = logits.shape
        if targets.shape not in ((batch_size,), (batch_size, 1)) and not (
            batch_size == 1 and targets.ndim == 0
        ):
            raise ValueError(f"Expected one class per example, got target shape {targets.shape}. "
                             f"Pass integer class indices with shape ({batch_size},) or ({batch_size}, 1).")

        # One batch mask keeps the graph depth independent of the batch size.
        mask = Tensor.zeros(logits.shape)
        for row, label in enumerate(targets._values()):
            if not 0 <= label < num_classes or label != int(label):
                raise ValueError(f"Expected an integer class in [0, {num_classes}), "
                                 f"got {label} at row {row}")
            mask.storage[row * num_classes + int(label)] = 1.0

        # Select before shifting so a masked, very negative score cannot give 0 * -inf.
        selected = (logits * mask).sum(axis=1, keepdim=True)
        maximum = logits.max(axis=1, keepdim=True)
        log_partition = (logits - maximum).exp().sum(axis=1, keepdim=True).log()
        # Keep both terms shifted to preserve small losses even for huge logits.
        return (log_partition - (selected - maximum)).mean()
