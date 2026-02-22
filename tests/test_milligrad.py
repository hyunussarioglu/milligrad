"""
Unit tests for Milligrad engine.

Requires PyTorch for numerical validation of gradients.
Run with: python -m pytest tests/
"""

import pytest
import random
import math


class TestTensor:
    """Test basic tensor operations."""
    
    def test_tensor_creation(self):
        """Test various tensor creation methods."""
        from milligrad.engine import Tensor
        
        # From list
        t = Tensor([[1, 2], [3, 4]])
        assert t.shape == (2, 2)
        assert t.size == 4
        
        # Zeros
        t = Tensor.zeros((3, 3))
        assert t.shape == (3, 3)
        assert all(t.to_list()[i][j] == 0.0 for i in range(3) for j in range(3))
        
        # Ones
        t = Tensor.ones((2, 3))
        assert t.shape == (2, 3)
        assert all(t.to_list()[i][j] == 1.0 for i in range(2) for j in range(3))
    
    def test_reshape(self):
        """Test reshape operation."""
        from milligrad.engine import Tensor
        
        t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
        t_reshaped = t.reshape((3, 2))
        assert t_reshaped.shape == (3, 2)
        
        with pytest.raises(ValueError):
            t.reshape((2, 2))  # Size mismatch
    
    def test_transpose(self):
        """Test transpose operation."""
        from milligrad.engine import Tensor
        
        t = Tensor([[1, 2, 3], [4, 5, 6]], (2, 3))
        t_t = t.transpose(0, 1)
        assert t_t.shape == (3, 2)
    
    def test_slicing(self):
        """Test tensor slicing."""
        from milligrad.engine import Tensor
        
        t = Tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], (3, 3))
        
        # Single row
        row = t[0]
        assert row.shape == (3,)
        
        # Row slice
        rows = t[0:2]
        assert rows.shape == (2, 3)
        
        # Element
        elem = t[1, 2]
        assert elem.shape == ()
        assert elem.item() == 6.0
    
    def test_broadcasting_shapes(self):
        """Test broadcasting shape computation."""
        from milligrad.engine import broadcast_shapes
        
        # Same shapes
        assert broadcast_shapes((3,), (3,)) == (3,)
        
        # Dimension with 1
        assert broadcast_shapes((1, 3), (2, 3)) == (2, 3)
        
        # Missing dimensions
        assert broadcast_shapes((3,), (2, 3)) == (2, 3)
        
        # Error case
        with pytest.raises(ValueError):
            broadcast_shapes((2,), (3,))
    
    def test_addition(self):
        """Test tensor addition with broadcasting."""
        from milligrad.engine import Tensor
        
        a = Tensor([[1, 2], [3, 4]], (2, 2))
        b = Tensor([[5, 6], [7, 8]], (2, 2))
        c = a + b
        
        expected = [[6, 8], [10, 12]]
        assert c.to_list() == expected
    
    def test_multiplication(self):
        """Test tensor multiplication."""
        from milligrad.engine import Tensor
        
        a = Tensor([[1, 2], [3, 4]], (2, 2))
        b = Tensor([[2, 2], [2, 2]], (2, 2))
        c = a * b
        
        expected = [[2, 4], [6, 8]]
        assert c.to_list() == expected
    
    def test_matmul(self):
        """Test matrix multiplication."""
        from milligrad.engine import Tensor
        
        a = Tensor([[1, 2], [3, 4]], (2, 2))
        b = Tensor([[5, 6], [7, 8]], (2, 2))
        c = a @ b
        
        expected = [[19, 22], [43, 50]]
        assert c.to_list() == expected
    
    def test_sum(self):
        """Test tensor sum."""
        from milligrad.engine import Tensor
        
        t = Tensor([[1, 2], [3, 4]], (2, 2))
        
        # Sum all
        s = t.sum()
        assert s.item() == 10.0
        
        # Sum along axis
        s = t.sum(axis=0)
        assert s.to_list() == [4.0, 6.0]
        
        s = t.sum(axis=1)
        assert s.to_list() == [3.0, 7.0]
    
    def test_activations(self):
        """Test activation functions."""
        from milligrad.engine import Tensor
        
        # ReLU
        t = Tensor([[-1, 0, 1], [2, -3, 4]], (2, 3))
        out = t.relu()
        expected = [[0, 0, 1], [2, 0, 4]]
        assert out.to_list() == expected
        
        # Sigmoid (check shape and bounds)
        t = Tensor([[0]], (1, 1))
        out = t.sigmoid()
        assert 0 < out.item() < 1
        
        # Tanh (check shape and bounds)
        t = Tensor([[0]], (1, 1))
        out = t.tanh()
        assert -1 < out.item() < 1


class TestAutograd:
    """Test automatic differentiation."""
    
    def test_simple_backward(self):
        """Test backpropagation on simple graph."""
        from milligrad.engine import Tensor
        
        a = Tensor([[2.0]], (1, 1))
        a.requires_grad = True
        b = Tensor([[3.0]], (1, 1))
        b.requires_grad = True
        c = a * b  # 6
        loss = c.sum()
        loss.backward()
        
        assert a.grad is not None
        assert b.grad is not None
        assert a.grad.item() == 3.0
        assert b.grad.item() == 2.0
    
    def test_linear_backward(self):
        """Test gradient through linear layer."""
        from milligrad.engine import Tensor
        from milligrad.nn import Linear
        
        random.seed(42)
        
        x = Tensor([[1.0, 2.0]], (1, 2))
        linear = Linear(2, 3)
        
        y = linear(x)
        loss = (y ** 2).sum()
        loss.backward()
        
        assert linear.w.grad is not None
        assert linear.b.grad is not None


class TestNeuralNetwork:
    """Test neural network modules."""
    
    def test_linear_layer(self):
        """Test Linear layer."""
        from milligrad.engine import Tensor
        from milligrad.nn import Linear
        
        random.seed(42)
        linear = Linear(3, 2)
        
        x = Tensor([[1, 2, 3], [4, 5, 6]], (2, 3))
        y = linear(x)
        
        assert y.shape == (2, 2)
        assert len(linear.parameters()) == 2  # w and b
    
    def test_sequential(self):
        """Test Sequential container."""
        from milligrad.engine import Tensor
        from milligrad.nn import Sequential, Linear, ReLU
        
        random.seed(42)
        model = Sequential(
            Linear(3, 4),
            ReLU(),
            Linear(4, 2)
        )
        
        x = Tensor([[1, 2, 3]], (1, 3))
        y = model(x)
        
        assert y.shape == (1, 2)
        assert len(model.parameters()) == 4  # 2 pairs of (w, b)


class TestOptimizers:
    """Test optimization algorithms."""
    
    def test_sgd_step(self):
        """Test SGD optimizer step."""
        from milligrad.engine import Tensor
        from milligrad.optim import SGD
        
        random.seed(42)
        
        # Create parameter with known gradient
        p = Tensor([[1.0]], (1, 1))
        p.grad = Tensor([[0.1]], (1, 1))
        
        optim = SGD([p], lr=0.1)
        initial_val = p.storage[0]
        optim.step()
        
        # p should decrease by lr * grad = 0.1 * 0.1 = 0.01
        assert abs(p.storage[0] - (initial_val - 0.01)) < 1e-6
    
    def test_adam_step(self):
        """Test Adam optimizer step."""
        from milligrad.engine import Tensor
        from milligrad.optim import Adam
        
        random.seed(42)
        
        p = Tensor([[1.0]], (1, 1))
        p.grad = Tensor([[0.1]], (1, 1))
        
        optim = Adam([p], lr=0.001)
        initial_val = p.storage[0]
        optim.step()
        
        # Parameter should be updated
        assert p.storage[0] != initial_val


class TestLosses:
    """Test loss functions."""
    
    def test_mse_loss(self):
        """Test MSE loss."""
        from milligrad.engine import Tensor
        from milligrad.losses import MSELoss
        
        pred = Tensor([[1.0, 2.0], [3.0, 4.0]], (2, 2))
        target = Tensor([[1.0, 2.0], [3.0, 4.0]], (2, 2))
        
        criterion = MSELoss()
        loss = criterion(pred, target)
        
        assert loss.item() == 0.0  # Perfect match
    
    def test_crossentropy_loss(self):
        """Test Cross-Entropy loss."""
        from milligrad.engine import Tensor
        from milligrad.losses import CrossEntropyLoss
        
        # logits: 2 samples, 3 classes
        logits = Tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], (2, 3))
        targets = Tensor([0, 1], (2,))
        
        criterion = CrossEntropyLoss()
        loss = criterion(logits, targets)
        
        assert loss.size == 1
        assert loss.item() > 0


class TestGradientAccuracy:
    """Test gradient accuracy against PyTorch (if available)."""
    
    def test_against_pytorch(self):
        """Validate Milligrad gradients against PyTorch."""
        pytest.importorskip("torch")
        
        import torch
        from milligrad.engine import Tensor as MGTensor
        from milligrad.engine import broadcast_shapes
        
        random.seed(42)
        torch.manual_seed(42)
        
        # Create simple computation in both frameworks
        data = [[1.0, 2.0], [3.0, 4.0]]
        
        # Milligrad
        mg_x = MGTensor(data)
        mg_x.requires_grad = True
        mg_y = (mg_x ** 2).sum()
        mg_y.backward()
        
        # PyTorch
        pt_x = torch.tensor(data, requires_grad=True)
        pt_y = (pt_x ** 2).sum()
        pt_y.backward()
        
        # Compare gradients
        mg_grad = mg_x.grad.to_list()
        pt_grad = pt_x.grad.tolist()
        
        for i in range(len(mg_grad)):
            for j in range(len(mg_grad[i])):
                assert abs(mg_grad[i][j] - pt_grad[i][j]) < 1e-5


class TestEdgeCases:
    def test_zero_sized_tensor(self):
        from milligrad.engine import Tensor

        t = Tensor([], (0, 3))
        assert t.shape == (0, 3)
        assert t.to_list() == []
        t2 = Tensor([], (3, 0))
        assert t2.shape == (3, 0)
        assert t2.to_list() == [[], [], []]

    def test_broadcast_shape_mismatch(self):
        from milligrad.engine import Tensor

        a = Tensor([[1], [2]])    # (2,1)
        b = Tensor([[1,2],[3,4],[5,6]]) # (3,2)
        with pytest.raises(ValueError):
            _ = a + b

    def test_division_by_zero(self):
        from milligrad.engine import Tensor

        t = Tensor([1.0, 0.0, -2.0])
        result = t / 0.0
        # Check inf/nan values
        res = result.to_list()
        assert math.isinf(res[0]) or math.isnan(res[0])
        assert math.isinf(res[1]) or math.isnan(res[1])
        assert math.isinf(res[2]) or math.isnan(res[2])

    def test_log_of_zero_negative(self):
        from milligrad.engine import Tensor

        t = Tensor([0.0, -1.0, 1.0])
        result = t.log()
        res = result.to_list()
        assert res[0] < -1e4 or math.isnan(res[0]) or math.isinf(res[0])
        assert math.isnan(res[1]) or math.isinf(res[1])
        assert not math.isnan(res[2])

    def test_high_dimensional(self):
        from milligrad.engine import Tensor

        t = Tensor.ones((2,2,2,2,2))
        assert t.shape == (2,2,2,2,2)
        sum_t = t.sum()
        assert sum_t.item() == 32.0

    def test_slice_out_of_bounds(self):
        from milligrad.engine import Tensor

        t = Tensor([1,2,3])
        with pytest.raises(IndexError):
            _ = t[10]

    def test_backward_non_scalar(self):
        from milligrad.engine import Tensor

        t = Tensor([[1.0, 2.0],[3.0, 4.0]])
        with pytest.raises(RuntimeError):
            t.backward()

    def test_matmul_shape_mismatch(self):
        from milligrad.engine import Tensor

        a = Tensor.ones((2,3))
        b = Tensor.ones((4,2))
        with pytest.raises(Exception):
            _ = a @ b


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
