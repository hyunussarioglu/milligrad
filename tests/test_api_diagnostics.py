"""Check that data, loss and optimizer errors identify the mismatched input."""

import pytest

import stdgrad as sg


def test_dataset_points_to_misaligned_sample_axis():
    x = sg.Tensor.zeros((3, 2))
    with pytest.raises(ValueError, match="axis 0.*Tensor 0 has 3 samples, tensor 2 has 2"):
        sg.TensorDataset(x, x, sg.Tensor.zeros((2,)))


def test_split_reports_dataset_size_and_requested_lengths():
    with pytest.raises(ValueError, match=r"dataset length \(5\), got \(2, 2\)"):
        sg.random_split(range(5), iter([2, 2]))


def test_mse_suggests_valid_reshape_only_for_extra_singleton_axis():
    pred = sg.Tensor([[1], [2]])
    target = sg.Tensor([1, 2])
    with pytest.raises(ValueError, match=r"prediction shape \(2, 1\).*target shape \(2,\).*target.reshape\(\(2, 1\)\)"):
        sg.MSELoss()(pred, target)
    assert sg.MSELoss()(pred, target.reshape((2, 1))).item() == 0
    with pytest.raises(ValueError) as error:
        sg.MSELoss()(pred, sg.Tensor([1, 2, 3]))
    assert "reshape" not in str(error.value)


def test_cross_entropy_reports_shapes_and_position_of_bad_class_index():
    loss = sg.CrossEntropyLoss()
    logits = sg.Tensor.zeros((2, 3))
    with pytest.raises(ValueError, match=r"logits.*got \(2,\)"):
        loss(sg.Tensor([1, 2]), sg.Tensor(1))
    with pytest.raises(ValueError, match=r"target shape \(2, 3\).*class indices.*\(2,\)"):
        loss(logits, logits)
    with pytest.raises(ValueError, match=r"\[0, 3\).*got 4.*row 1"):
        loss(logits, sg.Tensor([4, 1])[::-1])


@pytest.mark.parametrize("optimizer", [sg.SGD, sg.Adam, sg.AdamW])
def test_optimizer_reports_parameter_index_before_mutating_weights(optimizer):
    a, b = sg.Tensor(1), sg.Tensor([2, 3])
    a.grad, b.grad = sg.Tensor(1), sg.Tensor([2])
    with pytest.raises(ValueError, match=r"gradient shape \(2,\) for parameter 1, got \(1,\)"):
        optimizer([a, b]).step()
    assert a.item() == 1


def test_optimizer_reports_wrong_gradient_type():
    a, b = sg.Tensor(1), sg.Tensor(2)
    b.grad = 3.0
    with pytest.raises(TypeError, match="Tensor gradient for parameter 1, got float"):
        sg.SGD([a, b]).step()
