"""Model descriptions should reflect the live model without running it."""

from enum import IntEnum
import random

import pytest

import stdgrad as sg


def test_nested_module_tree_and_tied_parameters():
    shared = sg.Linear(2, 2)
    other = sg.Linear(2, 2)
    other.w = shared.w
    other.b.requires_grad = False
    model = sg.Module()
    model.first = shared
    model.block = sg.Sequential(sg.ReLU(), shared, other)
    assert repr(model) == """Module(
  (first): Linear(in_features=2, out_features=2)
  (block): Sequential(
    (0): ReLU()
    (1): <shared with first>
    (2): Linear(in_features=2, out_features=2)
  )
)"""
    report = model.summary()
    assert report.startswith(repr(model))
    assert "block.1.w" not in report and "block.2.w" not in report
    assert "first.w (2, 2) 4 trainable" in " ".join(report.split())
    assert "block.2.b (2,) 2 frozen" in " ".join(report.split())
    assert report.splitlines()[-3:] == [
        "Total parameters: 8", "Trainable parameters: 6", "Buffer elements: 0"
    ]


def test_inspection_does_not_change_buffers_modes_rng_or_live_gradients(capsys):
    norm = sg.BatchNorm2d(3)
    dropout = sg.Dropout(0.25).eval()
    model = sg.Sequential(norm, dropout, norm)
    norm.weight.grad = grad = sg.Tensor.ones((3,))
    loss = (norm.weight ** 2).sum()
    before = model.state_dict()
    rng = random.getstate()
    report = model.summary()
    assert "Dropout(p=0.25)" in report
    assert "0.running_mean (3,) 3 buffer" in " ".join(report.split())
    assert "0.num_batches_tracked () 1 buffer" in " ".join(report.split())
    assert report.splitlines()[-3:] == [
        "Total parameters: 6", "Trainable parameters: 6", "Buffer elements: 7"
    ]
    assert report == model.summary()
    assert capsys.readouterr().out == ""
    assert random.getstate() == rng
    assert model.training and norm.training and not dropout.training
    assert model.state_dict() == before
    assert norm.weight.grad is grad
    loss.backward()  # No saved weight versions were invalidated by inspection.


def test_callable_parameters_and_functions_are_described_without_execution():
    class Scaler:
        def __init__(self):
            self.scale = sg.Tensor(3, requires_grad=True)

        def parameters(self):
            return [self.scale]

        def __call__(self, x):
            raise AssertionError("inspection should not call a layer")

    scaler = Scaler()
    model = sg.Sequential(scaler, lambda x: x, scaler)
    report = model.summary()
    assert "(0): Scaler()" in report and "(1): <lambda>" in report
    assert "(2): <shared with 0>" in report
    assert "0.scale () 1 trainable" in " ".join(report.split())
    assert "Total parameters: 1\n" in report
    assert "0x" not in report


def test_parameterless_model_and_nondefault_layer_settings():
    model = sg.Sequential(sg.AvgPool2d(3, count_include_pad=False), sg.Flatten(0))
    report = model.summary()
    assert "kernel_size=(3, 3)" in report and "count_include_pad=False" in report
    assert "Flatten(start_dim=0, end_dim=-1)" in report
    assert "Total parameters: 0" in report
    assert "bias=False" in repr(sg.Conv2d(4, 8, 3, groups=2, bias=False))
    block = sg.TransformerEncoderBlock(4, 2, causal=True)
    assert "num_heads=2, causal=True" in repr(block)
    assert "attn.q_proj.w" in block.summary()


@pytest.mark.parametrize("shape", [(), (2, 3), (1, 2, 3)])
def test_linear_mismatch_reports_expected_features_and_actual_shape(shape):
    with pytest.raises(ValueError, match="Linear.*4 features.*last dimension") as error:
        sg.Linear(4, 2)(sg.Tensor.zeros(shape))
    assert str(shape) in str(error.value)
    assert "in_features" in str(error.value)


def test_linear_accepts_integer_subclasses_for_dimensions():
    class Width(IntEnum):
        INPUT = 3
        OUTPUT = 2

    model = sg.Linear(Width.INPUT, Width.OUTPUT)
    assert model(sg.Tensor.ones((1, 3))).shape == (1, 2)
    assert repr(model) == "Linear(in_features=3, out_features=2)"


def test_invalid_layer_construction_and_calls_provide_next_steps():
    with pytest.raises(ValueError, match="in_features"):
        sg.Linear(0, 2)
    with pytest.raises(ValueError, match="out_features"):
        sg.Linear(2, -1)
    with pytest.raises(ValueError, match="in_features"):
        sg.Linear(2.5, 1)
    with pytest.raises(TypeError, match="Tensor.*list"):
        sg.Linear(1, 2)([1])
    with pytest.raises(TypeError, match=r"layer 0.*Sequential\(\*layers\)"):
        sg.Sequential([sg.ReLU()])
    with pytest.raises(NotImplementedError, match="forward"):
        sg.Module()(sg.Tensor(1))
    assert sg.Linear(2, 0)(sg.Tensor.ones((3, 2))).shape == (3, 0)


def test_attention_diagnostic_identifies_offending_argument():
    attention = sg.MultiHeadAttention(4, 2)
    x = sg.Tensor.ones((1, 3, 4))
    with pytest.raises(ValueError, match=r"Expected key shape .*got \(1, 2, 3\)"):
        attention(x, sg.Tensor.ones((1, 2, 3)), x)


def test_softmax_accepts_either_dimension_keyword():
    x = sg.Tensor([[0, 1], [2, 3]])
    assert sg.Softmax(axis=0)(x).to_list() == sg.Softmax(dim=0)(x).to_list()
    assert repr(sg.Softmax(axis=0)) == "Softmax(dim=0)"
    with pytest.raises(TypeError, match="axis.*dim"):
        sg.Softmax(dim=-1, axis=0)
