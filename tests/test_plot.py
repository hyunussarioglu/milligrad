"""Standalone SVG learning curves, without a graphics library or a browser."""

import sys
from xml.etree import ElementTree as ET

import pytest

import stdgrad as sg
from stdgrad.plot import plot_history


def history_with(*rows):
    history = sg.History()
    history.epochs.extend(rows)
    return history


def points(line):
    return [tuple(map(float, xy.split(","))) for xy in line.attrib["points"].split()]


def test_plot_restored_training_and_validation_on_the_same_axes(tmp_path):
    model = sg.Linear(1, 1)
    opt = sg.SGD(model.parameters(), lr=0.25)
    x = sg.Tensor([[0]])
    train = sg.DataLoader(sg.TensorDataset(x, sg.Tensor([[1]])))
    valid = sg.DataLoader(sg.TensorDataset(x, x))
    path = tmp_path / "last.json"
    sg.fit(model, train, opt, sg.MSELoss(), 1, val_loader=valid, checkpoint_path=path)
    history = sg.fit(model, train, opt, sg.MSELoss(), 2, val_loader=valid, resume_from=path)
    before = [row.copy() for row in history.epochs]

    svg = plot_history(history)
    assert svg == plot_history(history, metric="loss")
    assert history.epochs == before
    root = ET.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert root.attrib["role"] == "img"
    assert root.findtext("{*}title") == "Loss by epoch"
    description = root.findtext("{*}desc")
    assert "Training started at 1" in description and "Validation started at 0.25" in description
    training, validation = root.findall("{*}polyline")
    assert training.get("stroke-dasharray") != validation.get("stroke-dasharray")
    train_xy, val_xy = points(training), points(validation)
    assert [x for x, _ in train_xy] == [x for x, _ in val_xy]
    # SVG y increases downwards. The bias approaches the training target
    # and moves away from the validation target. Both curves reach 0.25.
    assert train_xy[0][1] < train_xy[1][1] < train_xy[2][1]
    assert val_xy[0][1] > val_xy[1][1] > val_xy[2][1]
    assert train_xy[1][1] == val_xy[0][1]


@pytest.mark.parametrize("metric", ["accuracy", "precision", "recall", "f1_score"])
def test_single_epoch_scores_show_visible_points_and_percentages(metric):
    history = history_with({"epoch": 9, f"train_{metric}": 0.625, f"val_{metric}": 0.5})
    root = ET.fromstring(plot_history(history, metric=metric))
    labels = [text.text for text in root.findall("{*}text")]
    assert "9" in labels and "62.5%" in labels and "50.0%" in labels
    assert len(root.findall("{*}circle")) == 2


def test_constant_lr_preserves_epoch_spacing_and_has_no_validation_series():
    history = history_with(*({"epoch": i, "lr": 0, "val_loss": 1} for i in (4, 5, 10)))
    root = ET.fromstring(plot_history(history, metric="lr"))
    line, = root.findall("{*}polyline")
    (x1, y1), (x2, y2), (x3, y3) = points(line)
    assert x3 - x2 == pytest.approx(5 * (x2 - x1))
    assert y1 == y2 == y3
    assert "Epochs 4–10" in root.findtext("{*}desc")


def test_long_curve_keeps_all_values_and_limits_labels_and_markers():
    history = history_with(*({"epoch": i, "train_loss": (-1)**i * sys.float_info.max}
                             for i in range(1, 1501)))
    root = ET.fromstring(plot_history(history))
    line, = root.findall("{*}polyline")
    xy = points(line)
    assert len(xy) == 1500 and xy[0][1] > xy[1][1]
    _, _, width, height = map(float, root.attrib["viewBox"].split())
    assert all(0 <= x <= width and 0 <= y <= height for x, y in xy)
    assert len(root.findall("{*}text")) < 30
    assert len(root.findall("{*}circle")) < 30


@pytest.mark.parametrize("rows, metric, message", [
    ([], "loss", "empty history"),
    ([{"epoch": 1}], "<script>", "Choose a metric"),
    ([{"epoch": 1, "train_loss": 0}], "accuracy", "Missing train_accuracy at epoch 1"),
    ([{"epoch": 1, "train_loss": 0}, {"epoch": 2, "train_loss": 0, "val_loss": 0}], "loss",
     "Missing val_loss at epoch 1"),
    ([{"epoch": 1, "train_loss": float("nan")}], "loss", "train_loss at epoch 1"),
    ([{"epoch": 1, "train_accuracy": 1.1}], "accuracy", "between 0 and 1"),
    ([{"epoch": 1, "lr": -0.1}], "lr", "nonnegative"),
    ([{"epoch": 2}, {"epoch": 2}], "loss", "strictly increasing"),
    ([{"epoch": True}], "loss", "positive integer"),
])
def test_invalid_plot_inputs(rows, metric, message):
    with pytest.raises(ValueError, match=message):
        plot_history(history_with(*rows), metric=metric)


def test_plot_requires_history():
    with pytest.raises(TypeError, match="History"):
        plot_history([])
