"""Dense tensors use all their input values. Views may use a subset."""

import pytest

from milligrad import Tensor


@pytest.mark.parametrize("data, shape", [
    ([1, 2, 3], (2,)),
    ([1, 2, 3], (2, 2)),
    ([[1, 2], [3, 4]], (3,)),
    ([], ()),
    (1, (0,)),
    (Tensor([1, 2, 3]), (2,)),
])
def test_explicit_shape_requires_matching_element_count(data, shape):
    with pytest.raises(ValueError, match="[Ss]hape"):
        Tensor(data, shape)


@pytest.mark.parametrize("shape", [(-1, -2), (0, -1), (2.0,)])
def test_dimensions_must_be_nonnegative_integers(shape):
    with pytest.raises(ValueError, match="shape"):
        Tensor([1, 2], shape)


def test_valid_reshaping_and_empty_dimensions():
    assert Tensor([[1, 2], [3, 4]], (4,)).to_list() == [1, 2, 3, 4]
    assert Tensor(Tensor([1, 2, 3])[::-1], (1, 3)).to_list() == [[3, 2, 1]]
    assert Tensor([1], ()).item() == 1
    assert Tensor([], (2, 0, 3)).to_list() == [[], []]


def test_views_can_use_part_of_storage():
    source = Tensor([0, 1, 2, 3, 4])
    view = source[3::-2]
    assert view.storage is source.storage
    assert view.to_list() == [3, 1]
    assert Tensor(view).to_list() == [3, 1]
    assert view[2:].to_list() == []


@pytest.mark.parametrize("strides, offset", [
    ((2,), 1), ((-1,), 0), ((1, 1), 0), ((0.5,), 0), ((1,), 0.5),
])
def test_invalid_view_layouts_are_rejected(strides, offset):
    storage = Tensor([1, 2, 3]).storage
    with pytest.raises(ValueError):
        Tensor(storage, (2,), strides=strides, offset=offset)


def test_invalid_offset_on_dense_input():
    with pytest.raises(ValueError, match="offset"):
        Tensor([1, 2], offset=0.0)


def test_tensor_copy_does_not_silently_ignore_layout():
    with pytest.raises(ValueError, match="strides"):
        Tensor(Tensor([1, 2]), strides=(9,))
