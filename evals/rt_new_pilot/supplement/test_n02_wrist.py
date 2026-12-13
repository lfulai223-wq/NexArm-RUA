import numpy as np
import pytest
from n02_wrist import axis


def test_two_edge_estimate():
    im = np.full((480,640,3), 235, dtype=np.uint8)
    assert not axis(im)["valid"]
    im[:,304:307] = [150,190,230]
    assert not axis(im)["valid"]
    im[:,328:331] = [150,190,230]
    assert axis(im)["gap_to_351"] == -34
    assert axis(np.roll(im,34,axis=1))["gap_to_351"] == 0
    im[:,338:341] = [150,190,230]
    assert not axis(im)["valid"]


def test_wrong_shape():
    with pytest.raises(ValueError):
        axis(np.zeros((360,640,3)))
