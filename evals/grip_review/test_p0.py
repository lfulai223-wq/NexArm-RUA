import pickle
from io import BytesIO

import pytest
from p0 import Frames, span, stable, trace


def test_stationary_window():
    t = [i/100 for i in range(101)]
    assert stable(t,[1500]*101,.5) == (1500,1500,1500)
    assert stable(t,[1500]*101,.05) is None
    assert stable(t,[1500]*101,float("nan")) is None
    assert stable(t[:45]+t[55:],[1500]*91,.5) is None


@pytest.mark.parametrize("bad", [None,1506,1494])
def test_unstable(bad):
    assert stable([i/100 for i in range(101)], [1500]*50+[bad]+[1500]*50,.5) is None


def test_invalid_trace(tmp_path):
    f = tmp_path / "joints.txt"
    f.write_text("1 r 1 2 3 4 544 8192\n2 w 1 2 3 4 5 2100\n3 r 1 2 3 4 5 2094\n")
    assert trace(tmp_path) == ([1.,3.],[None,2094])
    f.write_text("2 r 1 2 3 4 5 6\n1 r 1 2 3 4 5 6\n")
    with pytest.raises(ValueError):
        trace(tmp_path)


def test_span():
    row = [40]*280+[220]*136+[40]*224
    assert span(row,120) == (280,415,136)
    assert span([220]*640,120) is None
    assert span([40]*640,120) is None


def test_reject_object():
    with pytest.raises(pickle.UnpicklingError):
        Frames(BytesIO(pickle.dumps(ValueError))).load()
