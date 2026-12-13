from types import SimpleNamespace

import pytest
from position_sample import sample


def reader(bad_axis=None, value=2094):
    for i in range(32):
        q = [2000]*5+[2094]
        if i == 4 and bad_axis is not None:
            q[bad_axis] = value
        t = i*20_000_000
        yield SimpleNamespace(positions=q, t_request_ns=t, t_reply_ns=t+1_000_000)


def test_stable_read():
    rows = reader()
    result = sample(lambda **kw: next(rows), lambda: None)
    assert result["feedback_6"] == 2094
    assert len(result["samples"]) == 12


@pytest.mark.parametrize("axis,value", [(5,2100),(5,8192),(1,1994)])
def test_motion_or_invalid(axis,value):
    rows = reader(axis,value)
    with pytest.raises(ValueError):
        sample(lambda **kw: next(rows), lambda: None)


def test_timeout_and_gate():
    calls = []
    def timeout(**kw):
        calls.append(kw)
        raise TimeoutError
    with pytest.raises(PermissionError):
        sample(timeout, lambda: {"refused":"no_session"})
    assert not calls
    with pytest.raises(TimeoutError):
        sample(timeout, lambda: None)
    assert len(calls) == 1
