import pytest
from n02_history import plateaus


def rows(target, feedback, n=11):
    return [dict(cmd_6=str(target), follower_6=str(feedback),
                 t_follower_reply_ns=str(20_000_000*i)) for i in range(n)]


def test_constant_target_and_median():
    data = rows(2557, 2556, 12)
    data[-1]["follower_6"] = "2559"
    assert list(plateaus(data)) == [(2557, 1)]*2
    assert list(plateaus(rows(2833, 2782))) == [(2833, 51)]


@pytest.mark.parametrize("i,key,value", [
    (3, "cmd_6", "2558"), (4, "follower_6", ""), (4, "follower_6", "8192"),
    (10, "t_follower_reply_ns", "255000000"), (9, "follower_6", "2562")])
def test_reject_broken_window(i, key, value):
    data = rows(2557, 2556)
    data[i][key] = value
    assert not list(plateaus(data))
