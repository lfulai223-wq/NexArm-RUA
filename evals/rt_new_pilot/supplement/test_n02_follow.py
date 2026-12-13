import json
from io import StringIO
from types import SimpleNamespace

import pytest
from n02_calibration import Abort
from n02_follow import contact_run, observe, close_fine

HOLD = (2104, 1636, 1722, 2249, 2588)


class Clock:
    t = 0.

    def sleep(self, delay):
        self.t += delay

    def monotonic(self):
        return self.t


def test_wood02_no_delay():
    seq = iter([2279, 2282, 2282, 2286])
    result = observe(2290, 2276, seq.__next__, Clock(), lambda: None)
    assert result.advance and result.reason == "tracking"


@pytest.mark.parametrize("extra,reason", [
    ([2286, 2287, 2287], "caught_up"),
    ([2281]*3, "persistent_lag"),
    ([2280, 2287, 2285], "unresolved"),
    ([2287, 2286, 2281], "unresolved"),
])
def test_wood03_synthetic_continuations(extra, reason):
    seq = iter([2279, 2281, 2285, 2286] + extra)
    result = observe(2290, 2276, seq.__next__, Clock(), lambda: None)
    assert result.reason == reason
    assert result.advance == (reason == "caught_up")


def test_stalled_with_small_residual():
    assert not observe(2290, 2280, lambda: 2283, Clock(), lambda: None).advance


def test_cap_is_final():
    seq = iter([2562, 2564, 2566, 2566, 2567, 2567, 2567])
    assert not observe(2573, 2562, seq.__next__, Clock(), lambda: None).advance


@pytest.mark.parametrize("fault", ["bad", "blocked", "timeout", "read", "reverse", "jump"])
def test_fault_no_next_write(fault):
    clock = Clock()
    writes = []
    seq = [2099, 2101, 2105, 2106]

    def read():
        if seq:
            return seq.pop(0)
        if fault == "timeout":
            clock.sleep(.5)
        if fault == "read":
            raise ConnectionError
        return {"bad": 8192, "jump": 2250}.get(fault, 2106)

    def gate():
        if fault == "blocked" and clock.t > .25:
            raise Abort("stop")

    if fault == "reverse":
        seq[-1] = 2090
    with pytest.raises(ConnectionError if fault == "read" else Abort):
        close_fine(2095, writes.append, read, clock, gate, StringIO())
    assert writes == [2110]


@pytest.mark.parametrize("stop", [2130, 2280, 2540, 3000])
@pytest.mark.parametrize("limit", [2573, 2600])
def test_full_cycle(stop, limit):
    class Port:
        position = 1202

        def read_positions(self, timeout_s):
            return SimpleNamespace(positions=[*HOLD, self.position])

        def write_positions(self, q):
            assert tuple(q[:5]) == HOLD
            self.position = min(stop, max(q[-1]-5, min(self.position, q[-1]+5)))

    port = Port()
    log = StringIO()
    photos = []
    result = contact_run(port, lambda: False, log, Clock(),
                         lambda: photos.append(port.position), HOLD, HOLD, limit=limit)
    rows = [json.loads(row) for row in log.getvalue().splitlines()]
    writes = [q for _, a, q in rows if a == "sent"]
    assert max(writes) == min(limit, stop+10)
    assert len(photos) == 1 and writes[-1] == 1198
    if stop < 2573:
        assert result.reason == "persistent_lag"
        assert len(result.readings) == 7
        assert writes.count(result.target) == 1


@pytest.mark.parametrize("stop, expected", [(2565,2573), (2573,2583), (2582,2593), (2586,2600), (3000,2600)])
def test_short_checkpoint(stop, expected):
    writes = []
    def read():
        return min(writes[-1]-5, stop)
    result = close_fine(2095, writes.append, read, Clock(), lambda: None, StringIO(), limit=2600)
    assert writes[-1] == result.target == expected
    assert 2573 in writes
    if stop == 2565:
        assert result.reason == "no_progress"


def test_refuse_unsupported_limit():
    with pytest.raises(Abort, match="unknown trial limit"):
        contact_run(None, None, None, Clock(), None, HOLD, HOLD, limit=2601)
