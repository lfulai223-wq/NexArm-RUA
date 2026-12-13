import pytest
from n02_calibration import Abort, Virtual, cycle


@pytest.mark.parametrize("opening", [1198, 1202, 1210])
def test_closed_loop(opening):
    io = Virtual()
    io.q = (*io.q[:5], opening)
    park = io.q[:5]
    samples = cycle(io)
    assert samples[0] == (2100, 2095, "close")
    assert [x for x, _, phase in samples if phase == "close"] == list(range(2100, 2201, 10))
    assert samples[-1] == (1198, 1202, "open")
    assert all(q[:5] == park for _, q in io.commands)
    assert all(t2-t1 >= .14999 for (t1, _), (t2, _) in zip(io.commands, io.commands[1:]))
    seq = [opening] + [q[-1] for _, q in io.commands]
    assert min(seq) == 1198 and max(seq) == 2200
    assert all(0 < abs(a-b) <= 10 for a, b in zip(seq, seq[1:]))


@pytest.mark.parametrize("joint,value", [(0, 1450), (5, 1197), (5, 1211), (5, 8192), (5, None)])
def test_no_start(joint, value):
    io = Virtual()
    q = list(io.q)
    q[joint] = value
    io.q = tuple(q)
    with pytest.raises(Abort):
        cycle(io)
    assert not io.commands


def test_obstruction_sweep():
    for stop in range(2090, 2192):
        io = Virtual(stop_at=stop)
        with pytest.raises(Abort):
            cycle(io)
        assert io.commands[-1][1][-1] - stop <= 18
        assert io.commands[-1][1][-1] == max(q[-1] for _, q in io.commands)


@pytest.mark.parametrize("fault", ["drift", "timeout", "unplug", "stop", "sensor", "jump", "baseline"])
def test_fault_no_retry(fault):
    class Broken(Virtual):
        def stopped(self):
            return fault == "stop" and self.q[-1] >= 2095

        def read(self):
            if self.q[-1] >= 2095:
                if fault == "unplug":
                    raise ConnectionError
                if fault == "timeout":
                    self.sleep(.08)
                if fault == "drift":
                    return (self.q[0]+9, *self.q[1:])
                if fault in ("sensor", "jump", "baseline"):
                    return (*self.q[:5], {"sensor": 8192, "jump": 2000, "baseline": 2103}[fault])
            return self.q

    io = Broken()
    with pytest.raises(ConnectionError if fault == "unplug" else Abort):
        cycle(io)
    assert io.commands[-1][1][-1] == 2100


@pytest.mark.parametrize("stop", [2192, 2193, 2194, 2195])
def test_end_residual_can_hide_obstruction(stop):
    # Completing a virtual cycle proves neither free motion nor contact.
    io = Virtual(stop_at=stop)
    assert cycle(io)[10] == (2200, stop, "close")


def test_stop_on_return():
    class ReturnStop(Virtual):
        def stopped(self):
            return len(self.commands) > 100 and self.commands[-1][1][-1] == 2150
    io = ReturnStop()
    with pytest.raises(Abort, match="stop"):
        cycle(io)
    assert io.commands[-1][1][-1] == 2150


def test_lag_then_settle():
    class Lag(Virtual):
        def write(self, q):
            self.old = self.q
            super().write(q)
            self.pending = True

        def read(self):
            self.sleep(.005)
            if getattr(self, "pending", False):
                self.pending = False
                return self.old
            return self.q
    io = Lag()
    assert cycle(io)[-1][-1] == "open"
    assert 38 < io.now() < 40


class LateStart(Virtual):
    # First three readings are from the aborted run. The later timing is synthetic.
    delayed = (1202, 1202, 1205, 1205, 1205)

    def read(self):
        if len(self.commands) == 1:
            return (1194, 1670, 2451, 2823, 1525, next(self.first_reads))
        return self.q

    def write(self, q):
        if not self.commands:
            self.first_reads = iter((1202, 1202, 1202, *self.delayed))
        super().write(q)


def test_delayed_open_start():
    io = LateStart()
    assert cycle(io)[-1][-1] == "open"
    assert len(io.commands) == 201
    assert io.commands[1][0] - io.commands[0][0] >= .44


@pytest.mark.parametrize("tail", [(1202,)*5, (1201,)*5, (1205,1205,1205,1215,1205),
                                  (1202,1202,1202,1205,1205)])
def test_first_step_no_extra_writes(tail):
    io = LateStart()
    io.delayed = tail
    with pytest.raises(Abort):
        cycle(io)
    assert len(io.commands) == 1
