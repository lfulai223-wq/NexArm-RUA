from io import StringIO
import pytest

import n02_port as port
from n02_calibration import Abort, Virtual
from n02_staged import cycle, HOLD, OBSERVED


class Wire(Virtual):
    """Feed framed replies through the project-one parser without opening a port."""
    def __init__(self, protocol):
        super().__init__(start=(*OBSERVED, 1205))
        self.protocol = protocol
        self.frames = []
        self.reply = b""
        self.blocked = False

    def write(self, data):
        proto = self.protocol
        frame, = proto.FrameParser().feed(data)
        self.frames.append(frame)
        if frame.cmd == 97:
            raw = proto.unpack_positions(frame.args)
            assert raw[:5] == [1194, 2400, 2452, 2823, 1525]
            super().write((*self.q[:5], raw[5]))
        else:
            assert frame.cmd == 96 and not frame.args
            q = list(self.q)
            q[1] = 4070-q[1]
            self.reply = proto.build_frame(96, proto.pack_positions(q))
        return len(data)

    def reset_input_buffer(self):
        self.reply = b""

    @property
    def in_waiting(self):
        return len(self.reply)

    def read(self, size):
        packet, self.reply = self.reply[:size], self.reply[size:]
        return packet

    def monotonic(self):
        return self.t


def setup_wire():
    _, _, proto, base = port.driver()
    wire = Wire(proto)
    blocked = lambda: wire.blocked
    p = port.guarded_driver(base, proto, blocked)("offline")
    p._serial = wire
    p._shoulder_c = 4070
    return wire, port.Monitor(p, blocked, StringIO(), wire)


def test_packet_cycle():
    wire, io = setup_wire()
    assert cycle(io)[10] == (2200, 2195, "close")
    assert len(wire.commands) == 111
    assert wire.commands[-1][1][-1] == 1198
    assert len(wire.frames) == 111 + 6 + 111 + 22*4


def test_reject_extra_commands():
    wire, io = setup_wire()
    for cmd in [1, 56, 61, 68, 94, 97, 98]:
        with pytest.raises(Abort):
            io.port.send(cmd)
    q = io.read()
    with pytest.raises(Abort):
        io.write((*HOLD, 2200))
    wire.blocked = True
    with pytest.raises(Abort):
        io.read()
    assert len(wire.frames) == 1


def test_lock(tmp_path):
    with port.exclusive(tmp_path):
        with pytest.raises(BlockingIOError):
            with port.exclusive(tmp_path):
                pytest.fail("duplicate port lock")


def test_no_hardware_by_default(monkeypatch):
    monkeypatch.delenv("RT_ALLOW_HARDWARE", raising=False)
    monkeypatch.setattr(port, "driver", lambda: pytest.fail("driver imported"))
    with pytest.raises(Abort):
        port.live()


def test_stop_before_packet():
    wire, io = setup_wire()
    q = io.read()
    wire.blocked = True
    with pytest.raises(Abort):
        io.write((*HOLD, 1225))
    assert not wire.commands


def test_stale_and_moved():
    wire, io = setup_wire()
    q = io.read()
    wire.sleep(.08)
    with pytest.raises(Abort):
        io.write((*HOLD, 1225))
    assert not wire.commands
    wire, io = setup_wire()
    wire.q = (1204, *wire.q[1:])
    with pytest.raises(Abort):
        cycle(io)
    assert not wire.commands


@pytest.mark.parametrize("block", [1400, 2050, 2085, 2110, 2154, 2185])
def test_staged_obstruction(block):
    wire, io = setup_wire()
    wire.stop_at = block
    with pytest.raises(Abort):
        cycle(io)
    assert wire.commands[-1][1][-1] <= block + (18 if block > 2100 else 45)
    assert max(q[-1] for _, q in wire.commands) == wire.commands[-1][1][-1]


def test_staged_reverse_stop():
    wire, io = setup_wire()
    def blocked():
        return len(wire.commands) > 55 and wire.commands[-1][1][-1] == 2170
    io.stopped = blocked
    with pytest.raises(Abort):
        cycle(io)
    assert wire.commands[-1][1][-1] == 2170


def test_staged_lag_and_hold():
    class Slow(Virtual):
        def write(self, q):
            self.old = self.q
            super().write(q)
            self.late = True

        def read(self):
            if getattr(self, "late", False):
                self.late = False
                return self.old
            return self.q
    io = Slow(start=(*OBSERVED, 1205))
    assert cycle(io)[-1][-1] == "open"
    assert all(q[:5] == HOLD for _, q in io.commands)
    assert [q[-1] for _,q in io.commands][44:55] == list(range(2100,2201,10))
