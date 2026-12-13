"""Offline N02 empty-jaw commissioning rehearsal. No serial or real motion CLI."""
import argparse
import json
from statistics import median

from nexarm_rt import config

BASE = 2100
END = 2200
STEP = 10
PERIOD = 0.15
OPEN = 1198


class Abort(RuntimeError):
    pass


def guard(condition, reason):
    if not condition:
        raise Abort(reason)


def plan(start):
    guard(type(start) is int and OPEN <= start <= 1210, "unexpected opening")
    for end in (BASE, END, OPEN):
        direction = 1 if start < end else -1
        while start != end:
            start += direction * min(STEP, abs(end-start))
            yield start


def cycle(io):
    """One virtual out-and-back. Never issue a recovery command after a fault."""
    begin = io.now()
    park = config.machine()["p2"]["park"]["joints"]
    guard(len(park) == 5, "park missing")

    def gate():
        guard(not io.stopped(), "stop")
        guard(0 <= io.now()-begin < 55, "time budget")

    def read():
        gate()
        before = io.now()
        q = tuple(io.read())
        gate()
        guard(0 <= io.now()-before <= .05, "late read")
        guard(len(q) == 6 and all(type(x) is int and 0 <= x <= 4095 for x in q), "bad read")
        guard(all(abs(x-y) <= 40 for x, y in zip(q, park)), "outside park")
        return q

    first = read()
    hold = first[:5]
    for _ in range(5):
        io.sleep(.04)
        guard(all(abs(a-b) <= 3 for a, b in zip(first, read())), "unstable start")
    checkpoints = []
    last = first[-1]
    previous = last
    closing = True
    for target in plan(last):
        gate()
        guard(OPEN <= target <= END and 0 < abs(target-last) <= STEP, "step")
        guard(abs(target-previous) <= 18, "lead")
        sent = io.now()
        io.write((*hold, target))
        values = []
        for _ in range(3):
            io.sleep(PERIOD/3)
            q = read()
            guard(all(abs(a-b) <= 8 for a, b in zip(hold, q)), "arm drift")
            guard(abs(target-q[-1]) <= 20 and abs(previous-q[-1]) <= 20, "tracking")
            values.append(q[-1])
        guard(PERIOD-1e-6 <= io.now()-sent <= .32, "step timing")
        # Only for the first 10-count step from open. A slow initial response
        # earns one read-only observation window, never another position write.
        if last == first[-1] and closing and 8 < abs(values[-1]-target) <= STEP:
            for _ in range(5):
                io.sleep(.06)
                q = read()
                guard(all(abs(a-b) <= 8 for a, b in zip(hold, q)), "arm drift")
                guard(previous <= q[-1] <= target+8, "initial direction")
                values.append(q[-1])
            guard(io.now()-sent <= .75, "initial timing")
            guard(all(abs(v-target) <= 8 for v in values[-3:]), "initial residual")
            guard(max(values[-3:])-min(values[-3:]) <= 5, "unstable")
        guard(abs(values[-1]-target) <= 8, "residual")
        if target >= BASE or target == OPEN:
            # Wait without further commands. The first three reads can be transient.
            settled = []
            for _ in range(3):
                io.sleep(.08)
                q = read()
                guard(all(abs(a-b) <= 8 for a, b in zip(hold, q)), "arm drift")
                guard(abs(q[-1]-target) <= 8, "residual")
                settled.append(q[-1])
            guard(io.now()-sent <= .72, "settle timing")
            guard(max(settled)-min(settled) <= 5, "unstable")
            pos = median(settled)
            if closing and target == BASE:
                guard(abs(pos-2095) <= 5, "baseline")
            if closing and target > BASE:
                guard(5 <= pos-checkpoints[-1][1] <= 15, "no progress")
            checkpoints.append((target, pos, "close" if closing else "open"))
            if target == END:
                closing = False
            previous = settled[-1]
        else:
            previous = values[-1]
        last = target
    gate()
    return checkpoints


class Virtual:
    """Synthetic feedback with a direction-dependent deadband."""
    def __init__(self, start=(1194, 1674, 2455, 2823, 1525, 1202), stop_at=None):
        self.t = 0.
        self.q = start
        self.stop_at = stop_at
        self.commands = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def stopped(self):
        return False

    def read(self):
        return self.q

    def write(self, q):
        self.commands.append((self.t, q))
        value = max(q[-1]-5, min(self.q[-1], q[-1]+4))
        if self.stop_at is not None:
            value = min(value, self.stop_at)
        self.q = (*self.q[:5], value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.parse_args()
    io = Virtual()
    result = cycle(io)
    print(json.dumps(dict(simulation=True, writes=len(io.commands), seconds=round(io.t, 2),
                          checkpoints=result, lift=False, contact="unknown", real_motion=False)))


if __name__ == "__main__":
    main()
