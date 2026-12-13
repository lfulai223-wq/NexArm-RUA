"""Fixed empty-jaw trial using the logged rtgrip cadence up to the standard cap."""
from statistics import median

from nexarm_rt import config
from n02_calibration import BASE, END, OPEN, guard

# Last command and independent post-stop observation, cycle_1797184493876029962.
HOLD = (1194, 1670, 2452, 2823, 1525)
OBSERVED = (1194, 1666, 2448, 2823, 1525)
LAST = 1797184493876029962


def plan(start):
    guard(type(start) is int and OPEN <= start <= 1210, "unexpected opening")
    target = start
    for end, step in ((BASE, 20), (END, 10), (BASE, -10), (OPEN, -20)):
        while target != end:
            target += max(-abs(step), min(abs(step), end-target))
            yield target


def cycle(io):
    begin = io.now()
    park = config.machine()["p2"]["park"]["joints"]

    def gate():
        guard(not io.stopped() and 0 <= io.now()-begin <= 30, "stop or budget")

    def read():
        gate()
        start = io.now()
        q = tuple(io.read())
        gate()
        guard(0 <= io.now()-start <= .05, "late read")
        guard(len(q) == 6 and all(type(v) is int and 0 <= v <= 4095 for v in q), "bad read")
        for ref, limit in ((park, 40), (HOLD, 8), (OBSERVED, 6)):
            guard(all(abs(q[i]-ref[i]) <= limit for i in range(5)), "arm drift")
        return q

    first = read()
    guard(all(abs(first[i]-OBSERVED[i]) <= 2 for i in range(5)), "changed pose")
    guard(abs(first[-1]-1205) <= 3, "changed opening")
    for _ in range(5):
        io.sleep(.04)
        guard(all(abs(a-b) <= 3 for a,b in zip(first, read())), "unstable start")
    checkpoints = []
    last = previous = first[-1]
    for target in plan(last):
        closing = target > last
        fine = max(last, target) > BASE
        guard(OPEN <= target <= END and 0 < abs(target-last) <= (10 if fine else 20), "step")
        guard(abs(target-previous) <= (18 if fine else 45), "lead")
        gate()
        start = io.now()
        io.write((*HOLD, target))
        io.sleep(.06)
        pos = read()[-1]
        guard(abs(target-pos) <= 45 and abs(pos-previous) <= 45, "tracking")
        if abs(target-pos) > 25:
            io.sleep(.15)
            pos = read()[-1]
            guard(abs(target-pos) <= 25 and abs(pos-previous) <= 45, "persistent lag")
        if target >= BASE or target == OPEN:
            # No squeeze or additional write while settling at a checkpoint.
            values = []
            for _ in range(4):
                io.sleep(.08)
                pos = read()[-1]
                guard(abs(pos-target) <= 25, "tracking")
                values.append(pos)
            tail = values[-3:]
            guard(max(tail)-min(tail) <= 5, "unstable")
            guard(all(abs(target-v) <= 8 for v in tail), "residual")
            steady = median(tail)
            if closing and target == BASE:
                guard(abs(steady-2095) <= 5, "baseline")
            if closing and target > BASE:
                guard(5 <= steady-checkpoints[-1][1] <= 15, "no progress")
            checkpoints.append((target, steady, "close" if closing else "open"))
        guard(.059 <= io.now()-start <= .75, "timing")
        last, previous = target, pos
    gate()
    return checkpoints
