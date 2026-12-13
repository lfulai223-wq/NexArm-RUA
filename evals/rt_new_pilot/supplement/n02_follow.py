"""N02 wood trials: distinguish temporary following error from persistent lag.

This module does not open a serial port. The caller supplies a monitored device.
"""
from dataclasses import dataclass
import json
from statistics import median

from n02_calibration import guard

LIMIT = 2573
TRIAL_LIMIT = 2600
STEP = 10
PERIOD = .06


@dataclass(frozen=True)
class Check:
    target: int
    readings: tuple
    reason: str

    @property
    def advance(self):
        return self.target < LIMIT and self.reason in ("tracking", "caught_up")


def settled(target, previous, samples):
    tail = samples[-3:]
    return (len(tail) == 3 and max(tail) - min(tail) <= 5
            and all(abs(target - q) <= 8 for q in tail)
            and (target == LIMIT or median(tail) - previous >= 5))


def observe(target, previous, read, clock, gate):
    """One 4-frame window, then up to 3 fresh reads at the same target, no writes."""
    start = clock.monotonic()
    samples = []

    def collect(n):
        for _ in range(n):
            gate()
            clock.sleep(PERIOD)
            gate()
            value = read()
            gate()
            guard(type(value) is int and 0 <= value <= 4095, "invalid feedback")
            guard(abs(target-value) <= 21 and abs(value-previous) <= 20, "tracking fault")
            samples.append(value)

    collect(4)
    guard(clock.monotonic()-start <= .5, "initial timeout")
    if settled(target, previous, samples):
        return Check(target, tuple(samples), "tracking")
    # Never wait on obvious reverse motion or overshoot.
    guard(all(previous-3 <= x <= target+8 for x in samples[-3:]), "reverse or overshoot")
    collect(3)
    guard(clock.monotonic()-start <= .8, "recheck timeout")
    tail = samples[-3:]
    if settled(target, previous, tail):
        reason = "caught_up"
    elif max(tail)-min(tail) <= 5 and all(target-q > 8 for q in tail):
        reason = "persistent_lag"
    else:
        reason = "unresolved"
    return Check(target, tuple(samples), reason)


def close_fine(previous, send, read, clock, gate, log, *, limit=LIMIT):
    """Caller has established the 2100 baseline. Only advance on positive evidence."""
    guard(2090 <= previous <= 2100, "baseline")
    target = 2100
    guard(type(limit) is int and limit in (LIMIT, TRIAL_LIMIT), "unknown trial limit")
    while target < limit:
        gate()
        target = min(LIMIT if target < LIMIT else limit, target + STEP)
        guard(0 < target - previous <= 18, "lead")
        send(target)
        result = observe(target, previous, read, clock, gate)
        log.write(json.dumps([clock.monotonic(), result.reason, result.readings]) + "\n")
        if target == limit or result.reason not in ("tracking", "caught_up"):
            return result
        # 2570 -> 2573 is a short step. Never extend on a static reading,
        # even if the residual alone is inside the original tolerance.
        if target == LIMIT and min(result.readings[-3:]) <= previous:
            log.write(json.dumps([clock.monotonic(), "no_progress", target]) + "\n")
            return Check(target, result.readings, "no_progress")
        previous = result.readings[-1]


def contact_run(port, blocked, log, clock, snap, hold, origin, *, limit=LIMIT):
    """Single in-place attempt. Preserve the original approach and release cadence."""
    guard(type(limit) is int and limit in (LIMIT, TRIAL_LIMIT), "unknown trial limit")
    start = clock.monotonic()
    guard(len(hold) == len(origin) == 5 and
          all(abs(x-y) <= 8 for x, y in zip(hold, origin)), "initial pose")

    def gate():
        guard(not blocked() and 0 <= clock.monotonic()-start < 35, "stop or time budget")

    def read():
        gate()
        t = clock.monotonic()
        q = port.read_positions(timeout_s=.045).positions
        gate()
        guard(clock.monotonic()-t <= .05 and len(q) == 6 and
              all(type(x) is int and 0 <= x <= 4095 for x in q) and
              all(abs(x-y) <= 6 for x, y in zip(q, origin)), "pose or timeout")
        log.write(json.dumps([clock.monotonic(), "read", q])+"\n")
        return q[-1]

    def send(target):
        gate()
        guard(1198 <= target <= limit, "outside trial range")
        port.write_positions([*hold, target])
        log.write(json.dumps([clock.monotonic(), "sent", target])+"\n")

    pre = [read() for _ in range(6)]
    guard(all(1190 <= x <= 1210 for x in pre) and max(pre)-min(pre) <= 5, "opening")
    c = pre[-1]
    while c < 2100:
        c = min(2100, c + 20)
        send(c)
        clock.sleep(.06)
        p = read()
        guard(abs(c-p) <= 45, "tracking")
        if abs(c-p) > 25:
            clock.sleep(.15)
            guard(abs(c-read()) <= 25, "approach stalled")
    clock.sleep(.4)
    pre = [read() for _ in range(4)]
    guard(all(2090 <= x <= 2100 for x in pre) and max(pre)-min(pre) <= 5, "baseline")
    result = close_fine(pre[-1], send, read, clock, gate, log, limit=limit)
    target = result.target
    gate()
    snap()
    pos = read()
    guard(abs(pos-target) <= 22, "after image tracking")
    while target > 2100:
        target = max(2100, target-10)
        guard(abs(pos-target) <= 25, "opening lead")
        send(target)
        clock.sleep(.10)
        pos = read()
        guard(abs(target-pos) <= 25, "opening tracking")
        if abs(target-pos) > 10:
            clock.sleep(.15)
            pos = read()
            guard(abs(target-pos) <= 10, "opening stall")
    clock.sleep(.25)
    guard(abs(read()-2100) <= 10, "return to standard range")
    while target > 1198:
        target = max(1198, target-20)
        send(target)
        clock.sleep(.08)
        pos = read()
        guard(abs(pos-target) <= 45, "opening lag")
        if abs(pos-target) > 25:
            clock.sleep(.15)
            guard(abs(read()-target) <= 25, "opening fault")
    clock.sleep(.35)
    guard(abs(read()-1198) <= 10, "final open")
    return result
