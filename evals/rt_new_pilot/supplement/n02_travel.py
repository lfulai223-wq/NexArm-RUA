"""Paired empty/loaded N02 replay. No hardware entry point or lift decision."""
from dataclasses import dataclass
from statistics import median

BASE = 2100
VIRTUAL_END = 2600


@dataclass(frozen=True)
class Frame:
    target: int
    empty: tuple
    loaded: tuple


def assess(frames, *, object_id, between_fingers):
    """Consume aligned virtual steps lazily. Stop consuming on the first anomaly."""
    if object_id != "n02":
        return "keep_existing_policy"
    previous = []
    expected = BASE
    for frame in frames:
        if type(frame.target) is not int or frame.target != expected or expected > VIRTUAL_END:
            return "invalid_step"
        # Each burst contains the transient followed by three settled samples.
        for series in (frame.empty, frame.loaded):
            if len(series) != 4 or any(type(q) is not int or not 0 <= q <= 4095 for q in series):
                return "invalid_read"
            if max(series[1:]) - min(series[1:]) > 5:
                return "unsettled"
        ref, pos = (median(series[1:]) for series in (frame.empty, frame.loaded))
        if not -8 <= expected - ref <= 8:
            return "invalid_reference"
        if previous and not 5 <= ref - previous[-1][0] <= 15:
            return "invalid_reference"
        if previous and not -3 <= pos - previous[-1][1] <= 15:
            return "unexpected_motion"
        if expected - pos > 35 or pos - ref > 8:
            return "unexpected_motion"
        if ref - pos >= 16:
            if len(previous) < 2:
                return "early_obstruction"
            if abs(pos - previous[-2][1]) > 5:
                return "unresolved_motion"
            return "contact_candidate" if between_fingers is True else "unverified_obstruction"
        previous.append((ref, pos))
        if expected == VIRTUAL_END:
            return "no_confirmed_contact"
        expected += 10
    return "incomplete"


def virtual_frames(stop, *, bias=5, transient=22):
    for target in range(BASE, VIRTUAL_END + 1, 10):
        ref = target - bias
        pos = ref if stop is None else min(stop, ref)
        yield Frame(target, (ref-transient, ref, ref, ref), (pos-transient, pos, pos, pos))


def sensitivity():
    """Reproducible synthetic sensitivity check, not a physical accuracy estimate."""
    from collections import Counter
    from random import Random
    rng = Random(42)

    def noisy(stop):
        for frame in virtual_frames(stop):
            bursts = [tuple(q + rng.randint(-2, 2) for q in series)
                      for series in (frame.empty, frame.loaded)]
            yield Frame(frame.target, *bursts)

    def sweep(stops):
        return Counter(assess(noisy(stop), object_id="n02", between_fingers=True)
                       for stop in stops)

    return {"empty": sweep([None]*1000), "stops": sweep(range(2120, 2571))}


if __name__ == "__main__":
    print(sensitivity())
