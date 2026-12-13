"""Validate a stationary observation via an injected position reader. No port setup."""
from statistics import median


def sample(read_positions, check_gate):
    rows = []
    last = None
    for _ in range(64):
        if check_gate() is not None:
            raise PermissionError("sampling gate closed")
        result = read_positions(timeout_s=.05)
        t0, t1 = result.t_request_ns, result.t_reply_ns
        q = tuple(result.positions)
        if len(q) != 6 or not all(0 <= axis <= 4095 for axis in q):
            raise ValueError("invalid joint reading")
        if not 0 < t1-t0 <= 50_000_000 or (last is not None and
                (t0 < last or t1-last > 50_000_000)):
            raise ValueError("invalid timing")
        rows.append((t0, t1, q))
        last = t1
        if len(rows) >= 6 and t0-rows[0][1] >= 200_000_000:
            axes = list(zip(*(row[2] for row in rows)))
            ranges = [max(axis)-min(axis) for axis in axes]
            if max(ranges) > 5:
                raise ValueError("unstable position")
            return dict(feedback_6=median(axes[-1]), ranges=ranges, samples=rows)
    raise ValueError("insufficient observation time")
