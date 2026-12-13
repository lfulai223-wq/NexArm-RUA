"""Check individual N02 residual gates against the 12 fixed-lookahead batch2 replays."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

LOGS = Path(__file__).resolve().parents[4] / "nexarm-teleop-latency/results/logs/batch2"


def plateaus(rows):
    window = []
    for row in rows:
        if not row["follower_6"] or not row["cmd_6"]:
            window.clear()
            continue
        target = int(row["cmd_6"])
        pos = int(row["follower_6"])
        t = int(row["t_follower_reply_ns"])
        if target <= 2100 or not 0 <= pos <= 4095:
            window.clear()
            continue
        if window and (target != window[-1][0] or not 0 < t-window[-1][2] <= 50_000_000):
            window.clear()
        window.append((target, pos, t))
        window = window[-11:]
        if len(window) < 11 or t-window[0][2] < 180_000_000:
            continue
        tail = [q for _, q, _ in window[-3:]]
        if max(tail)-min(tail) <= 5:
            yield target, target-median(tail)


def summarize(files):
    groups = defaultdict(list)
    for path in files:
        with path.open() as f:
            for target, error in plateaus(csv.DictReader(f)):
                groups[target].append((path.name, error))
    for target, group in sorted(groups.items()):
        errors = [error for _, error in group]
        yield (target, len(set(name for name, _ in group)), len(group),
               min(errors), median(errors), max(errors),
               sum(abs(e) <= 8 for e in errors), sum(e > 25 for e in errors))


if __name__ == "__main__":
    files = sorted(LOGS.glob("replay_la[0-9]*.csv"))
    if len(files) != 12:
        raise ValueError("expected 12 fixed-lookahead batch2 files")
    print("target files windows min median max in_reference over_25")
    for row in summarize(files):
        print(*row)
