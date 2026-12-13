"""Read two historical traces. No hardware imports or motion."""
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]


def describe(values):
    return len(values), min(values), median(values), max(values)


def main():
    old = ROOT.parent / "nexarm-teleop-latency/results/logs/teleop_20261113_052746.csv"
    with old.open() as f:
        rows = list(csv.DictReader(f))
    samples = [(int(row['cmd_6']), int(row['follower_6'])) for row in rows]
    # Skip the first ten samples of each run at the historical maximum command.
    peak = max(c for c, _ in samples)
    indices = [i for i, (c, v) in enumerate(samples) if i >= 10 and c == peak
                and all(j == peak for j, _ in samples[i-10:i])]
    readings = [samples[i][1] for i in indices]
    print(old.name, peak, describe(readings))
    leaders = [int(rows[i]['leader_6']) for i in indices]
    print('leader range', min(leaders), max(leaders))
    for lo in range(min(leaders)//10*10, max(leaders)+1, 10):
        group = [v for x,v in zip(leaders,readings) if lo <= x < lo+10]
        if group:
            print(lo, lo+9, describe(group))
    recent = ROOT / "runs/capture/20261213/demo_n02_043325.joints.txt"
    rows = [line.split() for line in recent.read_text().splitlines()]
    peak = max(int(x[-1]) for x in rows if x[1] == 'w')
    readings = [int(b[-1]) for a, b in zip(rows, rows[1:])
                if a[1] == 'w' and int(a[-1]) == peak and b[1] == 'r']
    print(recent.name, peak, describe(readings))


if __name__ == "__main__":
    main()
