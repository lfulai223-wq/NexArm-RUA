"""One fixed N02 empty-jaw cycle. No torque, mode, retries or recovery commands."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from nexarm_rt import config, bridge
from n02_calibration import cycle, guard, plan, Virtual


def driver():
    project = config.REPO.parent / "nexarm-teleop-latency"
    sys.path.insert(0, str(project))
    sys.path.append(str(project/".venv/lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"))
    from nexarm_teleop import FOLLOWER_PORT, follower_fix, protocol
    from nexarm_teleop.driver import NexArmPort
    return FOLLOWER_PORT, follower_fix, protocol, NexArmPort


@contextmanager
def exclusive(root):
    with (root / "follower_port.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Monitor:
    def __init__(self, port, blocked, log, clock=time):
        self.port, self.stopped, self.log = port, blocked, log
        self.sleep, self.now = clock.sleep, clock.monotonic
        self.origin = self.expected = self.last = None

    def record(self, action, q):
        self.log.write(json.dumps([self.now(), action, q])+"\n")
        self.log.flush()

    def read(self):
        guard(not self.stopped(), "stop")
        q = tuple(self.port.read_positions(timeout_s=.045).positions)
        self.last_read = self.now()
        self.record("read", q)
        if self.origin is None:
            guard(len(q) == 6 and all(abs(x-y) <= 6 for x, y in
                  zip(q[:5], (1194, 1674, 2455, 2823, 1525))), "changed since observation")
            self.origin = q
            self.expected = plan(q[-1])
        return q

    def write(self, q):
        guard(q[:5] == self.origin[:5] and q[-1] == next(self.expected, None), "off plan")
        self.record("intent", q)
        now = self.now()
        guard(0 <= now-self.last_read <= .05, "stale read")
        guard(self.last is None or .149 <= now-self.last <= .75, "write timing")
        guard(not self.stopped(), "stop")
        self.port.write_positions(q)
        self.last = now
        self.record("sent", q)


def guarded_driver(base, protocol, blocked):
    class Port(base):
        def send(self, cmd, args=b""):
            guard((cmd == 96 and not args) or (cmd == 97 and len(args) == 12), "command")
            guard(not blocked(), "stop")
            return super().send(cmd, args)

        def request(self, *args, **kwargs):
            reply, t0, t1 = super().request(*args, **kwargs)
            guard(reply.cmd == 96 and len(reply.args) == 12, "position packet")
            raw = protocol.unpack_positions(reply.args)
            guard(all(0 <= p <= 4095 for p in raw), "raw position")
            return reply, t0, t1
    return Port


def live():
    guard(config.backend_name() == "p2" and config.hardware_allowed(), "hardware disabled")
    guard(config.runs_dir() == config.REPO/"runs", "unexpected runs directory")
    machine = config.machine()
    guard(machine["p2"]["follower_shoulder_flipped"] is True and
          machine["p2"]["park"]["joints"] == [1192,1680,2485,2824,1525], "machine changed")
    guard(not subprocess.check_output(["git", "status", "--porcelain"], cwd=config.REPO), "dirty tree")
    path, fix, protocol, base = driver()
    guard(fix.shoulder_c(path) == 4070, "shoulder")
    parent = os.getppid()

    def blocked():
        return (parent != os.getppid() or bridge.stop_file().exists() or
                bridge.lease_file().exists() or bridge.session_file().exists() or
                os.path.realpath(path) != "/dev/ttyUSB1")

    with exclusive(config.runs_dir()):
        guard(not blocked(), "stop, session or device")
        dest = config.runs_dir() / "n02_travel_20261213" / f"cycle_{time.time_ns()}.jsonl"
        print(dest, flush=True)
        with dest.open("x") as log, guarded_driver(base, protocol, blocked)(path) as port:
            guard(port._shoulder_c == 4070, "shoulder")
            io = Monitor(port, blocked, log)
            io.record("start", {"epoch": time.time(), "port": path})
            try:
                result = cycle(io)
            except BaseException as exc:
                io.record("aborted", repr(exc))
                raise
            io.record("finished", result)
            return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--supervised-empty-2200", action="store_true")
    args = parser.parse_args()
    print(json.dumps(cycle(Virtual()) if args.dry_run else live()))
