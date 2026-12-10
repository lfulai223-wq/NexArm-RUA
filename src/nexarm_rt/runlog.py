"""一次运行一个目录，一条事件流 events.jsonl。格式见 docs/contracts.md。"""

from __future__ import annotations

import fcntl
import hashlib
import json
import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import config

SCHEMA_V = 1
# source_check：不验证的运行放完之后复查取物区域（verify.check_left_source）。和 verify 分开：它不说明放好了
KINDS = ("instruction", "llm_call", "gate", "skill_call", "skill_result", "verify", "source_check", "operator", "fault", "executor")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _git_sha() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(config.REPO), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def tree_hash(root: Path) -> str:
    """库目录里所有 YAML / JSON 的内容哈希：记进 run.yaml，事后能知道这次运行用的是哪一版库。"""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in (".yaml", ".json", ".jsonl"):
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


class RunLog:
    def __init__(self, run_dir: Path) -> None:
        self.dir = Path(run_dir)
        self.run_id = self.dir.name
        self.events = self.dir / "events.jsonl"
        self._state = self.dir / "state.json"

    # ---- 建立和查找 ----
    @classmethod
    def create(cls, backend: str, scene: str, instruction: str | None = None, extra: dict | None = None) -> "RunLog":
        runs = config.runs_dir()
        while True:                       # 同一秒里开了很多次运行时（模拟后端上的评测）四位随机数会撞：撞了就换一个，不报错
            run_id = f"r_{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
            d = runs / run_id
            try:
                (d / "img").mkdir(parents=True)
                break
            except FileExistsError:
                continue
        log = cls(d)
        meta = dict(schema_version=SCHEMA_V, run_id=run_id, created=_now(), backend=backend, scene=scene,
                    instruction=instruction, code=_git_sha(), libraries_hash=tree_hash(config.lib_dir()),
                    machine_hash=hashlib.sha256((config.REPO / "machine.yaml").read_bytes()).hexdigest()[:12], **(extra or {}))
        (d / "run.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False))
        log.save_state({"calls": 0, "motions": 0, "t0_mono_ns": time.monotonic_ns()})
        (runs / "current").write_text(run_id)
        if instruction is not None:
            log.event("instruction", {"text": instruction})
        return log

    @classmethod
    def current(cls) -> "RunLog":
        cur = config.runs_dir() / "current"
        if not cur.exists():
            raise SystemExit("还没有运行：先 rt run start")
        return cls(config.runs_dir() / cur.read_text().strip())

    def meta(self) -> dict:
        return yaml.safe_load((self.dir / "run.yaml").read_text())

    # ---- 状态（游标、计数、绑定）----
    def state(self) -> dict:
        return json.loads(self._state.read_text()) if self._state.exists() else {}

    def save_state(self, s: dict) -> None:
        tmp = self._state.with_suffix(".tmp")
        tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1))
        tmp.replace(self._state)

    def update_state(self, **kw) -> dict:
        s = self.state()
        s.update(kw)
        self.save_state(s)
        return s

    def new_call_id(self) -> str:
        s = self.state()
        s["calls"] = s.get("calls", 0) + 1
        self.save_state(s)
        return f"c_{s['calls']:04d}"

    # ---- 事件 ----
    def event(self, kind: str, payload: dict, call_id: str | None = None, parent: str | None = None) -> dict:
        if kind not in KINDS:
            raise ValueError(f"未知事件类型 {kind}")
        with self.events.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            seq = sum(1 for _ in f) + 1
            ev = dict(v=SCHEMA_V, run_id=self.run_id, seq=seq, t_wall=_now(), t_mono_ns=time.monotonic_ns(),
                      kind=kind, call_id=call_id, parent=parent, payload=payload)
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        return ev

    def read_events(self) -> list[dict]:
        if not self.events.exists():
            return []
        return [json.loads(line) for line in self.events.read_text().splitlines() if line.strip()]
