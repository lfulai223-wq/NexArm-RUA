"""从 /proc 里读进程：状态、父进程、会话、启动时刻。试验运行器（按会话停 A 组的脚本、认记录里记的那个进程还在不在）
和桥接（认叫起它的进程、试验运行器还在不在）共用。只读 /proc，不 import 这个包里别的模块。"""
from __future__ import annotations

from pathlib import Path


def stat(pid) -> list[str] | None:
    """/proc/<pid>/stat 里进程名后面的那些字段：[0] 状态、[1] 父进程、[2] 进程组、[3] 会话、[19] 启动时刻。读不到就是 None。

    按字节读：内核把进程名截到 15 字节，中英文混着的名字会被截出半个字，按 UTF-8 读整份文件会抛 UnicodeDecodeError
    （第三轮审查复现过：机器上有一个这样的进程，按会话找进程就整个失败，A 组的每次试验都记成出错、到点时停不下脚本）。"""
    try:
        return Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].decode("ascii", "replace").split()
    except (OSError, IndexError, ValueError):
        return None


def ident(pid: int) -> dict:
    st = stat(pid)
    return dict(pid=pid, start=st[19] if st and len(st) > 19 else None)


def alive(proc: dict | None) -> bool:
    """记下来的那个进程还在不在（进程号会被重用，所以连启动时刻一起对）。僵尸不算在。"""
    if not isinstance(proc, dict) or proc.get("start") is None:
        return False
    st = stat(proc.get("pid"))
    return bool(st and len(st) > 19 and st[19] == proc["start"] and st[0] != "Z")


def _all() -> list[tuple[int, list[str]]]:
    out = []
    try:
        names = [p.name for p in Path("/proc").iterdir()]
    except OSError:
        return out
    for n in names:
        if n.isdigit():
            st = stat(n)
            if st and len(st) > 3 and st[0] != "Z":
                out.append((int(n), st))
    return out


def in_session(sid: int) -> list[int]:
    """这个会话里还活着的进程。"""
    return [pid for pid, st in _all() if st[3] == str(sid)]


def children(pid: int) -> list[int]:
    """这个进程直接起的、还活着的子进程。"""
    return [p for p, st in _all() if st[1] == str(pid)]
