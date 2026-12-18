#!/usr/bin/env python3
"""存档定位帧的离线回放（只读）：把 runs/ 里每一次真机 rtlocate 和它存下的原图配起来，用现在的定位器（或它的一个变体）重跑，和当时记下的结果比。

    .venv/bin/python scripts/replay_locate.py                                   # 清单 + 复现率，只打印
    .venv/bin/python scripts/replay_locate.py --param AREA=[300,12000]          # 变体对基线：哪些帧的结果变了
    .venv/bin/python scripts/replay_locate.py --appearance toner=/tmp/two.npz   # 变体换一件物体的外观（比如只用两张照片登记的）
    .venv/bin/python scripts/replay_locate.py --todo                            # 还没有人标真值的帧，先标哪些
    .venv/bin/python scripts/replay_locate.py --out runs/analysis/replay.json   # 把全部结果写成 JSON（不给 --out 什么都不写）

三件事要分清：
  1. 复现率 = 现在的定位器在存档帧上和当时记下的结果一不一样。它量的是 JPEG 压缩（定位是在压缩之前的画面上做的）、库文件和代码这些天的变化，
     **不是准确率**：当时的结果本身对不对，这里不知道。
  2. 准确率要人标的真值（evals/locate_replay/labels.jsonl，格式见那里的 README.md）。没标的帧不算分，这个脚本不替人标。
  3. 弱标注（records/grasps.jsonl 里那次运行抓住没有、事后标的夹错物体）只当提示列出来，不当真值。

每一帧重放要的输入和它们的来历（记在清单每一行的 inputs 里）：
  原图      rtlocate 结果里的 raw。同一秒里两次定位写的是同一个文件名，前一次的图被盖掉了，那一次不能重放。
  对齐矩阵  新结果里有 affine；旧结果没有，align_source 是 cache 时用那次运行自己的 p2/calibration/stand_camera.json（启动器当时读的就是它）。
  空桌面    新结果里有哈希。旧结果按"拍摄时刻"往回找：rt capture empty --replace 把旧照片改名成 empty_<区域>.<它自己的拍摄时刻>.png，
            现在这张的拍摄时刻在 empty_<区域>.json 里（库目录是拷出来的时候文件时间不可信）；git 历史里那份记录的各个版本也算。
            那一刻生效的 = 拍摄 / 记录时刻不晚于它的最新一张。照片被手动换过又没有当场的记录时（记录和按文件排的时间线对不上），
            换的时刻不知道，那一段标成"可能变了"，不装作知道。
  外观      新结果里有哈希。旧结果只能看文件时间：命令里那个文件在那次调用之后没改过就用它，改过就只有现在这份。

可信度分四档：A 输入都有当时记下的哈希并且对上了；B 没有哈希，但每一项输入都有独立的依据（文件时间、拍摄时刻、那次运行自己的标定文件）；
C 至少一项输入可能已经不是当时那份；D 不能重放（写明缺什么）。B 档的依据是文件时间和文件名，不是证明：原样拷回去的旧文件看不出来。

只读：不写 runs/、不写库、不碰硬件；用到的 git 命令只有 log 和 show。假硬件（p2/ 里有 fake_* 文件）的运行跳过。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from nexarm_rt import config, register

LABELS = config.REPO / "evals" / "locate_replay" / "labels.jsonl"
CLASSES = {"A": "A 哈希对上", "B": "B 按时间和文件还原", "C": "C 输入可能变了", "D": "D 不能重放"}
EMPTY_HOW = {"hash": "哈希对上", "unchanged": "命令里的文件，之后没换过", "as_of": "按拍摄时刻找回的旧照片", "uncertain": "时间线上有没记录的替换",
             "current_only": "只有现在这张", "changed": "哈希对不上，只有现在这张", "missing": "没有"}
CENTER_TOL = 3.0        # 复现：中心（基准画面像素）差在这以内算同一处。Claude 定的：JPEG 压缩带来的差预期在 1 px 上下
LABEL_TOL = 10.0        # 对真值：中心（原图像素）差在这以内算找对。Claude 定的：人点的中心本身有几个像素的出入
COPY_SLACK_S = 120      # 现在这张空桌面照片的文件时间比记录的拍摄时刻晚这么多秒以上：它是后来拷进来的，不是在这里拍的


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _ts(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def _fmt(t: float | None) -> str:
    return "?" if t is None else f"{datetime.fromtimestamp(t):%m-%d %H:%M:%S}"


# ---- git 历史里的旧版本（只读；只认和这份代码同一个仓库的文件）----
_GIT: dict = {}


def _git(*args: str) -> bytes | None:
    try:
        r = subprocess.run(["git", "-C", str(config.REPO), *args], capture_output=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def git_versions(path: Path) -> list[bytes]:
    """这个文件在 git 历史里出现过的各个版本的内容（新的在前）。不在这个仓库里、没被跟踪过就是空的。
    文件在主工作区、脚本在工作树里跑也能查：它们是同一个仓库，历史是一份。"""
    path = Path(path).resolve()
    if path in _GIT:
        return _GIT[path]
    out: list[bytes] = []
    top = next((d for d in path.parents if (d / ".git").exists()), None)
    common = _git("rev-parse", "--path-format=absolute", "--git-common-dir")
    if top is not None and common is not None:
        g = top / ".git"
        if g.is_file():                                        # 工作树：.git 是一行 gitdir: <仓库>/.git/worktrees/<名字>
            g = Path(g.read_text().split(":", 1)[1].strip()).parents[1]
        if g.resolve() == Path(common.decode().strip()).resolve():
            rel = path.relative_to(top).as_posix()
            for h in (_git("log", "--format=%H", "--", rel) or b"").decode().split():
                blob = _git("show", f"{h}:{rel}")
                if blob is not None and blob not in out:
                    out.append(blob)
    _GIT[path] = out
    return out


# ---- 空桌面照片：那一刻生效的是哪一张 ----
_EMPTY: dict = {}


def _empty_timeline(path: Path, runs: Path) -> dict:
    """命令里的空桌面照片路径 → 它所在目录的时间线：files [(拍摄时刻, sha, 文件)]、records [(记录时刻, sha)]、pool {sha: 文件}、
    doubt [(从, 到, 原因)]（这几段里生效的是哪一张说不准）。"""
    key = (path, runs)
    if key in _EMPTY:
        return _EMPTY[key]
    region = path.stem.split("_", 1)[1]
    files, records, pool, doubt = [], [], {}, []
    for b in sorted(path.parent.glob(f"empty_{region}.*.png")):
        m = re.fullmatch(rf"empty_{region}\.(\d{{8}}_\d{{6}})", b.stem)
        if m:
            s = sha256(b)
            files.append((datetime.strptime(m.group(1), "%Y%m%d_%H%M%S").timestamp(), s, b))
            pool.setdefault(s, b)
    metas = []
    meta_p = path.with_suffix(".json")
    for blob in ([meta_p.read_bytes()] if meta_p.exists() else []) + git_versions(meta_p):
        try:
            m = json.loads(blob)
            metas.append(m)
            records.append((_ts(m["recorded"]), m["sha256"]))
        except (ValueError, KeyError, TypeError):
            continue
    if path.exists():
        s, mt = sha256(path), path.stat().st_mtime
        pool.setdefault(s, path)
        rec = next((m for m in metas if m.get("sha256") == s), None)
        shot = _ts(rec.get("captured") or rec["recorded"]) if rec else mt          # 有记录就信记录里的拍摄时刻，不信文件时间
        files.append((shot, s, path))
        if rec and mt - shot > COPY_SLACK_S:
            # 现在这张是后来拷进来的：拷进来之前这个路径上是哪一张、有没有留备份，都不知道
            prev = max((t for t, _, f in files if f != path), default=float("-inf"))
            doubt.append((prev, mt, f"现在这张是 {_fmt(mt)} 拷进来的（拍摄 {_fmt(shot)}），之前这个路径上是哪一张没有记录"))
    # 照片的出处也能当来源：记录里的 source_photo、采集目录里拍下来的那些
    extra = [Path(m["source_photo"]) for m in metas if m.get("source_photo")] + sorted(runs.glob(f"capture/*/img/*_empty_{region}.png"))
    for p in extra:
        p = p if p.is_absolute() else runs.parent / p
        if p.exists():
            pool.setdefault(sha256(p), p)
    files.sort(key=lambda e: e[0])
    records = sorted(set(records))
    for rt_, rs in records:
        before = [e for e in files if e[0] <= rt_]
        if not before or before[-1][1] != rs:
            # 记录说这时装着的是另一张：照片被换过，按文件排的时间线上看不出是哪一刻换的
            doubt.append((before[-1][0] if before else float("-inf"), rt_,
                          f"{_fmt(rt_)} 的记录和按拍摄时刻排的时间线对不上：这之前照片被换过，换的时刻没有记录"))
    _EMPTY[key] = dict(files=files, records=records, pool=pool, doubt=doubt)
    return _EMPTY[key]


def empty_as_of(path: Path, t: float, runs: Path, want_sha: str | None = None) -> dict:
    """那次调用（时刻 t）用的空桌面照片 → {path, sha256, how, why}。how 见 EMPTY_HOW。"""
    path = Path(path)
    tl = _empty_timeline(path, runs)
    cur = sha256(path) if path.exists() else None
    if want_sha:
        if want_sha in tl["pool"]:
            return dict(path=str(tl["pool"][want_sha]), sha256=want_sha, how="hash", why="结果里记的哈希")
        if cur is None:
            return dict(path=None, sha256=None, how="missing", why="结果里记了哈希，找不到那一张，命令里的文件也没有了")
        return dict(path=str(path), sha256=cur, how="changed", why="结果里记了哈希，找不到那一张；用的是现在这张")
    ev = [(T, s, "file") for T, s, _ in tl["files"] if T <= t] + [(T, s, "record") for T, s in tl["records"] if T <= t]
    if not ev:
        if cur is None:
            return dict(path=None, sha256=None, how="missing", why="没有不晚于那次调用的照片，命令里的文件也没有了")
        return dict(path=str(path), sha256=cur, how="current_only", why="没有不晚于那次调用的照片或记录；用的是现在这张")
    T, s, kind = max(ev, key=lambda e: (e[0], e[2] == "record"))
    if s not in tl["pool"]:
        if cur is None:
            return dict(path=None, sha256=None, how="missing", why=f"{_fmt(T)} 的记录指的那一张找不到了")
        return dict(path=str(path), sha256=cur, how="current_only", why=f"{_fmt(T)} 的记录指的那一张找不到了；用的是现在这张")
    got = dict(path=str(tl["pool"][s]), sha256=s)
    for lo, hi, why in tl["doubt"]:
        if lo <= t < hi:
            return dict(got, how="uncertain", why=why)
    basis = "记录" if kind == "record" else "拍摄时刻"
    if s == cur:
        return dict(got, how="unchanged", why=f"按{basis}（{_fmt(T)}）：就是命令里那个文件，之后没换过")
    return dict(got, how="as_of", why=f"按{basis}（{_fmt(T)}）：那之后重拍过，用的是当时那一张")


def npz_as_of(path: Path, t: float, want_sha: str | None = None) -> dict:
    """那次调用用的外观文件 → {path, sha256, how, why, git（旧版本在 git 里时是第几个版本）}。how：hash / unchanged / changed / missing。"""
    path = Path(path)
    if not path.exists():
        return dict(path=None, sha256=None, how="missing", why="文件没有了")
    cur = sha256(path)
    if want_sha:
        if want_sha == cur:
            return dict(path=str(path), sha256=cur, how="hash", why="结果里记的哈希")
        for i, blob in enumerate(git_versions(path)):
            if hashlib.sha256(blob).hexdigest() == want_sha:
                return dict(path=str(path), sha256=want_sha, how="hash", why="结果里记的哈希（git 历史里的旧版本）", git=i)
        return dict(path=str(path), sha256=cur, how="changed", why="结果里记了哈希，现在的文件和 git 历史里都对不上；用的是现在这份")
    mt = path.stat().st_mtime
    if mt <= t:
        return dict(path=str(path), sha256=cur, how="unchanged", why=f"文件时间 {_fmt(mt)} 早于那次调用")
    return dict(path=str(path), sha256=cur, how="changed", why=f"文件在那次调用之后改过（{_fmt(mt)}）；用的是现在这份")


_APP: dict = {}


def load_app(inp: dict) -> dict:
    key = (inp["path"], inp.get("git"))
    if key not in _APP:
        _APP[key] = dict(np.load(inp["path"]) if inp.get("git") is None else np.load(io.BytesIO(git_versions(Path(inp["path"]))[inp["git"]])))
    return _APP[key]


# ---- 清单 ----
def _rows(log: Path) -> list[dict]:
    out = []
    for n, line in enumerate(log.read_text().splitlines(), 1):
        try:
            c = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(c, dict) and isinstance(c.get("words"), list) and c["words"]:
            out.append(dict(c, _line=n))
    return out


def _affine(c: dict, p2: Path, rows: list[dict]) -> dict:
    r = c.get("result") or {}
    if r.get("affine"):
        return dict(value=r["affine"], how="result", why="结果里记的")
    if r.get("align_source") != "cache":
        return dict(value=None, how="missing", why=f"对齐来源是 {r.get('align_source')}，矩阵是当场从大图算的，没存")
    cache = p2 / "calibration" / "stand_camera.json"
    if cache.exists():
        try:
            A = json.loads(cache.read_text())["A"]
        except (ValueError, KeyError):
            A = None
        if A is not None:
            late = cache.stat().st_mtime > c["t"]
            return dict(value=A, how="run_cache_changed" if late else "run_cache",
                        why="那次运行自己的 stand_camera.json" + ("，但它在那次调用之后改过" if late else "（缓存对齐读的就是它）"))
    snaps = [x for x in rows if x["words"][0] == "rtsnap" and (x.get("result") or {}).get("affine") and x["result"].get("align_source") == "cache"]
    if snaps:
        x = min(snaps, key=lambda x: abs(x["t"] - c["t"]))
        return dict(value=x["result"]["affine"], how="rtsnap", why=f"同一份命令记录里 {_fmt(x['t'])} 的 rtsnap 报的缓存对齐")
    return dict(value=None, how="missing", why="那次运行的 stand_camera.json 没有了，也没有 rtsnap 报过对齐")


def manifest(runs: Path, include_fake: bool = False) -> list[dict]:
    """runs/ 里每一次 rtlocate → 一行：当时的参数、结果、原图、每项输入的来历、可信度。只读。"""
    runs = Path(runs)
    frames = []
    for log in sorted(runs.rglob("p2/commands.jsonl")):
        p2 = log.parent
        if any(p2.glob("fake_*")) and not include_fake:
            continue                                            # 假串口假相机的运行：画面是测试给的图，不算存档
        run = p2.parent.relative_to(runs).as_posix()
        meta = {}
        if (p2.parent / "run.yaml").exists():
            import yaml

            meta = yaml.safe_load((p2.parent / "run.yaml").read_text()) or {}
        rows = _rows(log)
        for c in rows:
            if c["words"][0] != "rtlocate":
                continue
            w, r, t = c["words"], c.get("result") or {}, float(c["t"])
            arg = lambda i, d="": w[i] if len(w) > i else d      # noqa: E731
            empty_p = Path(arg(2))
            raw = None
            if r.get("raw"):
                raw = Path(r["raw"])
                if not raw.exists():                              # 存档整个搬过地方：按相对位置找
                    raw = p2 / "agent_runs" / "img" / raw.name
            fr = dict(id=f"{run}#{raw.name.removesuffix('_locate_raw.jpg')}" if raw else f"{run}#L{c['_line']}",
                      run=run, t=t, time=datetime.fromtimestamp(t).isoformat(timespec="seconds"), line=c["_line"],
                      object=Path(arg(1)).parent.name, region=arg(4) or None, empty_region=empty_p.stem.split("_", 1)[-1],
                      split=arg(6, "1") != "0", roi_ref=json.loads(arg(3, "[]") or "[]"), rivals=json.loads(arg(5, "[]") or "[]"),
                      vp_ref=json.loads(arg(7)) if arg(7) else None, bounds=json.loads(arg(8)) if arg(8) else None,
                      appearance=arg(1), empty=arg(2), raw=str(raw) if raw else None,
                      code=meta.get("code"), libraries_hash=meta.get("libraries_hash"), locator_logged=r.get("locator"),
                      logged={k: r.get(k) for k in ("ok", "found", "center_ref", "angle_deg", "pose", "pose_rivals", "split", "thin", "merged",
                                                    "hist_score", "length", "width", "base_ref", "error") if k in r})
            want = r.get("inputs") or {}
            rs = want.get("rivals_sha256") or []
            fr["inputs"] = dict(affine=_affine(c, p2, rows), empty=empty_as_of(empty_p, t, runs, want.get("empty_sha256")),
                                appearance=npz_as_of(Path(arg(1)), t, want.get("appearance_sha256")),
                                rivals=[npz_as_of(Path(p), t, rs[i] if i < len(rs) else None) for i, p in enumerate(fr["rivals"])])
            frames.append(fr)
    last = {}
    for fr in frames:                                           # 同一个原图文件名：只有最后写它的那一次还对得上
        if fr["raw"]:
            last[fr["raw"]] = max(last.get(fr["raw"], 0.0), fr["t"])
    for fr in frames:
        over = bool(fr["raw"]) and last[fr["raw"]] > fr["t"]
        if over:
            fr["id"] = f"{fr['run']}#L{fr['line']}"           # 帧 id 要唯一：这一次的图已经不是它的了，按命令记录的行号叫
            fr["raw_overwritten"] = True
        fr["klass"], fr["reasons"] = _classify(fr, overwritten=over)
    return sorted(frames, key=lambda f: f["t"])


def _classify(fr: dict, overwritten: bool) -> tuple[str, list[str]]:
    i, lg = fr["inputs"], fr["logged"]
    dead = []
    if not lg.get("ok") or "found" not in lg:
        dead.append(f"那次定位没有结果（{lg.get('error') or '命令没返回'}）")
    elif not fr["raw"]:
        dead.append("结果里没有原图（存原图之前的版本）")
    elif not Path(fr["raw"]).exists():
        dead.append("原图文件没有了")
    elif overwritten:
        dead.append("同一秒里后一次定位把这张原图盖掉了")
    if i["affine"]["value"] is None:
        dead.append("对齐矩阵：" + i["affine"]["why"])
    if i["empty"]["how"] == "missing":
        dead.append("空桌面：" + i["empty"]["why"])
    if i["appearance"]["how"] == "missing":
        dead.append("外观：" + i["appearance"]["why"])
    if dead:
        return "D", dead
    doubt = []
    if i["affine"]["how"] == "run_cache_changed":
        doubt.append("对齐矩阵：" + i["affine"]["why"])
    if i["empty"]["how"] in ("uncertain", "current_only", "changed"):
        doubt.append("空桌面：" + i["empty"]["why"])
    for name, x in [(fr["object"], i["appearance"]), *[(Path(p).parent.name, x) for p, x in zip(fr["rivals"], i["rivals"])]]:
        if x["how"] in ("changed", "missing"):
            doubt.append(f"外观 {name}：{x['why']}" + ("（重放时不带这个对手）" if x["how"] == "missing" else ""))
    if doubt:
        return "C", doubt
    hashed = i["affine"]["how"] == "result" and i["empty"]["how"] == "hash" and all(x["how"] == "hash" for x in [i["appearance"], *i["rivals"]])
    return ("A", []) if hashed else ("B", [])


# ---- 重放 ----
def _ap(M: np.ndarray, p) -> np.ndarray:
    return M[:, :2] @ np.asarray(p, float) + M[:, 2]            # 和项目二 vision.apply 一样


def replay(fr: dict, params: dict | None = None, appearances: dict | None = None) -> dict:
    """在这一帧上重跑定位（和启动器 rtlocate 里同样的换算），返回和当时结果同样口径的几项，外加原图像素里的中心 center_px。
    appearances：{物体: .npz 路径}，把这件物体（不管它是要找的还是对手）的外观换成这一份——变体用。"""
    i = fr["inputs"]
    small, empty = cv2.imread(fr["raw"]), cv2.imread(i["empty"]["path"])
    if small is None or empty is None:
        return dict(error="原图或空桌面照片读不出来")

    def app_of(name: str, inp: dict) -> dict:
        if appearances and name in appearances:
            return load_app(dict(path=str(appearances[name])))
        return load_app(inp)

    A = np.array(i["affine"]["value"], float)
    inv = cv2.invertAffineTransform(A)
    roi = np.array([_ap(inv, p) for p in fr["roi_ref"]])
    vp = _ap(inv, fr["vp_ref"]) if fr["vp_ref"] else None
    bounds = fr["bounds"]
    inside = (lambda c, margin: register.in_bounds(_ap(A, c), bounds, margin)) if bounds else None
    rivals = [app_of(Path(p).parent.name, x) for p, x in zip(fr["rivals"], i["rivals"]) if x["how"] != "missing"]
    got = register.locate(small, empty, app_of(fr["object"], i["appearance"]), roi, rivals=rivals, region=fr["region"], split=fr["split"],
                          vp=vp, inside=inside, params=params or None)
    if got is None:
        return dict(found=False)
    d = A[:, :2] @ np.array([np.cos(np.radians(got["angle"])), np.sin(np.radians(got["angle"]))])
    c = _ap(A, got["center"])
    base = register.base_point(got)
    return dict(found=True, center_ref=[round(float(c[0]), 1), round(float(c[1]), 1)],
                center_px=[round(float(got["center"][0]), 1), round(float(got["center"][1]), 1)],
                angle_deg=round(float(((np.degrees(np.arctan2(d[1], d[0])) + 90) % 180) - 90), 1), hist_score=got["hist_score"],
                length=round(got["length"], 1), width=round(got["width"], 1), pose=got.get("pose"), pose_rivals=got.get("pose_rivals", []),
                split=bool(got.get("split")), **({"merged": int(got["merged"])} if got.get("merged") else {}), **({"thin": True} if got.get("thin") else {}),
                base_ref=None if base is None else [round(float(v), 1) for v in _ap(A, base)])


def compare(a: dict, b: dict, tol: float = CENTER_TOL) -> dict:
    """两个定位结果（当时记的 / 重放的 / 变体的）一不一样。verdict：same / pose_differs / center_moved / lost（a 有 b 没有）/ gained / error。"""
    if b.get("error"):
        return dict(verdict="error", error=b["error"])
    fa, fb = bool(a.get("found")), bool(b.get("found"))
    if not fa and not fb:
        return dict(verdict="same")
    if fa != fb:
        return dict(verdict="lost" if fa else "gained")
    dist = float(np.hypot(a["center_ref"][0] - b["center_ref"][0], a["center_ref"][1] - b["center_ref"][1]))
    out = dict(center_dist=round(dist, 2), pose=[a.get("pose"), b.get("pose")])
    if dist > tol:
        return dict(out, verdict="center_moved")
    return dict(out, verdict="same" if a.get("pose") == b.get("pose") else "pose_differs")


# ---- 真值标注 ----
def load_labels(path: Path, frames: list[dict]) -> tuple[dict, list[str]]:
    """标注文件 → ({帧 id: 标注}, 读不了的行的说明)。格式见 evals/locate_replay/README.md。写错的行不用、列出来，不猜。"""
    by_id = {f["id"]: f for f in frames}
    labels, bad = {}, []
    if not Path(path).exists():
        return labels, bad
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
            fid, c = row["frame"], row.get("center_px")
            if fid not in by_id:
                raise ValueError(f"清单里没有这一帧：{fid}")
            if fid in labels:
                raise ValueError(f"这一帧标了两次：{fid}")
            if row.get("object") != by_id[fid]["object"]:
                raise ValueError(f"object 写的是 {row.get('object')!r}，这一帧找的是 {by_id[fid]['object']!r}")
            if not isinstance(row.get("present"), bool):
                raise ValueError("present 要写 true 或 false")
            if not row.get("by") or not row.get("at"):
                raise ValueError("要写 by（谁标的）和 at（什么时候）")
            if row["present"]:
                if c != "unknown" and not (isinstance(c, list) and len(c) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in c)):
                    raise ValueError('物体在的帧，center_px 要写 [x, y] 或 "unknown"')
            elif c is not None:
                raise ValueError("物体不在的帧，center_px 写 null")
            labels[fid] = row
        except (ValueError, KeyError, TypeError) as e:
            bad.append(f"第 {n} 行：{e if not isinstance(e, KeyError) else f'缺 {e}'}")
    return labels, bad


def judge(label: dict, res: dict | None, fr: dict, tol: float = LABEL_TOL) -> str | None:
    """一个定位结果对着真值：hit / wrong_place / miss / true_negative / false_positive / found_unverified（标的人没给中心）。没有结果可判就是 None。"""
    if res is None or res.get("error") or "found" not in res:
        return None
    if not label["present"]:
        return "false_positive" if res["found"] else "true_negative"
    if not res["found"]:
        return "miss"
    if label["center_px"] == "unknown":
        return "found_unverified"
    c = res.get("center_px")
    if c is None:                                              # 当时记的结果只有基准画面像素：用那一帧的对齐矩阵换回原图像素
        A = fr["inputs"]["affine"]["value"]
        if A is None:
            return "found_unverified"
        c = _ap(cv2.invertAffineTransform(np.array(A, float)), res["center_ref"])
    return "hit" if float(np.hypot(c[0] - label["center_px"][0], c[1] - label["center_px"][1])) <= tol else "wrong_place"


def score(verdicts: list[str | None]) -> dict:
    n = collections.Counter(v for v in verdicts if v)
    decided = sum(n[k] for k in ("hit", "wrong_place", "miss", "true_negative", "false_positive"))
    return dict(n=sum(n.values()), **dict(n), decided=decided, accuracy=round((n["hit"] + n["true_negative"]) / decided, 3) if decided else None)


# ---- 弱标注：只当提示 ----
FAILED = ("pick_failed", "verify_failed", "not_placed", "not_moved", "pick_unknown")


def weak_hints(frames: list[dict], records: Path) -> dict:
    """records/grasps.jsonl 里同一次运行、同一件物体的抓取记录 → {帧 id: [提示]}。不是真值：抓住了不等于定位的中心对，夹空也不等于认错。"""
    by = collections.defaultdict(list)
    if Path(records).exists():
        for line in Path(records).read_text().splitlines():
            try:
                g = json.loads(line)
            except json.JSONDecodeError:
                continue
            by[(g.get("run"), g.get("object"))].append(dict(source="grasps.jsonl", call=g.get("call"), outcome=g.get("outcome"),
                                                             pick=(g.get("pick") or {}).get("reason") or (g.get("pick") or {}).get("status"),
                                                             wrong_object=bool(g.get("wrong_object"))))
    return {f["id"]: by[(f["run"].split("/")[-1], f["object"])] for f in frames if (f["run"].split("/")[-1], f["object"]) in by}


def todo(frames: list[dict], labels: dict, hints: dict) -> list[dict]:
    """还没标真值、原图还在的帧，先标的在前：当时的结果、现在的定位器、变体说法不一的；连着失败的运行的；当时没找到的。"""
    out = []
    for f in frames:
        if f["id"] in labels or not f["raw"] or f.get("raw_overwritten") or not Path(f["raw"]).exists() or "found" not in f["logged"]:
            continue                                            # 没有自己的原图的帧没法标
        why, pri = [], 0
        if f.get("vs_logged", {}).get("verdict") not in (None, "same"):
            why.append(f"现在的定位器和当时的结果不一样（{f['vs_logged']['verdict']}）")
            pri += 4
        if f.get("variant_vs_baseline", {}).get("verdict") not in (None, "same"):
            why.append(f"变体和基线不一样（{f['variant_vs_baseline']['verdict']}）")
            pri += 3
        hs = hints.get(f["id"], [])
        if any(h["wrong_object"] for h in hs):
            why.append("这次运行事后标过夹错物体")
            pri += 3
        elif any(h["outcome"] in FAILED for h in hs):
            why.append("这次运行里这件物体有没做成的抓放（" + "、".join(sorted({str(h["outcome"]) for h in hs if h["outcome"] in FAILED})) + "）")
            pri += 2
        if not f["logged"].get("found"):
            why.append("当时没找到")
            pri += 1
        out.append(dict(frame=f["id"], object=f["object"], region=f["region"] or f["empty_region"], klass=f["klass"], priority=pri, why=why, raw=f["raw"],
                        logged_found=bool(f["logged"].get("found"))))
    return sorted(out, key=lambda r: (-r["priority"], r["frame"]))


# ---- 汇总和打印 ----
def tally(frames: list[dict], key, field: str = "vs_logged") -> list[dict]:
    groups = collections.defaultdict(list)
    for f in frames:
        if field in f:
            groups[key(f)].append(f[field]["verdict"])
    return [dict(group=str(g), n=len(v), same=v.count("same"), rate=round(v.count("same") / len(v), 3),
                 **{k: v.count(k) for k in ("pose_differs", "center_moved", "lost", "gained", "error") if v.count(k)}) for g, v in sorted(groups.items(), key=lambda kv: str(kv[0]))]


def _print_tally(title: str, rows: list[dict]) -> None:
    print(f"  {title}")
    for r in rows:
        rest = "  ".join(f"{k} {r[k]}" for k in ("pose_differs", "center_moved", "lost", "gained", "error") if k in r)
        print(f"    {r['group']:<28} {r['same']:>3}/{r['n']:<3} = {r['rate']:.1%}   {rest}")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, default=None, help="存档目录（默认 RT_RUNS_DIR / 仓库的 runs/）")
    ap.add_argument("--param", action="append", default=[], metavar="名字=值", help="变体：只在回放里换一个定位参数（可以给多次），例如 AREA=[300,12000]")
    ap.add_argument("--appearance", action="append", default=[], metavar="物体=npz", help="变体：把这件物体的外观换成这个文件（可以给多次）")
    ap.add_argument("--labels", type=Path, default=LABELS, help="人标的真值（默认 evals/locate_replay/labels.jsonl）")
    ap.add_argument("--records", type=Path, default=None, help="弱标注用的抓取记录（默认 records/grasps.jsonl）")
    ap.add_argument("--todo", action="store_true", help="列出还没标真值的帧（先标的在前）")
    ap.add_argument("--limit", type=int, default=30, help="每张清单最多打印多少行（JSON 里是全的）")
    ap.add_argument("--center-tol", type=float, default=CENTER_TOL, help="复现：中心差多少基准像素以内算一样")
    ap.add_argument("--label-tol", type=float, default=LABEL_TOL, help="对真值：中心差多少原图像素以内算找对")
    ap.add_argument("--include-fake", action="store_true", help="假硬件的运行也算（只给测试用）")
    ap.add_argument("--out", type=Path, default=None, help="把全部结果写成这个 JSON 文件；不给就什么都不写")
    a = ap.parse_args(argv)
    runs = a.runs or config.runs_dir()
    over, apps = {}, {}
    for kv in a.param:
        k, _, v = kv.partition("=")
        if k == "ROI_PAD":
            raise SystemExit("ROI_PAD 换不了：搜索范围是当时的命令里定好的")
        try:
            over[k] = json.loads(v)
        except json.JSONDecodeError:
            raise SystemExit(f"--param {kv}：值要是数或 JSON 列表") from None
    for kv in a.appearance:
        k, _, v = kv.partition("=")
        if not Path(v).exists():
            raise SystemExit(f"--appearance {kv}：没有这个文件")
        apps[k] = Path(v)
    variant = bool(over or apps)
    try:
        with register._params_overridden(over):                 # 名字、类型写错的现在就报，不等跑到一半
            pass
    except ValueError as e:
        raise SystemExit(f"--param：{e}") from None

    frames = manifest(runs, include_fake=a.include_fake)
    live = [f for f in frames if f["klass"] != "D"]
    for f in live:
        f["replay"] = replay(f)
        f["vs_logged"] = compare(f["logged"], f["replay"], a.center_tol)
        if variant:
            f["variant"] = replay(f, over, apps)
            f["variant_vs_baseline"] = compare(f["replay"], f["variant"], a.center_tol)
            f["variant_vs_logged"] = compare(f["logged"], f["variant"], a.center_tol)
    hints = weak_hints(frames, a.records or config.records_dir() / "grasps.jsonl")
    for f in frames:
        if f["id"] in hints:
            f["weak_hints"] = hints[f["id"]]
    labels, bad = load_labels(a.labels, frames)
    for f in frames:
        if f["id"] in labels:
            f["label"] = labels[f["id"]]
            f["truth"] = {k: judge(labels[f["id"]], f.get(src), f, a.label_tol) for k, src in (("logged", "logged"), ("current", "replay"), ("variant", "variant"))}
    labelled = [f for f in frames if "label" in f]
    todo_rows = todo(frames, labels, hints)

    klass = collections.Counter(f["klass"] for f in frames)
    dists = sorted(f["vs_logged"]["center_dist"] for f in live if "center_dist" in f["vs_logged"])
    out = dict(made=datetime.now().isoformat(timespec="seconds"), runs=str(runs), code=(_git("rev-parse", "--short", "HEAD") or b"").decode().strip() or None,
               locator=dict(version=register.VERSION, params=register.params()), center_tol=a.center_tol, label_tol=a.label_tol,
               note="复现率量的是 JPEG 压缩加库和代码的变化，不是准确率；准确率只来自 labels 里人标的真值",
               counts=dict(calls=len(frames), by_class=dict(klass),
                           not_replayable=dict(collections.Counter(f["reasons"][0].split("（")[0] for f in frames if f["klass"] == "D"))),
               reproduction=dict(overall=tally(live, lambda f: "全部"), by_class=tally(live, lambda f: CLASSES[f["klass"]]),
                                 by_empty=tally(live, lambda f: EMPTY_HOW[f["inputs"]["empty"]["how"]]),
                                 by_class_and_empty=tally(live, lambda f: f"{f['klass']} / {EMPTY_HOW[f['inputs']['empty']['how']]}"),
                                 by_object=tally(live, lambda f: f["object"]), by_region=tally(live, lambda f: f["region"] or f"（没给，{f['empty_region']}）"),
                                 center_dist=dict(n=len(dists), median=float(np.median(dists)) if dists else None,
                                                  p95=float(np.percentile(dists, 95)) if dists else None, max=dists[-1] if dists else None)),
               variant=dict(params=over, appearances={k: str(v) for k, v in apps.items()}, vs_baseline=tally(live, lambda f: "全部", "variant_vs_baseline"),
                            vs_baseline_by_object=tally(live, lambda f: f["object"], "variant_vs_baseline"),
                            vs_logged=tally(live, lambda f: "全部", "variant_vs_logged"),
                            changed=[dict(frame=f["id"], object=f["object"], klass=f["klass"], **f["variant_vs_baseline"],
                                          baseline_found=f["replay"].get("found"), variant_found=f["variant"].get("found"), logged_found=f["logged"].get("found"))
                                     for f in live if f["variant_vs_baseline"]["verdict"] != "same"]) if variant else None,
               labels=dict(file=str(a.labels), n=len(labels), bad_lines=bad,
                           scores={k: score([f["truth"][k] for f in labelled]) for k in ("logged", "current", *(["variant"] if variant else []))}),
               todo=todo_rows, frames=frames)

    print(f"存档：{runs}")
    print(f"真机 rtlocate {len(frames)} 次（假硬件的运行不算）。可信度：" + "；".join(f"{CLASSES[k]} {klass[k]}" for k in "ABCD"))
    for why, n in sorted(out["counts"]["not_replayable"].items(), key=lambda kv: -kv[1]):
        print(f"    不能重放 {n:>3}：{why}")
    print(f"\n复现率（现在的定位器 v{register.VERSION} 对当时记下的结果；中心差 {a.center_tol:g} 基准像素以内、姿态读数一样算复现）")
    print("  这是 JPEG 压缩加库和代码变化的量，不是准确率：当时的结果本身对不对，要看人标的真值。")
    for title, key in (("合计", "overall"), ("按可信度", "by_class"), ("按空桌面照片的来历", "by_empty"), ("按物体", "by_object"), ("按区域", "by_region")):
        _print_tally(title, out["reproduction"][key])
    cd = out["reproduction"]["center_dist"]
    if cd["n"]:
        print(f"  两边都找到的 {cd['n']} 帧，中心差：中位数 {cd['median']:.2f}，95 分位 {cd['p95']:.2f}，最大 {cd['max']:.2f} 基准像素")
    diff = [f for f in live if f["vs_logged"]["verdict"] != "same"]
    if diff:
        print(f"  没复现的 {len(diff)} 帧" + (f"（只列前 {a.limit}）" if len(diff) > a.limit else "") + "：")
        for f in diff[:a.limit]:
            v = f["vs_logged"]
            print(f"    {f['id']}  {f['object']}  {f['klass']}  {v['verdict']}" + (f"  差 {v['center_dist']} px  姿态 {v['pose'][0]}→{v['pose'][1]}" if "center_dist" in v else "")
                  + (f"  [{f['reasons'][0]}]" if f["reasons"] else ""))
    if variant:
        vb = out["variant"]
        print(f"\n变体 {json.dumps(over, ensure_ascii=False)}" + (f" 外观 {vb['appearances']}" if apps else "") + " 对基线（现在的默认参数）")
        _print_tally("合计（same = 结果没变）", vb["vs_baseline"])
        _print_tally("按物体", vb["vs_baseline_by_object"])
        _print_tally("变体对当时记下的结果", vb["vs_logged"])
        for r in vb["changed"][:a.limit]:
            print(f"    {r['frame']}  {r['object']}  {r['klass']}  {r['verdict']}  当时 {'有' if r['logged_found'] else '无'} / 基线 {'有' if r['baseline_found'] else '无'} / 变体 {'有' if r['variant_found'] else '无'}"
                  + (f"  差 {r['center_dist']} px" if "center_dist" in r else ""))
        if len(vb["changed"]) > a.limit:
            print(f"    ……共 {len(vb['changed'])} 帧，全部在 --out 的 JSON 里")
    print(f"\n真值：{a.labels} 里 {len(labels)} 帧有人标的真值" + (f"，{len(bad)} 行写错没用" if bad else ""))
    for b in bad:
        print(f"    {b}")
    if labels:
        for k, s in out["labels"]["scores"].items():
            print(f"    {dict(logged='当时的结果', current='现在的定位器', variant='变体')[k]}：{json.dumps(s, ensure_ascii=False)}")
    else:
        print("    一帧都没标：准确率现在说不了。--todo 列出先标哪些。")
    print(f"弱标注（只是提示，不当真值）：{len(hints)} 帧所在的运行在 grasps.jsonl 里有这件物体的抓取记录")
    if a.todo:
        print(f"\n还没标真值的 {len(todo_rows)} 帧" + (f"（只列前 {a.limit}，先标的在前）" if len(todo_rows) > a.limit else "") + "：")
        for r in todo_rows[:a.limit]:
            print(f"    [{r['priority']}] {r['frame']}  {r['object']}  {r['region']}  {r['klass']}  {'；'.join(r['why']) or '没有特别的理由'}\n        {r['raw']}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
        print(f"\n写了 {a.out}")
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
