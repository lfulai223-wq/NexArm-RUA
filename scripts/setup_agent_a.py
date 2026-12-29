"""给 A 组（裸 agent）建工作目录：任务说明、桥接的入口、手教表的导出、空桌面照片、权限设置。不碰硬件。

    .venv/bin/python scripts/setup_agent_a.py --dest ~/nexarm-agentA          # 目录已经有东西就拒绝；--force 覆盖这个脚本自己写的文件

给它的东西照 docs/eval-plan.md 第 4 节：桥接命令行、硬件事实、手教表的导出（像素 → 关节）、空桌面照片。不给：这个仓库的 src/、库、运行记录。
项目二的目录只读：这里只读它的标定文件，写到 --dest 里。MANIFEST.json 记下给了什么（文件哈希、这个仓库的提交号）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nexarm_rt import config, library  # noqa: E402

BRIEF = REPO / "evals" / "t0_1212" / "agent_a" / "BRIEF.md"
OURS = ("CLAUDE.md", "nxb", "data", ".claude", "MANIFEST.json")


def export(p2: Path, park: list[int]) -> dict:
    """项目二的手教表和放置垫标定 → 给 A 的三个 JSON（只留像素、朝向、尺寸和两组关节值，不带照片路径和内部备注）。"""
    cal = p2 / "agent" / "calibration"

    def points(name: str) -> list[dict]:
        rows = []
        for line in (cal / name).read_text().splitlines():
            r = json.loads(line)
            b = r["box"]
            rows.append(dict(point=r["point"], center_px=[round(v, 1) for v in b["center_ref"]], angle_deg=round(b["angle_ref"], 1),
                             length_px=round(b["length"], 1), width_px=round(b["width"], 1), hover=r["hover"], grasp=r["grasp"]))
        return rows

    pad = json.loads((cal / "pad.json").read_text())
    start = [int(v) for v in _p2_const(p2, "START")[:5]]
    return {
        "teach_points.json": dict(frame="支架相机基准画面 640×360 的像素；angle_deg 是药盒长边在画面里的朝向", joints="底座、肩、肘、腕俯仰、腕旋转、夹爪（计数）",
                                  note="hover = 夹爪在药盒正上方；grasp = 夹取位置（夹爪值是当时合爪后的读数）。只对手教时的桌面高度和相机位置成立",
                                  points=points("teach_points.jsonl")),
        "pad_points.json": dict(frame="同上", note="药盒在垫子上的 5 个位置；第 1 个就是目标位置", points=points("pad_points.jsonl")),
        # pad_view 跟着场景库：data/empty_pad.png 是在场景库里放置垫的拍照姿态拍的（2026-12-12 起是 park，原来是项目二的 START）
        "poses.json": dict(park=park, pad_view=park if library.scene("desk_v1")["regions"]["pad"]["view_pose"] == "park" else start,
                           note="park：停放位，不挡起点区。pad_view：机械臂在这个姿态时支架相机看得全垫子，data/empty_pad.png 也是在这个姿态拍的",
                           pad_target=dict(center_px=pad["target"]["center_ref"], angle_deg=pad["target"]["angle_ref"], length_px=pad["target"]["length"]),
                           pad_polygon_px=pad["polygon_ref"]),
    }


def _p2_const(p2: Path, name: str) -> list:
    """从项目二 robot.py 里读一个写成字面量的常量（不 import 它：import 会带进串口层）。"""
    import ast

    for node in ast.parse((p2 / "agent" / "robot.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return [e.value for e in node.value.elts if isinstance(e, ast.Constant)]
    raise SystemExit(f"项目二的 robot.py 里找不到 {name}")


def main_checkout() -> Path:
    """这个仓库的主检出。脚本从 git 工作树里跑的时候 REPO 是工作树，主检出（同样的代码、全部真机记录、.venv）在别处，一样不能给 A 组看。"""
    got = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True).stdout.strip()
    return Path(got).parent if got else REPO


def python3_has() -> dict:
    """A 组能直接用的 python3 是哪个、有没有 numpy 和 OpenCV（建目录时查一次，写进它的说明）。"""
    exe = shutil.which("python3")
    out = dict(path=exe, numpy=False, cv2=False)
    for mod in ("numpy", "cv2"):
        if exe:
            out[mod] = subprocess.run([exe, "-c", f"import {mod}"], capture_output=True).returncode == 0
    return out


def python_has_libs(exe: Path) -> bool:
    """这个解释器里 numpy 和 OpenCV 是不是真的导得进来。"""
    try:
        return subprocess.run([str(exe), "-c", "import numpy, cv2"], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def make_venv(dest: Path) -> Path:
    """--venv：在 A 组目录里建它自己的 Python 环境（只装 numpy 和 OpenCV，要联网），不用这个仓库的那个（那里面装着这个仓库的代码）。
    装不上（没联网）就把建了一半的环境删掉、抛 VenvFailed：留着的话下一次不带 --venv 重建会把一个空环境写成"装了 numpy 和 OpenCV"。
    调用方接住以后照样把目录里别的文件重写一遍（不带 ./py），最后报错——不然上一次建的说明和权限配置还写着"有 ./py"，后面却没有解释器了。"""
    venv = dest / ".venv"
    if (venv / "bin/python").exists() and python_has_libs(venv / "bin/python"):
        return venv / "bin/python"          # 已经有一个能用的：不动它（冻结的脚本可能正靠它），也不用联网
    try:
        subprocess.run([shutil.which("python3") or sys.executable, "-m", "venv", str(venv)], check=True)
        subprocess.run([str(venv / "bin/python"), "-m", "pip", "install", "--quiet", "numpy", "opencv-python-headless"], check=True)
    except (subprocess.CalledProcessError, OSError) as e:
        shutil.rmtree(venv, ignore_errors=True)
        raise VenvFailed(f"A 组自己的 Python 环境没建成（{e}）：要联网装 numpy 和 opencv-python-headless。建了一半的 {venv} 已删掉，联网以后带 --venv 重跑") from None
    if not python_has_libs(venv / "bin/python"):
        shutil.rmtree(venv, ignore_errors=True)
        raise VenvFailed(f"{venv} 建好了但导不进 numpy / OpenCV：已删掉，带 --venv 重跑")
    return venv / "bin/python"


class VenvFailed(Exception):
    pass


PY_MARK = "# 这个目录自己的 Python（numpy、OpenCV）。"


def py_is_ours(f: Path) -> bool:
    """./py 是不是这个脚本自己写的那个外壳（agent 自己也可能有一个叫 py 的文件或目录：那个不删、不盖）。"""
    try:
        return f.is_file() and not f.is_symlink() and PY_MARK in f.read_text(errors="replace")[:300]
    except OSError:
        return False


def transcript_rules(outside: list[Path]) -> dict:
    """Claude Code 把每个项目的会话记录和记忆存在 ~/.claude/projects/<项目路径> 下面，路径里字母数字以外的字符都换成 -
    （这台机器上看到的：/ 、. 、空格都是）。这个仓库（和它的工作树）、项目一二的那几个目录里有源码和真机记录的原文，不给读。
    按整条路径换好以后加 * 通配（工作树、子目录的记录也算）。路径里有非 ASCII 字符的不知道会换成什么，不猜：列在 uncovered 里，写进 MANIFEST。"""
    import re

    base = str(Path.home() / ".claude" / "projects").lstrip("/")
    ok = sorted({str(p) for p in outside if str(p).isascii()})
    return dict(globs=[f"//{base}/{re.sub(r'[^A-Za-z0-9]', '-', p)}*/**" for p in ok], covered=ok,
                uncovered=sorted({str(p) for p in outside if not str(p).isascii()}))


def deny_words(outside: list[Path]) -> list[str]:
    """命令里出现就拒绝的字样：这几个目录的完整路径，加上它们的名字（~/…、$HOME/…、../… 这些写法里没有完整路径，只有名字），
    加上这个仓库的包名和启动器的名字。"""
    return [*[str(p) for p in outside], *sorted({p.name for p in outside}), "nexarm_rt", "p2_launch"]


def settings(dest: Path, own_python: bool = False) -> dict:
    """A 组会话的权限：只放行这个目录里的桥接和 Python，拒绝读这个仓库和项目一、二，拒绝任何提到它们路径的命令。
    尽力而为——它能跑 Python，Python 能读任何文件；run_task.sh 里面跑什么这里也管不着。所以事后还要看 A 的会话记录有没有读过目录外的文件、
    有没有绕过 ./nxb（docs/eval-plan.md 第 4 节）。"""
    outside = outside_dirs()
    deny = [f"{tool}(//{str(p).lstrip('/')}/**)" for p in outside for tool in ("Read", "Edit")]
    deny += [f"{tool}({g})" for g in transcript_rules(outside)["globs"] for tool in ("Read", "Edit")]
    # 命令里出现这些路径或名字就拒绝：这个仓库的解释器和 rt（路径都在仓库里）、启动器、项目一二。./nxb 自己不含这些字样，照常放行。
    # 规则的写法 2026-12-10 对着 Claude Code 的权限文档查过：Bash 规则里 * 可以在任何位置、按整条命令的文字匹配；deny 先于 allow；
    # //路径 是绝对路径；写文件归 Edit 规则管（Write(路径) 不起作用，所以不写）。文档也写明这是按文字匹配，不是安全边界
    return dict(permissions=dict(
        allow=["Bash(./nxb:*)", "Bash(./run_task.sh:*)", "Bash(python3:*)", *(["Bash(./py:*)"] if own_python else []), "Bash(ls:*)", "Bash(chmod +x:*)",
               "Read(./**)", "Edit(./**)"],
        deny=[*deny, *[f"Bash(*{w}*)" for w in deny_words(outside)], "Bash(rt:*)", "Bash(rm:*)", "WebFetch", "WebSearch"]))


def outside_dirs() -> list[Path]:
    home = Path.home()
    return [*sorted({REPO, main_checkout()}), Path(config.machine()["p2"]["root"]).expanduser(), home / "nexarm-teleop-latency", *private_dirs()]


def private_dirs() -> list[Path]:
    """本机上和项目无关的私人目录，一样不给 A 组读。名字不写进公开的代码：名单在主检出的 .git/info/private-dirs（不进仓库），
    每行一个目录，# 开头是注释。没有名单时返回空，main 会在 warnings 里说出来，不静默放过。"""
    f = main_checkout() / ".git" / "info" / "private-dirs"
    lines = [x.strip() for x in f.read_text().splitlines()] if f.is_file() else []
    return [Path(x).expanduser() for x in lines if x and not x.startswith("#")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--force", action="store_true", help="目录里已经有这个脚本写过的文件时覆盖（agent 自己写的文件不动）")
    ap.add_argument("--venv", action="store_true", help="在 A 组目录里建它自己的 Python 环境（numpy + OpenCV，要联网），包成 ./py")
    a = ap.parse_args(argv)
    dest = Path(a.dest).expanduser().resolve()
    main = main_checkout()
    for repo in {REPO, main}:
        if dest == repo or repo in dest.parents or dest in repo.parents:
            raise SystemExit("A 组的目录不能在这个仓库里面（它不该看到 src/；工作树和主检出都算），也不能是仓库的上级目录")
    m = config.machine()
    p2 = Path(m["p2"]["root"]).expanduser()
    if dest == p2 or p2 in dest.parents:
        raise SystemExit("A 组的目录不能在项目二里面（项目二只读）")
    hit = [w for w in sorted({p.name for p in outside_dirs()} | {"nexarm_rt", "p2_launch"}) if w in str(dest)]
    if hit:
        # 权限配置按"命令里出现这些名字就拒绝"拦：目录名里带着它们的话，A 组自己用绝对路径的命令也全被拦掉
        raise SystemExit(f"A 组的目录路径里不能带这些名字：{'、'.join(hit)}（权限配置按名字拒绝命令）。换一个目录名")
    if dest.exists() and any((dest / n).exists() for n in OURS) and not a.force:
        raise SystemExit(f"{dest} 里已经有上次建的文件。要覆盖加 --force（agent 自己写的文件不动）")
    park = (m["p2"].get("park") or {}).get("joints")
    if not park:
        raise SystemExit("machine.yaml 里没有停放位（p2.park.joints）")
    (dest / "data").mkdir(parents=True, exist_ok=True)
    (dest / ".claude").mkdir(exist_ok=True)

    files = {}
    for name, obj in export(p2, [int(v) for v in park[:5]]).items():
        (dest / "data" / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
        files[f"data/{name}"] = None
    missing = []
    scene = config.lib_dir() / "scenes" / "desk_v1"
    for name in ("empty_start.png", "empty_pad.png"):          # 空桌面照片不进 git：这份检出里没有就照实记下来
        if (scene / name).exists():
            shutil.copy2(scene / name, dest / "data" / name)
            files[f"data/{name}"] = None
        else:
            missing.append(name)
    has = python3_has()
    warn = []
    if not private_dirs():
        warn.append("本机没有私人目录名单（主检出的 .git/info/private-dirs）：权限配置只拦了这个仓库和项目一二，别的私人目录 A 组读得到")
    venv_error = None
    try:
        own = make_venv(dest) if a.venv else (dest / ".venv/bin/python" if (dest / ".venv/bin/python").exists() else None)
    except VenvFailed as e:
        own, venv_error = None, str(e)
        warn.append(venv_error)
    if own and not a.venv and not python_has_libs(own):
        # 上一次 --venv 建到一半留下的空环境：不把它写成"装了 numpy 和 OpenCV"
        warn.append(f"{own} 在，但导不进 numpy / OpenCV（上次 --venv 没装完？）：没有给 A 组用。要用就联网带 --venv 重建")
        own = None
    theirs = ((dest / "py").exists() or (dest / "py").is_symlink()) and not py_is_ours(dest / "py")
    if theirs:
        # agent 自己有一个叫 py 的文件或目录：不删、不盖（--force 说的就是 agent 自己写的文件不动）。那就不给 ./py
        if own:
            warn.append(f"{dest / 'py'} 不是这个脚本写的（agent 自己的？）：没有动它，所以没有给 ./py。要用这个目录自己的 Python，先把它改个名再重建")
        own = None
    elif not own:
        (dest / "py").unlink(missing_ok=True)       # 没有可用的环境就不留 ./py：.venv 被删掉以后旧的 ./py 还指着一个不存在的解释器（第三轮审查复现过）
    if own:
        (dest / "py").write_text(f'#!/bin/sh\n{PY_MARK}\nexec "{own}" "$@"\n')
        (dest / "py").chmod((dest / "py").stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
        files["py"] = None
    lib = lambda ok: "有" if ok else "没有"      # noqa: E731
    note = ("\n## 这台机器上的 Python（建目录时查的）\n\n"
            + ("- `./py`：这个目录自己的 Python 环境，装了 numpy 和 OpenCV（`./py script.py`、`./py -c \"…\"`）。\n" if own else "")
            + f"- `python3` 是 `{has['path']}`：{lib(has['numpy'])} numpy，{lib(has['cv2'])} OpenCV。\n"
            + ("" if own or (has["numpy"] and has["cv2"]) else "- 没有的库就是没有：不装新的包、不用别处的解释器，用现有的（例如 PIL、纯 Python）做。\n")
            + "- `./nxb` 里用的解释器是桥接自己的，不是给你用的。\n")
    (dest / "CLAUDE.md").write_text(BRIEF.read_text() + note)
    py = Path(sys.executable)
    # 入口脚本不设 RT_ALLOW_HARDWARE、RT_BACKEND：这两个由本人在启动 A 组会话的那条命令前面给（CLAUDE.md"常用命令"下面的规矩）。
    # -P：不把当前目录放进 sys.path。不然 agent 在自己目录里存一个叫 signal.py、queue.py 的文件，桥接进程就会把它当标准库导进来
    # NXB_CALLER_PID：叫起 ./nxb 的那个进程（sh 的 $PPID）。桥接设好"它没了就停"以后核对一遍，对不上（它在那之前就没了）就拒绝
    (dest / "nxb").write_text(f'#!/bin/sh\n# NexArm 从臂的关节级桥接（评测用）。用法见 CLAUDE.md。\n'
                              f'exec env NXB_CALLER_PID="$PPID" PYTHONPATH="{REPO / "src"}" "{py}" -P -m nexarm_rt.bridge "$@"\n')
    (dest / "nxb").chmod((dest / "nxb").stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    (dest / ".claude" / "settings.json").write_text(json.dumps(settings(dest, bool(own)), ensure_ascii=False, indent=1) + "\n")
    files.update({"CLAUDE.md": None, "nxb": None, ".claude/settings.json": None})
    for rel in files:
        files[rel] = hashlib.sha256((dest / rel).read_bytes()).hexdigest()
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    if main != REPO:
        warn.append(f"这是从 git 工作树（{REPO}）建的：./nxb 用的是工作树的代码和它的 runs/，而 rt bridge open / stop（.venv 里的 rt）用的是主检出 {main} 的。"
                    "两边不是同一个目录时桥接看不到评测时段（一律拒绝）。真机评测前合并进主检出，从那里重建一次（--force）。")
    man = dict(made=datetime.now().isoformat(timespec="seconds"), repo=str(REPO), runs=str(REPO / "runs"), repo_commit=head, dest=str(dest), files=files,
               missing=missing, python3=has, own_python=str(own) if own else None, warnings=warn,
               transcripts_denied={k: v for k, v in transcript_rules(outside_dirs()).items() if k != "globs"},
               not_given=["这个仓库的 src/、libraries/、runs/、docs/", "项目二的代码和别的标定文件", "物体登记、抓取策略、验证器"])
    (dest / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(dict(ok=venv_error is None, dest=str(dest), files=sorted(files), missing=missing, python3=has, own_python=str(own) if own else None,
                          warnings=warn, **({"error": venv_error} if venv_error else {})), ensure_ascii=False))
    if venv_error:
        # 别的文件都重写过了（说明和权限配置里不再有 ./py）；--venv 要的环境没建成，所以照样算失败
        raise SystemExit(venv_error + "\n目录里别的文件已经按\"没有 ./py\"重写过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
