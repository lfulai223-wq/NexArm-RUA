"""原始实验数据的清单和校验哈希（只读：不改、不删、不移动任何数据文件）。

    .venv/bin/python scripts/data_manifest.py                       # 只打印汇总和 T1 的完整性检查
    .venv/bin/python scripts/data_manifest.py --write               # 另外写两份：完整清单（本地）和汇总（进 git）

为什么要有它：真机试验的原始记录和照片都在 `runs/` 里，登记照片、空桌面照片在 `libraries/` 里但被 .gitignore 挡着（照片会拍到房间），
仓库里只有汇总。也就是说这些数据只有这台电脑上的一份。这个脚本不做备份（往哪备份由本人定），只做三件事：

1. 给每个文件算 sha256，写成 `sha256sum -c` 能直接核对的清单（`runs/manifest/data_<日期>.sha256`，本地，不进 git：文件名里有运行号和照片名）。
   清单里的路径相对仓库根（`runs/…`、`libraries/…`）：备份时保持这两层目录，在备份的根目录下跑 `sha256sum -c <清单>` 就能知道备份全不全、有没有坏。
2. 按组汇总（文件数、字节数、组摘要），写成 `evals/data_manifest/data_<日期>.json`（进 git：只有组名和数字，没有文件名）。
   组摘要 = 这一组所有"哈希 + 路径"行排好序以后再算一次 sha256，备份上重算一遍对得上就说明这一组一个字节都没变。
3. T1 冻结评测的完整性：试验记录和当时登记的哈希对不对得上、记录里引用的运行目录和证据照片在不在、当时登记的输入文件现在还是不是那一版。

清单是某一刻的快照：`runs/` 之后每跑一次都会多东西，要更新就再跑一遍、换一个日期。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from nexarm_rt import config

SKIP_NAMES = {"follower_port.lock"}                 # 串口独占锁：不是数据
SKIP_DIRS = {"__pycache__", "manifest"}             # manifest：这个脚本自己写的清单
RUN_RE = re.compile(r"^r_(\d{8})_")
LOOSE_RE = re.compile(r"^([a-z_]+?)_\d{8}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_of(rel: str) -> str:
    """runs/ 下面按什么分组报：r_<日期>_… 的运行目录按天并成一组，散放的 ask_ / queue_ 文件按前缀，其余按顶层目录名。"""
    parts = rel.split("/")
    if parts[0] != "runs":
        return "/".join(parts[:2]) if len(parts) > 2 else parts[0]
    top = parts[1]
    m = RUN_RE.match(top)
    if m:
        return f"runs/r_{m.group(1)}"
    if len(parts) == 2:
        m = LOOSE_RE.match(top)
        return f"runs/{m.group(1)}_*" if m else "runs/(散放的文件)"
    return f"runs/{top}"


def data_files(repo: Path, runs: Path) -> list[Path]:
    """要算进清单的文件：runs/ 下面全部，加上 libraries/ 里被 .gitignore 挡住的（登记照片、空桌面照片、手腕参考画面）。"""
    out = [p for p in sorted(runs.rglob("*"))
           if p.is_file() and not p.is_symlink() and p.name not in SKIP_NAMES and not (SKIP_DIRS & set(p.relative_to(runs).parts[:-1]))]
    try:
        r = subprocess.run(["git", "-C", str(repo), "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "libraries"],
                           capture_output=True, timeout=30)
        names = [n for n in r.stdout.decode("utf-8", "replace").split("\0") if n and "__pycache__" not in n]
    except (OSError, subprocess.TimeoutExpired):
        names = []
    return out + [repo / n for n in sorted(names) if (repo / n).is_file()]


def build(repo: Path, runs: Path) -> list[dict]:
    rows = []
    for p in data_files(repo, runs):
        try:
            rel = ("runs/" + str(p.relative_to(runs))) if p.is_relative_to(runs) else str(p.relative_to(repo))
            rows.append(dict(path=rel, bytes=p.stat().st_size, sha256=sha256(p)))
        except OSError as e:                         # 读不了的文件要报出来，不能悄悄漏掉
            rows.append(dict(path=str(p), bytes=0, sha256=None, error=type(e).__name__))
    return rows


def manifest_text(rows: list[dict]) -> str:
    return "".join(f"{r['sha256']}  {r['path']}\n" for r in sorted(rows, key=lambda r: r["path"]) if r["sha256"])


def summarize(rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(group_of(r["path"]), []).append(r)
    table = {g: dict(files=len(v), bytes=sum(r["bytes"] for r in v), digest=hashlib.sha256(manifest_text(v).encode()).hexdigest())
             for g, v in sorted(groups.items())}
    return dict(files=len(rows), bytes=sum(r["bytes"] for r in rows), unreadable=[r["path"] for r in rows if not r["sha256"]],
                manifest_sha256=hashlib.sha256(manifest_text(rows).encode()).hexdigest(), groups=table)


def _check_sums(repo: Path, f: Path) -> dict:
    """一份 `哈希  路径` 文件（路径相对仓库根）现在还对不对得上。"""
    ok, changed, missing = 0, [], []
    try:
        lines = f.read_text().splitlines()
    except OSError:
        return dict(file=str(f.relative_to(repo)), found=False)
    for line in lines:
        if not line.strip():
            continue
        want, name = line.split(None, 1)
        p = repo / name.strip()
        if not p.is_file():
            missing.append(name.strip())
        elif sha256(p) == want:
            ok += 1
        else:
            changed.append(name.strip())
    return dict(file=str(f.relative_to(repo)), found=True, ok=ok, changed=changed, missing=missing)


def _paths_in(obj, runs: Path, out: set) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _paths_in(v, runs, out)
    elif isinstance(obj, list):
        for v in obj:
            _paths_in(v, runs, out)
    elif isinstance(obj, str) and "/runs/" in obj and "\n" not in obj and len(obj) < 400:
        out.add(obj)


def trial_check(repo: Path, runs: Path, spec_path: Path) -> dict:
    """一份评测规格的原始数据还全不全：试验记录、记录里引用的运行目录、记录里写到的证据文件。"""
    spec = json.loads(spec_path.read_text())
    d = runs / "trials" / spec["id"]
    records = sorted(d.glob("*.json")) if d.is_dir() else []
    seen_trials, run_ids, refs, unreadable = set(), set(), set(), []
    for f in records:
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            unreadable.append(f.name)
            continue
        seen_trials.add(rec.get("trial"))
        for it in rec.get("items") or []:
            if it.get("run_id"):
                run_ids.add(it["run_id"])
        _paths_in(rec, runs, refs)
    missing_runs = sorted(r for r in run_ids if not (runs / r / "run.yaml").is_file())
    # 记录里的路径是当时这台电脑上的绝对路径：换成相对 runs/ 的再查，备份到别处以后这个检查照样能跑
    missing_refs = sorted(r for r in refs if not (runs / r.split("/runs/", 1)[1]).exists())
    want = [t["id"] for t in spec.get("trials", [])]
    out = dict(spec=str(spec_path.relative_to(repo)), spec_id=spec["id"], records=len(records), unreadable=unreadable,
               trials_without_record=[t for t in want if t not in seen_trials], run_dirs=len(run_ids), missing_run_dirs=missing_runs,
               referenced_files=len(refs), missing_referenced=missing_refs)
    sums = {}
    for name in ("inputs.sha256", "external.sha256", "results/first_pass.sha256"):
        f = spec_path.parent / name
        if f.is_file() and name != "external.sha256":            # external.sha256 的路径在项目一、二里，不相对这个仓库：不在这里核
            sums[name] = _check_sums(repo, f)
    out["recorded_hashes"] = sums
    return out


def show(s: dict, checks: list[dict]) -> None:
    print(f"原始数据：{s['files']} 个文件，{s['bytes'] / 1e9:.2f} GB；清单的 sha256 {s['manifest_sha256'][:16]}…")
    if s["unreadable"]:
        print(f"**读不了的文件 {len(s['unreadable'])} 个**：{s['unreadable'][:5]}")
    for g, v in s["groups"].items():
        print(f"  {g:<34} {v['files']:>5} 个  {v['bytes'] / 1e6:>8.1f} MB  {v['digest'][:12]}")
    for c in checks:
        print(f"\n== {c['spec']}（{c['spec_id']}）==")
        print(f"试验记录 {c['records']} 条" + (f"，读不出来的 {c['unreadable']}" if c["unreadable"] else "")
              + (f"，**没有记录的试验 {c['trials_without_record']}**" if c["trials_without_record"] else "，规格里的每个试验都有记录"))
        print(f"记录引用的运行目录 {c['run_dirs']} 个" + (f"，**缺 {c['missing_run_dirs']}**" if c["missing_run_dirs"] else "，都在"))
        print(f"记录里写到的文件 {c['referenced_files']} 个" + (f"，**缺 {len(c['missing_referenced'])} 个**：{c['missing_referenced'][:5]}" if c["missing_referenced"] else "，都在"))
        for name, v in c["recorded_hashes"].items():
            if not v.get("found"):
                continue
            tail = "".join([f"；**内容变了**：{v['changed']}" if v["changed"] else "", f"；**不在了**：{v['missing']}" if v["missing"] else ""])
            print(f"当时登记的哈希 {name}：{v['ok']} 个对得上{tail}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(config.runs_dir()), help="运行数据目录（只读）")
    ap.add_argument("--spec", action="append", help="要查完整性的评测规格（可以给多次；不给 = evals/t1_1212/spec.json）")
    ap.add_argument("--write", action="store_true", help="写完整清单（runs/manifest/，本地）和汇总（evals/data_manifest/，进 git）")
    ap.add_argument("--date", default=datetime.now().strftime("%Y%m%d"), help="写文件时用的日期")
    a = ap.parse_args()
    repo, runs = config.REPO, Path(a.runs)
    rows = build(repo, runs)
    s = summarize(rows)
    checks = [trial_check(repo, runs, (repo / p) if not Path(p).is_absolute() else Path(p)) for p in (a.spec or ["evals/t1_1212/spec.json"])]
    show(s, checks)
    if a.write:
        full = runs / "manifest" / f"data_{a.date}.sha256"
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(manifest_text(rows))
        summary = repo / "evals" / "data_manifest" / f"data_{a.date}.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps(dict(made=datetime.now().isoformat(timespec="seconds"), manifest=f"runs/manifest/{full.name}",
                                           copies_known=1, **s, trial_checks=checks), ensure_ascii=False, indent=1) + "\n")
        print(f"\n完整清单 {full}（本地）\n汇总 {summary}")


if __name__ == "__main__":
    main()
