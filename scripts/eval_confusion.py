"""离线检查"认错物体"：库里每个物体的每张登记照片，会被认成谁。不碰硬件，只读 libraries/objects/*/registration.json。

每张照片留出来（它自己的物体的外观用其余照片重建），然后问每个登记过的物体"这一块算不算你的"。
old = 只看自己（尺寸用全部照片的范围）；new = 尺寸只用同一区域的照片，并且和库里别的物体比一遍、最像谁才算谁（register.claim）。
药盒是项目二原生的物体，没有登记外观，不在这里面。

用法：.venv/bin/python scripts/eval_confusion.py
"""
from __future__ import annotations

import json

import numpy as np

from nexarm_rt import config, register


def load(lib=None) -> dict[str, list[dict]]:
    out = {}
    for f in sorted(((lib or config.lib_dir()) / "objects").glob("*/registration.json")):
        out[f.parent.name] = [dict(p, hist=np.asarray(p["hist"], np.float32)) for p in json.loads(f.read_text())["photos"]]
    return out


def evaluate(fps: dict[str, list[dict]]) -> dict:
    full = {o: register.build_appearance(v) for o, v in fps.items()}
    rows = []
    for o, v in fps.items():
        for i, fp in enumerate(v):
            apps = dict(full, **{o: register.build_appearance([g for j, g in enumerate(v) if j != i])})
            old = sorted(y for y, a in apps.items() if register.match(fp, a)["match"])
            new = sorted(y for y, a in apps.items()
                         if register.claim(fp, a, [b for z, b in apps.items() if z != y], fp.get("region")))
            rows.append(dict(object=o, photo=i + 1, region=fp.get("region"), pose=fp.get("pose"), old=old, new=new))

    def count(key):
        return dict(photos=len(rows), found=sum(r["object"] in r[key] for r in rows),
                    taken_for_another=sum(any(y != r["object"] for y in r[key]) for r in rows))

    return dict(old=count("old"), new=count("new"), rows=rows)


if __name__ == "__main__":
    res = evaluate(load())
    for r in res["rows"]:
        flag = "" if r["old"] == r["new"] == [r["object"]] else "   <--"
        print(f"{r['object']:6s} {r['photo']:02d} {str(r['region']):6s} {str(r['pose']):9s} old={','.join(r['old']) or '-':18s} new={','.join(r['new']) or '-'}{flag}")
    print(json.dumps({k: res[k] for k in ("old", "new")}, ensure_ascii=False))
