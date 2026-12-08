"""项目二适配器：把 view / observe / pick / place 翻译成项目二 agent/robot.py 的命令序列。

12-12 之前不迁移抓取代码：底下跑的是项目二已经验证过的命令和它自己的安全层（限位、限速、故障即停、覆盖范围）。
每条命令通过 p2_launch.py 在子进程里跑，输出全部落在 runs/<run_id>/p2/，项目二的目录一个字节不写。

抓取的步骤顺序照搬项目二 agent/auto_demo.py 的 DemoLoop._attempt（hover → 最多 4 次自动读尺对正 → pick）。
p2fake：同一套代码，串口和相机换成假的，只用来测试命令通路和写保护，测不了抓取成不成。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from .. import config, library, strategy, tablemap
from ..contracts import Outcome
from .base import Backend, Detection, Observation

LAUNCHER = Path(__file__).with_name("p2_launch.py")
ALIGN_MAX = 4        # 项目二的规程：每个药盒最多对正 4 次
# 往下探的参数：每步 0.03 个 UP（肩约 3 计数），落后多出 12 计数算碰到，碰到后抬 0.04 个 UP 再合爪。
# 2026-12-06 真机量桌面 5 个点：空走时落后 0–5 计数，碰到桌面后每步涨约 3 计数，12 这个门槛 4 个点都在 4–6 步内触发。
# 抓取时连续慢速往下（40 计数/秒，约 2 cm/s），不一步一停：一步一停 24 步用了 21 秒（真机 21:11）。
GUARD_FLAGS = ("--guard-stay", "--guard-lift", 0.12, "--guard-speed", 40, "--touch-max", 0.95, "--touch-push-stop", 8)
GRASP_K_MIN = -0.3          # 抓取高度差量的下限（UP）：和启动器的 K_RANGE[0] 是同一个数，测试里核对
HOLD_LEAD_MAX = 80          # 落后超过这个数算"早早就顶死了"；项目二 agent/robot.py 的 GRIP_CONTACT
# 已经在 park 时不再发 park 的门槛：五个关节离 park 最多差多少计数（项目二 classify_pose 的距离）。项目二自己算"在 park"的范围是 100（PARK_TOL）。
# 真机 12-07 20:41 队列：park 命令走完离 park 21–35，几秒后漂到 40–46（肩、肘慢慢往下），原地再发一次 park 只拉回 5–10 计数。
# 60 = 这些实测都在里面，又明显小于 100；离得更远说明被碰过或掉了，照旧发 park。Claude 按这几次实测定的数，本人可以改
PARK_SKIP_TOL = 60
# 读一次姿态之后，没发过会动的命令、又不超过 STATE_REUSE_S 秒，就用这次的读数，不再开串口读（真机 12-07 22:16）：
# 项目二每开一次机械臂都把目标设成当前读数再上力矩，肩、肘每读一次往下沉 4–5 计数；一件开头原来连读 3 次（安全门、view、安全门），连着两件没找到时读了 8 次，
# 肩沉到 −36、肘沉到 −61。READ_ONLY 里的命令不动机械臂，发了也不作废；别的命令一发就作废（不管成没成）。10 秒是 Claude 定的：
# 一件里从读姿态到 pick 的门检查约 2.5–4 秒（中间是 rtlocate 1.75 秒或 look 3.4 秒），10 秒够用，再久就重读
READ_ONLY = ("rtstate", "rtlocate", "look", "rtsnap", "rtsay")
STATE_REUSE_S = 10.0
HOLD_LEAD_MIN = 20          # 指令 − 读数超过这个数算顶住了。真机 2026-12-06：夹住时 30、40（示范），夹空时 14、10；项目二自己的门槛是 10（HOLD_MARGIN），分不开


class P2Backend(Backend):
    def __init__(self, run_dir: Path, scene: dict, fake: bool = False) -> None:
        m = config.machine()["p2"]
        self.scene, self.fake = scene, fake
        self.name, self.real = ("p2fake", False) if fake else ("p2", True)
        self.root = Path(m["root"]).expanduser()
        self.python = Path(m["python"]).expanduser()
        self.timeout = float(m.get("command_timeout_s", 120))
        self.flipped = {True: "true", False: "false", None: "null"}[m.get("follower_shoulder_flipped")]
        self.park = m.get("park")                      # 停靠姿态覆盖（machine.yaml，本人给的数）；None = 用项目二的
        self.out = Path(run_dir) / "p2"
        self._state: tuple[float, dict] | None = None      # (读的时刻, arm_state 的结果)
        if not self.root.exists() or not self.python.exists():
            raise SystemExit(f"找不到项目二或它的解释器（machine.yaml 的 p2 一节）：{self.root}、{self.python}")

    # ---- 跑一条项目二命令 ----
    def _cmd(self, *words: object, flags: tuple = (), stdin: str | None = None, interactive: bool = False,
             env: dict | None = None, timeout: float | None = None) -> dict:
        """flags：额外给启动器的开关。stdin：喂给命令的输入（测试）。interactive：键盘和提示直接连到本人的终端（rttouch、teleop）。"""
        self.out.mkdir(parents=True, exist_ok=True)
        argv = [str(self.python), str(LAUNCHER), "--p2-root", str(self.root), "--out", str(self.out),
                "--shoulder-flipped", self.flipped, *[str(f) for f in flags]]
        if self.park:
            argv += ["--park", ",".join(str(int(v)) for v in self.park["joints"])]
            if self.park.get("base_min") is not None:
                argv += ["--base-min", str(int(self.park["base_min"]))]
        if self.fake:
            argv.append("--fake")
            for flag, var in (("--fake-front", "RT_P2_FAKE_FRONT"), ("--fake-wrist", "RT_P2_FAKE_WRIST"),
                              ("--fake-front-after", "RT_P2_FAKE_FRONT_AFTER"),
                              ("--fake-grip-stop", "RT_P2_FAKE_GRIP_STOP"),
                              ("--fake-shoulder-floor", "RT_P2_FAKE_SHOULDER_FLOOR")):
                if os.environ.get(var):
                    argv += [flag, os.environ[var]]
        cap = self._adapter().get("grip_cap")      # 当前目标物体的合爪方式；整个抓放过程每条命令都带同一个
        if cap is not None and "--grip-cap" not in argv:
            argv += ["--grip-cap", str(cap)]
        if self._adapter().get("hover_high") and "--hover-high" not in argv:
            argv.append("--hover-high")
        if self._adapter().get("grasp_res") and "--grasp-res" not in argv:
            argv += ["--grasp-res", ",".join(str(int(v)) for v in self._adapter()["grasp_res"])]
        for flag, key in (("--grasp-k", "grasp_k"), ("--place-k", "place_k")):       # 这个物体的示范给的高度差量
            if self._adapter().get(key) is not None and flag not in argv:
                argv += [flag, str(self._adapter()[key])]
        w = [str(x) for x in words]
        if w[0] not in READ_ONLY:
            self._state = None               # 可能动了：之前读的姿态作废（发之前就作废，命令半路出错也不会用旧读数）
        if self.fake and not w[0].startswith("rt"):
            w.append("--quiet")              # 真机上保留项目二的语音播报（动之前出声），假模式不出声
        argv += ["--", *w]
        t0 = time.monotonic()
        limit = timeout or self.timeout
        try:
            done = subprocess.run(argv, cwd=str(self.out), text=True, timeout=limit, check=False,
                                  stdout=subprocess.PIPE, stderr=None if interactive else subprocess.PIPE,
                                  **({} if interactive else {"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}),
                                  env={**os.environ, **(env or {}), "PYTHONDONTWRITEBYTECODE": "1"})
            code, so, se = done.returncode, done.stdout, done.stderr or ""
            res = self._last_json(so) or self._last_json(se)
            if res is None:
                # 错误输出的最后一行带上：串口不在时它是 "could not open port /dev/serial/by-path/…"，一眼能看出是线的问题
                tail = next((ln.strip() for ln in reversed(se.splitlines()) if ln.strip()), "")
                res = {"ok": False, "_no_result": True, "error": "命令没有返回 JSON" + (f"：{tail[-300:]}" if tail else "")}
            elif code and res.get("ok", True):
                res = dict(res, ok=False, error=res.get("error", f"命令退出码 {code}"))
        except subprocess.TimeoutExpired:
            code, se, res = None, "", {"ok": False, "_timeout": True, "error": f"命令超时（{limit:.0f} 秒）"}
        with (self.out / "commands.jsonl").open("a") as f:
            f.write(json.dumps(dict(t=time.time(), words=w, returncode=code, seconds=round(time.monotonic() - t0, 2),
                                    result=res, stderr=se.strip()[-800:]), ensure_ascii=False) + "\n")
        return res

    @staticmethod
    def _last_json(text: str) -> dict | None:
        for line in reversed(text.splitlines()):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    @staticmethod
    def _bad(r: dict) -> Outcome | None:
        """结果不确定的三种情况：超时、没有结果、运动故障。都不许自动重试。"""
        if r.get("_timeout"):
            return Outcome.unknown("timeout", detail={"error": r.get("error")})
        if r.get("_no_result"):
            return Outcome.unknown("no_result", detail={"error": r.get("error")})
        if r.get("fault"):
            return Outcome.unknown("motion_fault", motion={"fault": r["fault"], **{k: r[k] for k in ("joint", "lag", "miss", "bad_reads") if k in r}},
                                   detail={"error": r.get("error")})
        return None

    @staticmethod
    def _refused(r: dict) -> Outcome:
        """项目二自己拒绝了（没动）：认不出姿态、夹爪没张开、不在覆盖范围等。"""
        err = str(r.get("error", ""))
        if "覆盖" in err or "转得太多" in err:
            return Outcome.fail("out_of_coverage", retryable=False, detail={"error": err})
        if "夹爪没张开" in err:
            return Outcome.fail("gripper_not_open", retryable=False, detail={"error": err})
        if "认不出" in err or "不在 park" in err:
            return Outcome.fail("pose_unrecognised", retryable=False, detail={"error": err})
        if "先 pick" in err:
            return Outcome.fail("not_holding", retryable=False, detail={"error": err})
        return Outcome.fail("backend_refused", retryable=False, detail={"error": err})

    def _step(self, *words, flags: tuple = ()) -> tuple[dict, Outcome | None]:
        r = self._cmd(*words, flags=flags)
        bad = self._bad(r)
        if bad is None and not r.get("ok"):
            bad = self._refused(r)
        return r, bad

    @staticmethod
    def _variant_fields(od: dict, var: dict | None, pose: str | None) -> dict:
        """一个姿态的抓法 → 适配器给项目二每条命令带的开关（写进 adapter.json）。"""
        od = {**od, **(var or {})}
        grip, gr, pl = od.get("grip") or {}, od.get("grasp") or {}, od.get("place") or {}
        cap = {"force": "none", "width": grip.get("cap")}.get(grip.get("mode"))     # p2_default / 没写：不带开关，用项目二现在的设置
        guarded = gr.get("mode") == "guarded"        # 往下探到碰到为止再合爪：k 是开始往下探的高度，不是抓取高度
        # limited：高度照示范（固定），合爪用自己的限力合爪（rtgrip），不合到示范的指令。给夹到哪儿厚度都不一样的软物体用
        #（2026-12-06 毛绒挂件：示范合到 2073 / 2100，自动抓那次在 2003 就顶住，按固定指令合会一直顶着）
        # full：软物体，一路合到合爪上限、一直顶着（本人 2026-12-07 定，"夹到不能夹为止"）。高度同样照示范
        full = grip.get("mode") == "full"            # 可以和往下探一起用（软物体：探到底再合到底，本人 2026-12-07）
        limited = guarded or grip.get("mode") in ("limited", "full")
        if limited:
            cap = "none"          # 限力合爪后读数分得出夹没夹住：让项目二搬运途中照常看夹爪读数（有固定上限时它不看），掉了能发现
        # table：按这个位置的桌面高度定下降深度（软物体要夹得深，本人 2026-12-07）。位置要等定位之后才知道，所以这里先填示范的高度，
        # observe 里再用 _table_depth 换成"桌面 + 余量"；换不了（没有桌面数据、离量过的点太远）就留在示范高度，并把抓法记成 fixed
        table = not guarded and gr.get("mode") == "table"
        return dict(pose=pose, grip_cap=cap, align=(od.get("align") or {}).get("mode", "p2_native"),
                    grasp_mode="guarded" if guarded else "table" if table else "fixed", table_clearance=gr.get("clearance_k") if table else None,
                    grasp_k=gr.get("start_k") if guarded else gr.get("k_up"), place_k=pl.get("k_up"), hold_reading=gr.get("hold_reading"),
                    grip_judge=grip.get("judge"), hover_high=od.get("hover") == "high", grasp_res=None if guarded else gr.get("res_counts"),
                    grip_close="full" if full else "limited" if limited else "p2",
                    wrist_photo=bool(gr.get("wrist_photo")))

    def _table_depth(self, fields: dict, center) -> dict:
        """grasp_mode 是 table 的抓法：定位之后，把抓取高度换成"这个位置的桌面 + 余量"。只会比示范的高度更深，不会更浅。

        桌面高度来自量过的桌面点（tablemap）；余量是物体库里写的（本人定的数）。用不了的情况都退回示范高度并说明原因，不自己猜。
        """
        demo_k, clr = fields.get("grasp_k"), fields.get("table_clearance")
        tm = tablemap.table_k(self.scene["id"], float(center[0]), float(center[1])) if clr is not None else None
        why = None
        if clr is None:
            why = "物体库里没有写离桌面的余量（grasp.clearance_k）"
        elif tm is None:
            why = "这个位置没有桌面高度：没量过桌面点，或者离量过的点太远"
        elif tm["k"] + clr < GRASP_K_MIN:
            why = f"算出来的高度 {tm['k'] + clr:.3f} 低于允许的下限 {GRASP_K_MIN}"
        elif demo_k is not None and tm["k"] + clr >= demo_k:
            why = "示范的高度已经不比\"桌面 + 余量\"高"
        if why:
            return dict(fields, grasp_mode="fixed", depth=dict(source="demo", k=demo_k, table=tm, clearance=clr, why=why))
        k = round(tm["k"] + clr, 3)
        return dict(fields, grasp_k=k, depth=dict(source="table", k=k, table=tm, clearance=clr, demo_k=demo_k))

    def _adapter(self) -> dict:
        p = self.out / "adapter.json"
        return json.loads(p.read_text()) if p.exists() else {"look_seq": 0}

    # ---- 接口 ----
    def arm_state(self) -> dict:
        if self._state and time.monotonic() - self._state[0] <= STATE_REUSE_S:
            t, st = self._state
            return dict(st, detail=dict(st["detail"], reused_s=round(time.monotonic() - t, 1)))     # 没动过：用刚才的读数，不再开串口
        r = self._cmd("rtstate")
        if not r.get("ok"):
            return dict(ok=False, pose="unknown", gripper="unknown", detail=r)
        kind = r.get("pose_kind")
        pose = "start" if r.get("at_start") else {"park": "park", "table": "table", "high": "table", "bin": "carry"}.get(kind, "unknown")
        st = dict(ok=True, pose=pose, gripper="open" if r.get("gripper_open") else "closed",
                  detail={k: r.get(k) for k in ("joints", "pose_kind", "nearest", "distance")})
        self._state = (time.monotonic(), st)
        return st

    def view(self, region: str) -> Outcome:
        want = self.scene["regions"][region]["view_pose"]
        if want == "park":
            # 已经停在 park（上一件放完就停在这里）：不再发一条原地的 park（真机 12-07 20:41 每条 4.1–4.4 秒，关节几乎不动）。
            # 只读一次关节（约 0.5 秒）；离 park 稍远一点（PARK_SKIP_TOL 以外）照旧发，让它回到拍空桌面照片时的位置
            st = self.arm_state()
            if st.get("pose") == "park" and (st["detail"].get("distance") is not None and st["detail"]["distance"] <= PARK_SKIP_TOL):
                return Outcome.ok(claims={"region_visible": region}, detail={"moved": False, "park_distance": st["detail"]["distance"]})
            r, bad = self._step("park")
            return bad or Outcome.ok(claims={"region_visible": region}, detail={"at": r.get("at")})
        if self.arm_state().get("pose") == "start":
            return Outcome.ok(claims={"region_visible": region}, detail={"moved": False})
        r, bad = self._step("park")
        if bad:
            return bad
        r, bad = self._step("start")
        return bad or Outcome.ok(claims={"region_visible": region}, detail={"at": r.get("at")})

    def observe(self, region: str, objects: list[str], whole_only: bool = False) -> Observation:
        known = self.scene.get("p2", {}).get("detects", [])
        oid = objects[0]
        if len(objects) != 1:
            return Observation(False, "unsupported_object", detail={"error": "项目二适配器一次只找一个物体"})
        od = library.obj(oid)
        if oid in known:
            r = self._cmd(*(("look", "--pad") if region == "pad" else ("look",)))
        else:
            # 新登记的物体：用登记的外观在做差结果里找（见 p2_launch.rtlocate），其余沿用项目二
            odir = config.lib_dir() / "objects" / oid
            empty = config.lib_dir() / "scenes" / self.scene["id"] / f"empty_{region}.png"
            if not (odir / "appearance.npz").exists() or not empty.exists():
                return Observation(False, "unsupported_object", detail={"error": f"{oid} 没有登记外观，或场景没有 {empty.name}"})
            from ..register import padded_box       # 只在找新物体时才需要 OpenCV

            roi = padded_box(self.scene["regions"][region]["bounds_px"])
            others = [str(p) for p in sorted((config.lib_dir() / "objects").glob("*/appearance.npz")) if p.parent.name != oid]
            r = self._cmd("rtlocate", odir / "appearance.npz", empty, json.dumps(roi), region, json.dumps(others), *(("0",) if whole_only else ()))
        cam, img = r.get("camera_check") or {}, r.get("image")
        if not r.get("ok"):
            err = str(r.get("error", ""))
            code = "camera_moved" if cam.get("status") == "moved" else "view_blocked" if "起始姿势" in err else "camera_error"
            return Observation(False, code, image=img, camera=cam, detail={"error": err})
        # 物体库里按摆放姿态分了抓法（poses）的：认出哪个姿态就用哪一份，没写的项用物体的默认值；这个姿态没有抓法就记下来，pick 会拒绝
        pose, variants = r.get("pose") if r.get("found") else None, od.get("poses")
        fallback = None
        if variants and (r.get("pose_rivals") or r.get("split")):
            def mode_of(name):
                return ((variants.get(name) or {}).get("grasp") or {}).get("mode", "fixed") if variants.get(name) is not None else None

            alts = [a for a in [*r.get("pose_rivals", []), *(variants if r.get("split") else [])] if a != pose and mode_of(a) == "guarded"]
            if alts and mode_of(pose) != "guarded":
                if (variants.get(pose) or {}).get("hover") == "high" and not r.get("split"):
                    # 可能是立着的高物体：先按它来（悬停抬高，对两种姿态都安全）；夹空了再换成"往下探"的那个姿态（pick 里局部重试）
                    fallback = alts[0]
                else:
                    # 姿态分不清，或者它是从连在一起的一大块里拆出来的（旁边贴着别的东西）：直接用"往下探"的——不依赖固定高度，碰到什么都会停
                    pose = alts[0]
        var = (variants or {}).get(pose) if variants else {}
        ad = self._adapter()
        fields = self._variant_fields(od, var, pose)
        if fields["grasp_mode"] == "table" and r.get("found"):
            fields = self._table_depth(fields, r["center_ref"])
        ad["depth"] = fields.get("depth")              # 上一次定位留下的不带到这一次
        ad.update(look_seq=ad["look_seq"] + 1, look_region=region, pose_supported=bool(not variants or var is not None) if r.get("found") else None,
                  **fields,
                  fallback=self._variant_fields(od, variants[fallback], fallback) if fallback else None,
                  # 规则库对这次定位怎么说（只记录、不改执行：执行用的还是上面物体库里写的抓法）。pick 把它带进结果，证据从那里来
                  strategy=dict(strategy.explain(od, pose, r, fields), pose_read=r.get("pose"), ambiguous=bool(r.get("pose_rivals")),
                                split=bool(r.get("split"))) if r.get("found") else None)
        (self.out / "adapter.json").write_text(json.dumps(ad))
        if not r.get("found"):
            return Observation(True, image=img, camera=cam, detail={"reason": r.get("reason")})
        c = r["center_ref"]
        if od.get("detect", {}).get("method") == "register_diff":
            from ..register import in_bounds

            if not in_bounds(c, self.scene["regions"][region]["bounds_px"]):         # 找到了，但中心不在这个区域里：不算这个区域的
                return Observation(True, image=img, camera=cam, detail={"reason": "outside_region", "center_ref": c})
        c = r["center_ref"]
        det = Detection(oid, region, dict(x=float(c[0]), y=float(c[1]), yaw=float(r["angle_deg"])), bool(r.get("reachable")),
                        mm_per_px=(r.get("error") or {}).get("mm_per_px"),
                        extra={"p2_seq": ad["look_seq"], "snapped": bool(r.get("snapped")), "method": r.get("method"),
                               "pose": pose, "pose_rivals": r.get("pose_rivals", []),
                               # 立着的细长物体：它的底在哪（验证"放在哪"用这个点，不用轮廓中心）
                               **({"base_px": {"x": float(r["base_ref"][0]), "y": float(r["base_ref"][1])}} if r.get("base_ref") else {})})
        return Observation(True, detections=[det], image=img, camera=cam)

    def pick(self, obs_row: dict) -> Outcome:
        # 项目二的 hover 用的是"上一次 look 的目标"。验证器或别的 locate 之后，旧句柄对应的目标已经被换掉了。
        if obs_row.get("extra", {}).get("p2_seq") != self._adapter()["look_seq"]:
            return Outcome.refuse("stale_observation")
        if self._adapter().get("pose_supported") is False:       # 认出的姿态在物体库里没有抓法（或者认不出姿态）：不拿别的姿态的抓法去试
            return Outcome.refuse("pose_unsupported", detail={"pose": self._adapter().get("pose")})
        images: list[str] = []

        def soft(reason: str, **detail) -> Outcome:
            _, bad = self._step("park")          # 软失败：回 park 让出画面，再报告
            return bad or Outcome.fail(reason, evidence={"images": images}, detail={**detail, "strategy": self._adapter().get("strategy")})

        tried = []
        while True:
            got = self._grasp_once(obs_row, images, soft)
            if isinstance(got, Outcome):
                return got
            status, p, info = got
            tried.append(dict(pose=self._adapter().get("pose"), mode=self._adapter().get("grasp_mode"), status=status,
                              gripper=p.get("gripper"), command=p.get("command")))
            fb = self._adapter().get("fallback")
            if status == "empty" and fb:
                # 局部重试：按"立着"夹空了，换成另一个姿态的抓法再来一次（夹爪已经张开；项目二的 hover 会从现在的位置直接过去）
                ad = self._adapter()
                ad.update(fb, fallback=None)
                (self.out / "adapter.json").write_text(json.dumps(ad))
                continue
            break
        if status == "empty":
            return soft("empty_grasp", gripper=p.get("gripper"), command=p.get("command"), tried=tried)
        # 12-04 起合爪有上限（GRIP_CAP），夹爪读数分不出夹没夹住：holding 是 null，这里如实写"不知道"
        return Outcome.ok(claims={"object_in_gripper": p.get("holding")}, evidence={"images": images},
                          detail={**info, "gripper": p.get("gripper"), "command": p.get("command"), "judged": p.get("holding") is not None,
                                  "pose": self._adapter().get("pose"), "grasp_k": self._adapter().get("grasp_k"), "tried": tried,
                                  "strategy": self._adapter().get("strategy"),
                                  # 和示范时夹住的读数差多少：只记录，不拿来判成败（差多少算不对还没有数据）
                                  "hold_vs_demo": None if self._adapter().get("hold_reading") is None or p.get("gripper") is None
                                  else int(p["gripper"] - self._adapter()["hold_reading"])})

    def _pin_grip(self, p: dict) -> None:
        """合到底时读数可以越过项目二的"夹住"上限，它搬运途中的夹爪检查会误报掉了：之后的命令带上这个固定指令，它就不查。"""
        ad = self._adapter()
        ad["grip_cap"] = int(p["command"])
        (self.out / "adapter.json").write_text(json.dumps(ad))

    def _grasp_once(self, obs_row: dict, images: list, soft):
        """按 adapter.json 里现在的抓法走一遍：悬停 →（对正）→ 下降 / 往下探 → 合爪 → 判断。
        返回 Outcome（要直接上报的失败或拒绝），或者 ("held" | "empty", 合爪结果, 细节)。夹空时夹爪已经张开，手臂还在抓取处。"""
        _, bad = self._step("hover")
        if bad:
            return bad
        calls = 0
        mode = self._adapter().get("align", "p2_native")
        if mode not in ("p2_native", "none"):
            return Outcome.refuse("backend_refused", detail={"error": f"对正方式 {mode!r} 还没有实现"})
        # none：通用规则里的"直接下降"。只该用在比两指开口窄得多的物体上，见 docs/roadmap.md 2026-12-06 的统计。
        if mode == "p2_native" and not obs_row["extra"].get("snapped"):          # 放置垫上原样夹回时项目二不读尺、不对正
            for calls in range(1, ALIGN_MAX + 1):
                w, bad = self._step("wrist")
                if bad:
                    return bad
                images += [p for p in (w.get("auto_image"), w.get("raw")) if p]
                edges = w.get("auto_edges")
                if not isinstance(edges, dict) or not edges.get("ok"):
                    return soft("align_low_confidence", edges=edges)
                al = self._cmd("align", "--strict", edges["left"], edges["right"])
                bad = self._bad(al)
                if bad:
                    return bad
                if not al.get("ok"):
                    return soft("align_refused", error=al.get("error"))
                if al.get("aligned"):
                    break
                if not al.get("moved"):
                    return soft("align_no_progress")
            else:
                return soft("align_limit")
        if self._adapter().get("wrist_photo"):
            # 只留档：悬停时手腕相机拍一张（以后做"手腕相机对准朝向"要用的素材）。项目二的读尺是给药盒写的，读不读得出来都不管
            w = self._cmd("wrist")
            images += [p for p in (w.get("auto_image"), w.get("raw")) if p]
        guard = None
        if self._adapter().get("grasp_mode") == "guarded":
            # 没有示范的姿态（本人 2026-12-06 定）：降到开始高度，连续慢速往下探，碰到（桌面或物体）就停、抬一点，再合爪
            _, bad = self._step("descend")
            if bad:
                return bad
            guard, bad = self._step("rtguard", self.out / f"guard_{self._adapter()['look_seq']}.json", flags=GUARD_FLAGS)
            if bad:
                return bad
            if not guard.get("contact"):
                return soft("no_contact", k_trigger=guard.get("k_trigger"), guard_reason=guard.get("reason"))
            full = self._adapter().get("grip_close") == "full"
            p, bad = self._step("rtgrip", flags=("--grip-full",) if full else ())     # 默认合到刚好顶住为止；软物体合到底
            if not bad and full and p.get("holding"):
                self._pin_grip(p)
        elif self._adapter().get("grip_close") in ("limited", "full"):
            # 高度照示范：降到示范的抓取高度（项目二的 descend，带 --grasp-k）。合爪：limited 合到刚好顶住为止；full（软物体）一路合到底、一直顶着
            _, bad = self._step("descend")
            if bad:
                return bad
            full = self._adapter().get("grip_close") == "full"
            p, bad = self._step("rtgrip", flags=("--grip-full",) if full else ())
            if not bad and full and p.get("holding"):
                self._pin_grip(p)
        else:
            p, bad = self._step("pick")
        if bad:
            return bad
        if p.get("holding") is None and self._adapter().get("grip_judge") == "lead" and None not in (p.get("gripper"), p.get("command")):
            # 合到示范时的指令就停（项目二不判断）：物体把夹爪顶住，读数就停在指令前面；空夹时读数跟到指令
            lead = p["command"] - p["gripper"]
            p["holding"] = bool(lead > HOLD_LEAD_MIN)
            if lead > HOLD_LEAD_MAX:          # 比示范时早得多就顶住了：夹的不是示范的那个部位。不带着这么大的力搬，张开、回去
                _, bad = self._step("grip", "open")
                return bad or soft("grip_stalled_early", gripper=p["gripper"], command=p["command"])
        info = {"align": mode, "align_calls": calls, "guard": guard and {k: guard.get(k) for k in ("k", "k_trigger", "k_hold", "push")},
                "depth": self._adapter().get("depth")}
        if p.get("holding") is False:
            if p.get("at") != "hover":        # 项目二自己的 pick 夹空时已经张开、回到上方；别的情况这里张开
                _, bad = self._step("grip", "open")
                if bad:
                    return bad
            return "empty", p, info
        return "held", p, info

    def place(self, slot: str, picked_from: str | None, rest_at: str | None = None) -> Outcome:
        s = self.scene["slots"][slot]
        how = s.get("p2") or {}
        if "carry" in how:
            words = ["carry", *how["carry"]]
        elif how.get("carry_to_pose"):
            if picked_from != how.get("only_from_region"):
                return Outcome.refuse("backend_refused", detail={"error": f"项目二只支持从 {how.get('only_from_region')} 夹起后放到这个槽位"})
            words = ["carry", "--to-pose", s["pose_px"]["x"], s["pose_px"]["y"], s["pose_px"]["yaw"]]     # 数来自场景库，不来自任务层
        else:
            return Outcome.refuse("backend_refused", detail={"error": f"槽位 {slot} 没有项目二的放置方式"})
        if rest_at:
            # 项目二 carry 松手后总是先回 park；带 --to-start 再走到起始姿势。所以能停的只有这两处
            want = self.scene["regions"][rest_at]["view_pose"]
            if want not in ("park", "start"):
                return Outcome.refuse("backend_refused", detail={"error": f"项目二放完只能停在 park 或起始姿势，{rest_at} 的拍照姿态是 {want}"})
            words = [w for w in words if w != "--to-start"] + (["--to-start"] if want == "start" else [])
        r, bad = self._step(*words)
        if bad:
            return bad
        ev = {"images": [p for p in (r.get("check_image"),) if p]}
        if not r.get("placed"):
            return Outcome.fail("dropped", retryable=False, claims={"object_at_slot": False}, evidence=ev, detail={"reason": r.get("reason")})
        # placed 只表示路线走完了（项目二 12-04 起途中不再看夹爪读数），东西在不在槽位要验证器看
        return Outcome.ok(claims={"object_at_slot": "route_completed"}, evidence=ev,
                          detail={"at": r.get("at"), "seconds": r.get("seconds")}, motion={"max_lag_counts": r.get("max_lag")})

    def park(self) -> Outcome:
        r, bad = self._step("park")
        return bad or Outcome.ok(claims={"arm_parked": True})

    def recover(self) -> Outcome:
        r, bad = self._step("recover")
        return bad or Outcome.ok(claims={"arm_parked": True}, detail={k: r.get(k) for k in ("recovered_from", "nearest", "gripper_opened")})
