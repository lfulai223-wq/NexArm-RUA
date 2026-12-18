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
READ_ONLY = ("rtstate", "rtlocate", "look", "rtsnap", "rtsay", "rtaim", "rtjstate", "rtlookpad")    # rtaim 只改项目二的目标；rtlookpad 只拍照（2026-12-12），都不开串口
STATE_REUSE_S = 10.0
# "区域是不是空的"（region_clear）只看区域范围往中心收到这个比例以内。Claude 定的，按存档的 32 张放置垫验证照片离线算的（2026-12-06/07 的真机运行，
# 相机对齐当成没偏）：不收时有 3 张在垫子左边缘多出 200–820 像素的一块（机械臂停在起始姿势、它的线，或者起点区靠垫子那边的挂件）；
# 收到 0.85 以后 21 张有块（最小 355 像素，是立着的杯子）、11 张是 0。这 11 张里 7 张验证器当时判的就是没找到物体，另 4 张判的是放偏，
# 其中 2 张看了图：垫子确实是空的（一张是把起点区的挂件当成了垫子上的，一张是把机械臂的线认成了药盒）。真相机上没试过，12-11 冒烟测试时对
CLEAR_SHRINK = 0.85
GRIP_MAX_STOCK = 2100      # 项目二的夹爪上限（agent/robot.py 的 GRIP_MAX、LIMITS[5,1]）。物体库 grip_max 只许比它大；测试里和项目二核对
HOLD_LEAD_MIN = 20          # 指令 − 读数超过这个数算顶住了。真机 2026-12-06：夹住时 30、40（示范），夹空时 14、10；项目二自己的门槛是 10（HOLD_MARGIN），分不开
# 按手腕相机对正（align.mode: wrist_ref）时物体库要写的几项；少一项就拒绝，不替它补数
WRIST_ALIGN_KEYS = ("wrist_rel", "tol_ref_px", "step_max_ref_px", "total_max_ref_px", "calls_max", "min_score")
# 可以不写的：act（不写 = true，按手腕相机平移对正；false = 只看不动，本人 2026-12-09 03:5x 为立着的瓶子定）
WRIST_ALIGN_OPTIONAL = ("act",)
# 物体库 aim_correct 唯一认的值：瞄的点沿合爪方向抵消手教表的开环落点误差，场在场景库的这个文件里（2026-12-12，见 p2_launch.rtaim）
AIM_CORRECT_FIELD = "landing_field"
LANDING_FIELD_FILE = "landing_field.json"


class P2Backend(Backend):
    def __init__(self, run_dir: Path, scene: dict, fake: bool = False) -> None:
        m = config.machine()["p2"]
        self.scene, self.fake = scene, fake
        self.name, self.real = ("p2fake", False) if fake else ("p2", True)
        self.root = Path(m["root"]).expanduser()
        self.python = Path(m["python"]).expanduser()
        self.timeout = float(m.get("command_timeout_s", 120))
        self.flipped = {True: "true", False: "false", None: "null"}[m.get("follower_shoulder_flipped")]
        self.park_cfg = m.get("park")                  # 停靠姿态覆盖（machine.yaml，本人给的数）；None = 用项目二的。不叫 park：那是下面的方法
        # 物体库 grip_max 最多放到这里，新物体录示范时夹爪也放到这里（machine.yaml 的 p2.grip_max_ceiling：本人 2026-12-13 先定 2573，
        # 同日给筷子改成 2601）；None = 没定，写了 grip_max 的物体拒绝，新物体不录示范
        self.grip_ceiling = m.get("grip_max_ceiling")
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
        if not self.fake:
            # 开串口时保持上一条指令（本人 2026-12-09 同意）：运行、采集各用各的 --out，真机的记录要所有命令共用一个。
            # 假模式不给：启动器用 --out 里的那份，和假串口的位置文件同一个范围，测试也碰不到真机的记录
            argv += ["--hold-file", str(config.runs_dir() / "arm_hold.json")]
        # 从臂串口的独占锁：真机上所有命令（各次运行、采集、桥接）共用 runs/ 里的一把；假模式各用各的 --out 里的
        argv += ["--port-lock", str((self.out if self.fake else config.runs_dir()) / "follower_port.lock")]
        if self.park_cfg:
            argv += ["--park", ",".join(str(int(v)) for v in self.park_cfg["joints"])]
            if self.park_cfg.get("base_min") is not None:
                argv += ["--base-min", str(int(self.park_cfg["base_min"]))]
        if self.fake:
            argv.append("--fake")
            for flag, var in (("--fake-front", "RT_P2_FAKE_FRONT"), ("--fake-wrist", "RT_P2_FAKE_WRIST"),
                              ("--fake-front-after", "RT_P2_FAKE_FRONT_AFTER"),
                              ("--fake-wrist-after-grip", "RT_P2_FAKE_WRIST_AFTER_GRIP"),
                              ("--fake-wrist-shift", "RT_P2_FAKE_WRIST_SHIFT"),
                              ("--fake-servo", "RT_P2_FAKE_SERVO"),
                              ("--fake-wrist-bump", "RT_P2_FAKE_WRIST_BUMP"),
                              ("--fake-grip-stop", "RT_P2_FAKE_GRIP_STOP"),
                              ("--fake-shoulder-floor", "RT_P2_FAKE_SHOULDER_FLOOR")):
                if os.environ.get(var):
                    argv.append(f"{flag}={os.environ[var]}")        # 写成 --x=值：值以负号开头（例如平移量）时 argparse 不会当成开关
            if os.environ.get("RT_P2_FAKE_NO_HOLD"):
                argv.append("--no-hold")              # 只在假模式：测试里重现项目二原来"开串口把目标设成读数"的样子
        cap = self._adapter().get("grip_cap")      # 当前目标物体的合爪方式；整个抓放过程每条命令都带同一个
        if cap is not None and "--grip-cap" not in argv:
            argv += ["--grip-cap", str(cap)]
        gm = self._adapter().get("grip_max")       # 窄物体放宽夹爪上限（物体库顶层 grip_max）：同一个物体的每条命令都带，搬运、回停放位时才不会被项目二截回 2100 松手
        given = any(str(x).startswith("--grip-max=") or str(x) == "--grip-max" for x in argv)
        if gm is not None and not given:
            argv.append(f"--grip-max={gm}")
        if (given or gm is not None) and "--grip-max-ceiling" not in argv:
            argv += ["--grip-max-ceiling", "null" if self.grip_ceiling is None else str(self.grip_ceiling)]
        if self._adapter().get("hover_high") and "--hover-high" not in argv:
            argv.append("--hover-high")
        if self._adapter().get("hover_extra") is not None and not any(str(x).startswith("--hover-extra") for x in argv):
            argv.append(f"--hover-extra={self._adapter()['hover_extra']}")      # 没有 --hover-high、超范围、负数：启动器拒绝，不悄悄忽略
        if self._adapter().get("grasp_res") and "--grasp-res" not in argv:
            argv += ["--grasp-res", ",".join(str(int(v)) for v in self._adapter()["grasp_res"])]
        if self._adapter().get("place_at_hover") and "--place-k-hover" not in argv:
            argv.append("--place-k-hover")
        if self._adapter().get("wrist_rel") is not None and "--wrist-rel" not in argv:
            argv += ["--wrist-rel", str(int(self._adapter()["wrist_rel"]))]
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
            # flags：给启动器的开关（不含解释器和启动器路径、不含命令本身）——事后能查每条命令带了哪些物体相关的开关（例如 --grip-max）
            f.write(json.dumps(dict(t=time.time(), words=w, flags=argv[2:argv.index("--")], returncode=code, seconds=round(time.monotonic() - t0, 2),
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
        # hover：就在悬停高度合爪，不再往下（本人 2026-12-08 定：立着的瓶子夹空后，回到悬停直接夹住搬走；悬停时瓶子已经在两指之间）。
        # 合爪只用限力或合到底（rtgrip）；松手高度写 place.at: hover 时跟着这次目标的悬停高度走（见 p2_launch.install_place_at_hover）
        at_hover = not guarded and gr.get("mode") == "hover"
        if at_hover and not limited:
            cap = "none"
        place_hover = pl.get("at") == "hover"
        # wrist_ref：到了夹取高度按手腕相机平移对正，对正的标准是本人手摆瓶子拍的参考画面（本人 2026-12-08 定，见 nexarm_rt.wristref）。
        # 手腕旋转固定成"底座 + wrist_rel"，画面朝向才和参考一样
        al = od.get("align") or {}
        wref = al.get("mode") == "wrist_ref"
        return dict(pose=pose, grip_cap=cap, align=al.get("mode", "p2_native"),
                    align_cfg={k: al.get(k) for k in (*WRIST_ALIGN_KEYS, *WRIST_ALIGN_OPTIONAL)} if wref else None, wrist_rel=al.get("wrist_rel") if wref else None,
                    wrist_ref=None,
                    grasp_mode="guarded" if guarded else "table" if table else "hover" if at_hover else "fixed",
                    table_clearance=gr.get("clearance_k") if table else None,
                    grasp_k=gr.get("start_k") if guarded else None if at_hover else gr.get("k_up"),
                    place_k=None if place_hover else pl.get("k_up"), place_at_hover=place_hover,
                    # pin：夹住后把合爪指令定住（项目二搬运途中就不按读数判掉没掉）。12-08 三次限力夹瓶身，搬运时读数往指令那边滑 24 计数，
                    # 被项目二判成"掉了"、当场松开，搬运前那张手腕照片里瓶子还在爪里
                    grip_pin=bool(grip.get("pin")), hold_reading=gr.get("hold_reading"),
                    grip_judge=grip.get("judge"), hover_high=od.get("hover") == "high",
                    # hover_extra_k：抬高悬停再往上加几个 UP，到了正上方再一次竖直下去（本人 2026-12-09 04:2x，立着的瓶子）
                    hover_extra=od.get("hover_extra_k"), grasp_res=None if guarded else gr.get("res_counts"),
                    grip_close="full" if full else "limited" if limited or at_hover else "p2",
                    wrist_photo=bool(gr.get("wrist_photo")),
                    # aim：base = 瞄瓶底点（rtlocate 的 base_ref），不瞄轮廓中心（本人 2026-12-09 为立着的瓶子定）
                    aim=od.get("aim", "center"),
                    # aim_correct：landing_field = 悬停之前沿合爪方向抵消项目二手教表的开环落点误差（场景库 landing_field.json，2026-12-12 加）。
                    # 库里手写在立着的瓶子、杯子上；2026-12-18 起 capture fit 按规则 tall_landing_correct 给示范高的新物体写（带 aim_correct_rule）。
                    # 不认识的值在 observe 里报 unsupported_object，不忽略
                    aim_correct=od.get("aim_correct"),
                    # grip_max：窄物体（眼药水瓶、筷子）项目二的夹爪上限 2100 合到底还留缝，放宽到这个指令（本人 2026-12-13 定，上限 machine.yaml 的 p2.grip_max_ceiling）。
                    # 写在物体库顶层，不写在 grip 里：capture fit 会整个换掉 grip。2026-12-18 起 capture fit 在示范合爪指令超过 2100 时自己写
                    #（= 那个指令，grip_max_source.by 记着是 fit 写的）；grip.cap 超过它（没写就是 2100）的物体在 observe 里拒绝，见 grip_cap_ok
                    grip_max=od.get("grip_max"))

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

    @staticmethod
    def _wrist_ref_check(oid: str, pose: str, fields: dict) -> dict:
        """这个物体、这个姿态有没有能用的参考画面（只看 ref.json，不读照片；照片在 pick 时才读）。"""
        d = config.lib_dir() / "objects" / oid / "wrist_ref" / pose
        meta = json.loads((d / "ref.json").read_text()) if (d / "ref.json").exists() else None
        missing = [k for k in WRIST_ALIGN_KEYS if (fields.get("align_cfg") or {}).get(k) is None]
        why = None
        if missing:
            why = f"物体库 {oid} 的 {pose} 按手腕相机对正，但没写 align 的 {missing}"
        elif meta is None:
            why = f"{oid} 的 {pose} 还没有手腕参考画面：先拍（rt capture wristref --object {oid} --pose {pose}）"
        elif meta.get("wrist_rel") != fields.get("wrist_rel"):
            why = f"参考画面是手腕固定在 {meta.get('wrist_rel')} 拍的，物体库现在写的是 {fields.get('wrist_rel')}：画面朝向不一样，要重拍"
        elif meta.get("grasp_k") != fields.get("grasp_k"):
            why = f"参考画面是在抓取高度 {meta.get('grasp_k')} 拍的，物体库现在写的是 {fields.get('grasp_k')}：要重拍"
        elif not (meta.get("jacobian") or {}).get("J"):
            why = "参考画面没有标定（挪多少、画面动多少），要重拍"
        else:
            # 照片和掩码不进 git：和 ref.json 里记的哈希核对，被换过或者不在了就不用
            for sh in meta.get("shots", []):
                for name, key in ((sh.get("image"), "sha256"), (sh.get("mask"), "mask_sha256")):
                    f = d / str(name)
                    if not f.exists() or (sh.get(key) and library._sha256(f) != sh[key]):
                        why = f"参考画面的 {name} 不在了，或者和 ref.json 记的不是同一张：要重拍（rt capture wristref --object {oid} --pose {pose}）"
                        break
                if why:
                    break
        return dict(dir=str(d), ok=why is None, why=why, captured=(meta or {}).get("captured"))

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

    def near_park(self, seen: list[int] | None = None) -> dict:
        """rt capture park：seen 不给 = 读一次、说能不能走和怎么走（rtnearpark plan，不走；和 rtstate 一样会上力矩）；
        给了 = 确认时读到的 5 个关节，重新检查后按关节直线慢速走到停放位（rtnearpark move，会动）。"""
        if seen is None:
            return self._cmd("rtnearpark", "plan")
        return self._cmd("rtnearpark", "move", ",".join(str(int(v)) for v in seen[:5]))

    def view(self, region: str) -> Outcome:
        want = self.scene["regions"][region]["view_pose"]
        if want == "park":
            # 已经停在 park（上一件放完就停在这里）：不再发一条原地的 park（真机 12-07 20:41 每条 4.1–4.4 秒，关节几乎不动）。
            # 只读一次关节（约 0.5 秒）；离 park 稍远一点（PARK_SKIP_TOL 以外）照旧发，让它回到拍空桌面照片时的位置
            st = self.arm_state()
            if st.get("pose") == "park" and (st["detail"].get("distance") is not None and st["detail"]["distance"] <= PARK_SKIP_TOL):
                return Outcome.ok(claims={"region_visible": region}, detail={"moved": False, "park_distance": st["detail"]["distance"]})
            r, bad = self._step("park")
            return bad or Outcome.ok(claims={"region_visible": region}, detail={"at": r.get("at"), "joints": r.get("joints")})
        if self.arm_state().get("pose") == "start":
            return Outcome.ok(claims={"region_visible": region}, detail={"moved": False})
        r, bad = self._step("park")
        if bad:
            return bad
        r, bad = self._step("start")
        return bad or Outcome.ok(claims={"region_visible": region}, detail={"at": r.get("at"), "joints": r.get("joints")})

    def locate_registered(self, oid: str, region: str, whole_only: bool = False) -> dict:
        """新登记的物体：用登记的外观在支架相机的做差结果里找（见 p2_launch.rtlocate）。只读：不开从臂串口。
        返回 rtlocate 的结果；用不了时 {ok: False, code, error}（没登记外观 / 空桌面照片和记录对不上）。"""
        odir = config.lib_dir() / "objects" / oid
        empty = config.lib_dir() / "scenes" / self.scene["id"] / f"empty_{region}.png"
        if not (odir / "appearance.npz").exists():
            return dict(ok=False, code="unsupported_object", error=f"{oid} 没有登记外观")
        # 空桌面照片不进 git：用之前和它的记录核对（哈希、拍照姿态、停靠姿态的设置），对不上就不做差，停下等人重拍
        stale = library.empty_photo_problem(self.scene, region)
        if stale:
            return dict(ok=False, code="empty_photo_stale", error=stale)
        from ..register import padded_box       # 只在找新物体时才需要 OpenCV

        bounds = self.scene["regions"][region]["bounds_px"]
        roi = padded_box(bounds)
        others = [str(p) for p in sorted((config.lib_dir() / "objects").glob("*/appearance.npz")) if p.parent.name != oid]
        # 支架相机竖直线的消失点（场景库 cameras.stand.vertical_vp_px）：认立着的瓶子按它在画面里的位置算"竖直"（2026-12-12 加）
        vp = ((self.scene.get("cameras") or {}).get("stand") or {}).get("vertical_vp_px")
        # bounds：启动器只在区域范围里挑（和下面 observe 的 outside_region 同一个判断），范围外的块不会挡掉后面几步退路（2026-12-13 复查后加）
        tail = ("0" if whole_only else "1", json.dumps(vp) if vp else "", json.dumps(bounds))
        return self._cmd("rtlocate", odir / "appearance.npz", empty, json.dumps(roi), region, json.dumps(others), *tail)

    @staticmethod
    def aim_k(value) -> float:
        """物体库里的 aim：center = 轮廓中心（0），base = 瓶底点（1），或者 0–1 之间的数 = 从中心往瓶底点走这么多。别的值报错，不猜。"""
        if value in (None, "center"):
            return 0.0
        if value == "base":
            return 1.0
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= float(value) <= 1.0:
            return float(value)
        raise ValueError(f"aim 只能是 center、base 或 0–1 之间的数，现在是 {value!r}")

    @staticmethod
    def aim_correct_ok(value) -> None:
        """物体库里的 aim_correct：不写，或者 landing_field。别的值报错，不猜、不忽略。"""
        if value not in (None, AIM_CORRECT_FIELD):
            raise ValueError(f"aim_correct 只能不写或写 {AIM_CORRECT_FIELD}，现在是 {value!r}")

    @staticmethod
    def hover_extra_ok(fields: dict) -> None:
        """物体库里的 hover_extra_k：只能写在 hover: high 的摆法上，是 0 到启动器上限之间的数。别的写法报错，不猜、不丢掉。"""
        import math

        from .p2_launch import HOVER_EXTRA_MAX

        v = fields.get("hover_extra")
        if v is None:
            return
        if not fields.get("hover_high"):
            raise ValueError(f"hover_extra_k 只能和 hover: high 一起写（现在是 {v!r}，没有抬高悬停）")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= float(v) <= HOVER_EXTRA_MAX:
            raise ValueError(f"hover_extra_k 只能是 0 到 {HOVER_EXTRA_MAX} 之间的数（单位 UP），现在是 {v!r}")

    @staticmethod
    def grip_max_ok(fields: dict, ceiling) -> None:
        """物体库顶层的 grip_max：整数，比项目二的上限大（只许放宽），不超过 machine.yaml 的 p2.grip_max_ceiling（没定就拒绝）。
        启动器还会按项目二当时的实际上限再查一次；这里先挡住，写错的数不进 adapter.json（进了以后这次运行每条命令都被启动器拒绝）。"""
        v = fields.get("grip_max")
        if v is None:
            return
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"grip_max 只能是整数（夹爪指令计数），现在是 {v!r}")
        if v <= GRIP_MAX_STOCK:
            raise ValueError(f"grip_max {v} 不比项目二的夹爪上限 {GRIP_MAX_STOCK} 大：这个开关只许放宽")
        if ceiling is None:
            raise ValueError("machine.yaml 的 p2.grip_max_ceiling 没有定：不放宽夹爪上限")
        if isinstance(ceiling, bool) or not isinstance(ceiling, int) or ceiling <= GRIP_MAX_STOCK:
            raise ValueError(f"machine.yaml 的 p2.grip_max_ceiling 要是比 {GRIP_MAX_STOCK} 大的整数，现在是 {ceiling!r}")
        if v > int(ceiling):
            raise ValueError(f"grip_max {v} 超过 machine.yaml 的 p2.grip_max_ceiling {ceiling}（本人定的数）")

    @staticmethod
    def grip_cap_ok(fields: dict) -> None:
        """合到示范指令（width）的合爪上限 grip.cap 不能超过这次带给启动器的夹爪上限（物体库 grip_max，没写就是项目二的 2100）。
        超了项目二不报错，悄悄合到上限就停（2026-12-18 假模式查出：--grip-cap 2281 不带 --grip-max 时合到 2100）：合得比示范松，
        读数又跟到指令，被判成夹空。这里拒绝，不截。"""
        cap = fields.get("grip_cap")
        if isinstance(cap, bool) or not isinstance(cap, int):
            return                                  # "none"（力道 / 限力 / 合到底）、不写（项目二的默认）：没有固定的合爪指令
        limit = fields.get("grip_max") if fields.get("grip_max") is not None else GRIP_MAX_STOCK
        if cap > int(limit):
            raise ValueError(f"合爪上限 grip.cap {cap} 超过夹爪上限 {limit}（" + ("物体库的 grip_max" if fields.get("grip_max") is not None
                             else f"没写 grip_max，项目二的 {GRIP_MAX_STOCK}") + "）：项目二会悄悄合到上限就停，不替它截。要放宽就写 grip_max（rt capture fit 会写）")

    def observe(self, region: str, objects: list[str], whole_only: bool = False) -> Observation:
        known = self.scene.get("p2", {}).get("detects", [])
        oid = objects[0]
        if len(objects) != 1:
            return Observation(False, "unsupported_object", detail={"error": "项目二适配器一次只找一个物体"})
        od = library.obj(oid)
        if od.get("unusable"):
            # rt capture fit 时本人选了放弃这件（示范算出的高度出了启动器的范围，2026-12-18 定）：不定位、不写 adapter.json，自动流程到这里就停
            u = od["unusable"]
            return Observation(False, "unsupported_object", detail={
                "code": "object_unusable", "unusable": u,
                "error": f"物体库 {oid} 标了不能用（unusable: {u.get('reason') if isinstance(u, dict) else u}）。"
                         "要再用它：重新录示范以前先删掉 object.yaml 里的 unusable，再 rt capture demo、rt capture fit"})
        if oid in known and region == "pad" and self.scene["regions"]["pad"]["view_pose"] != "start":
            # 放置垫不在起始姿势拍（2026-12-12 起在 park 拍）：项目二的 look --pad 只认起始姿势、用它自己在起始姿势拍的空垫照片，
            # 换成 rtlookpad：同一套找药盒的代码，空垫照片用场景库的（先和它的记录核对，对不上就停下等人重拍）
            stale = library.empty_photo_problem(self.scene, "pad")
            if stale:
                return Observation(False, "empty_photo_stale", detail={"error": stale})
            r = self._cmd("rtlookpad", config.lib_dir() / "scenes" / self.scene["id"] / "empty_pad.png")
        elif oid in known:
            r = self._cmd(*(("look", "--pad") if region == "pad" else ("look",)))
        else:
            r = self.locate_registered(oid, region, whole_only)
            if r.get("code"):
                return Observation(False, r["code"], detail={"error": r["error"]})
        cam, img = r.get("camera_check") or {}, r.get("image")
        if not r.get("ok"):
            err = str(r.get("error", ""))
            code = "camera_moved" if cam.get("status") == "moved" else "view_blocked" if "起始姿势" in err else "camera_error"
            return Observation(False, code, image=img, camera=cam, detail={"error": err})
        # 物体库里按摆放姿态分了抓法（poses）的：认出哪个姿态就用哪一份，没写的项用物体的默认值；这个姿态没有抓法就记下来，pick 会拒绝
        pose, variants = r.get("pose") if r.get("found") else None, od.get("poses")
        if variants and (r.get("pose_rivals") or r.get("split")):
            def mode_of(name):
                return ((variants.get(name) or {}).get("grasp") or {}).get("mode", "fixed") if variants.get(name) is not None else None

            alts = [a for a in [*r.get("pose_rivals", []), *(variants if r.get("split") else [])] if a != pose and mode_of(a) == "guarded"]
            # 认成立着的高物体（悬停要抬高的姿态，现在就是立着的瓶子）：按立着抓，永远不换成"往下探"。
            # 本人 2026-12-08 定："识别到立着的瓶子一定不要二次下降"（指往下探）。12-08 00:49、00:51 两次：按立着夹空 → 换成躺着往下探 →
            # 瓶子被顶歪 → 夹住 → 搬运途中掉了。夹空之后怎么办由这个姿态的 retry 决定（见下面和 pick）
            if alts and mode_of(pose) != "guarded" and (variants.get(pose) or {}).get("hover") != "high":
                # 姿态分不清，或者它是从连在一起的一大块里拆出来的（旁边贴着别的东西）：直接用"往下探"的——不依赖固定高度，碰到什么都会停
                pose = alts[0]
        var = (variants or {}).get(pose) if variants else {}
        ad = self._adapter()
        fields = self._variant_fields(od, var, pose)
        if fields["grasp_mode"] == "table" and r.get("found"):
            fields = self._table_depth(fields, r["center_ref"])
        ad["depth"] = fields.get("depth")              # 上一次定位留下的不带到这一次
        if fields["align"] == "wrist_ref" and pose:
            fields["wrist_ref"] = self._wrist_ref_check(oid, pose, fields)
        # retry：这个姿态夹空之后，同一次 pick 里再来一次用的抓法（物体库里写；本人 2026-12-08 为立着的瓶子定：回到正常悬停、降到开始高度、
        # 不往下探、直接合爪）。它是这个姿态自己的第二种抓法，不是换成别的姿态
        retry = (var or {}).get("retry")
        try:                             # 写进 adapter.json 之前查：写错的数会跟着之后每一条命令带给启动器
            for f in (fields, *((self._variant_fields(od, retry, pose),) if retry else ())):
                self.hover_extra_ok(f)
                self.aim_correct_ok(f.get("aim_correct"))
                self.grip_max_ok(f, self.grip_ceiling)
                self.grip_cap_ok(f)
            if fields.get("aim_correct") and oid in known:
                # 项目二自己检测的药盒走 look：它有自己的 hover_bias 和对正，再叠一层落点修正就修了两遍
                raise ValueError("aim_correct 不能用在项目二自己检测的物体上（它走 look，有自己的 hover_bias 和对正）")
        except ValueError as e:
            return Observation(False, "unsupported_object", image=img, camera=cam, detail={"error": f"物体库 {oid} 的 {pose}：{e}"})
        if retry and fields.get("hover_high") and self._variant_fields(od, retry, pose)["grasp_mode"] == "guarded":
            return Observation(False, "unsupported_object", image=img, camera=cam,
                               detail={"error": f"物体库 {oid} 的 {pose} 写错了：立着的高物体夹空后的 retry 不许往下探（本人 2026-12-08 定）"})
        # aim_used 只说这一次定位瞄了哪（下面瞄了才写）：上一次定位留下的不带到这一次，和 depth 一样
        ad.update(look_seq=ad["look_seq"] + 1, look_region=region, aim_used=None, pose_supported=bool(not variants or var is not None) if r.get("found") else None,
                  **fields, retry=self._variant_fields(od, retry, pose) if retry else None,
                  # 规则库对这次定位怎么说（只记录、不改执行：执行用的还是上面物体库里写的抓法）。pick 把它带进结果，证据从那里来
                  strategy=dict(strategy.explain(od, pose, r, fields), pose_read=r.get("pose"), ambiguous=bool(r.get("pose_rivals")),
                                split=bool(r.get("split"))) if r.get("found") else None)
        (self.out / "adapter.json").write_text(json.dumps(ad))
        # 定位器版本和没画线的原图路径带进观测（2026-12-18；只多这一项，别的都不变）：运行日志里能按定位器版本分组、能找到离线重放的那一帧。
        # 重放要的其余东西（对齐矩阵、输入文件的哈希、参数）在 p2/commands.jsonl 这条 rtlocate 的结果里，_cmd 整条记下了。项目二自己的 look 没有这些，不带
        loc = {"locator": {"version": r["locator"].get("version"), "raw": r.get("raw")}} if isinstance(r.get("locator"), dict) else {}
        if not r.get("found"):
            return Observation(True, image=img, camera=cam, detail={"reason": r.get("reason"), **loc})
        c = r["center_ref"]
        if od.get("detect", {}).get("method") == "register_diff":
            from ..register import in_bounds

            if not in_bounds(c, self.scene["regions"][region]["bounds_px"]):         # 找到了，但中心不在这个区域里：不算这个区域的
                return Observation(True, image=img, camera=cam, detail={"reason": "outside_region", "center_ref": c, **loc})
        c = r["center_ref"]
        reachable, aim = bool(r.get("reachable")), None
        try:
            k = self.aim_k(fields.get("aim"))
        except ValueError as e:
            return Observation(False, "unsupported_object", image=img, camera=cam, detail={"error": f"物体库 {oid} 的 {pose}：{e}"})
        # 落点修正（aim_correct: landing_field，2026-12-12）：瞄的点定下来以后，rtaim 带上场景库的落点误差场，沿合爪方向抵消项目二手教表的开环误差
        #（D 格约 2 cm，见 docs/roadmap.md 2026-12-12）。场是起点区手教表的，只在起点区用；放置垫上验证时找到的照旧
        corr = fields.get("aim_correct") == AIM_CORRECT_FIELD and region == "start"
        field = config.lib_dir() / "scenes" / self.scene["id"] / LANDING_FIELD_FILE
        if corr and reachable and not field.exists():
            return Observation(False, "unsupported_object", image=img, camera=cam, detail={
                "error": f"物体库 {oid} 的 {pose} 要按落点误差场修正，场景库里没有 {field.name}（scripts/fit_landing_field.py --write）", "code": "landing_field_missing"})
        if (k > 0 or corr) and reachable:          # 够不着的（例如放置垫那边验证时找到的）不用瞄
            # 立着的高物体不瞄轮廓中心（本人 2026-12-09 定）：支架相机斜着看，立着的瓶子轮廓中心在瓶身半高处、比瓶底偏上。
            # 先试了瞄瓶底点（k = 1），12-09 02:23–02:25 真机 4 次降到夹取高度后都要往回挪 7.4–7.9 个基准像素（瓶底点比中心远约 15），
            # 本人 02:5x 定改成中心和瓶底点的正中间（k = 0.5）。这个点 = 中心 + k ×（瓶底点 − 中心）
            if k > 0 and not r.get("base_ref"):
                # 轮廓不够细长、算不出瓶底点（几乎是从上往下看）：这时中心离瓶底本来就近，瞄中心，并记下来
                p, aim = list(c), dict(at="center", why="no_base_point", **({"ref": list(c)} if corr else {}))
            else:
                p = [round(c[i] + k * (r["base_ref"][i] - c[i]), 1) for i in range(2)] if k > 0 else list(c)
                aim = dict(at="center" if k == 0 else "base" if k == 1.0 else "between", k=k, ref=p)
            if corr or "k" in aim:
                a = self._cmd("rtaim", p[0], p[1], r["angle_deg"], *((field,) if corr else ()))
                if str(a.get("refused") or "").startswith("landing_field"):
                    # 场写错了、或是按另一版项目二手教表拟合的（stale）：要人重拟，不退回不修的点
                    ad["aim_used"] = dict(aim, ok=False, error=a.get("error"), refused=a["refused"])
                    (self.out / "adapter.json").write_text(json.dumps(ad))
                    return Observation(False, "unsupported_object", image=img, camera=cam,
                                       detail={"error": a.get("error"), "code": a["refused"], "aim": ad["aim_used"]})
                aim.update(ok=bool(a.get("ok")), error=a.get("error"), **({"correction": a.get("correction")} if corr else {}))
                # 瞄的点（修正后的点）不在手教覆盖范围里：不能抓（门检查拒绝），不退回去瞄中心，也不退回不修的点
                reachable = reachable and bool(a.get("ok"))
            ad["aim_used"] = aim
            (self.out / "adapter.json").write_text(json.dumps(ad))
        det = Detection(oid, region, dict(x=float(c[0]), y=float(c[1]), yaw=float(r["angle_deg"])), reachable,
                        mm_per_px=(r.get("error") or {}).get("mm_per_px"),
                        extra={"p2_seq": ad["look_seq"], "snapped": bool(r.get("snapped")), "method": r.get("method"),
                               "pose": pose, "pose_read": r.get("pose"), "pose_rivals": r.get("pose_rivals", []),
                               "split": bool(r.get("split")),
                               # 轮廓中心在不在手教覆盖范围里（rtlocate / look 自己的判断）。上面的 reachable 是瞄的点的（瞄瓶底点、落点修正以后），
                               # 录示范要的是中心：fit 拿中心对照手教表（capture.record_demo，2026-12-18）
                               "center_reachable": bool(r.get("reachable")),
                               **{k: r[k] for k in ("length", "width", "hist_score") if r.get(k) is not None},
                               # 立着的细长物体：它的底在哪（验证"放在哪"用这个点，不用轮廓中心）
                               **({"base_px": {"x": float(r["base_ref"][0]), "y": float(r["base_ref"][1])}} if r.get("base_ref") else {}),
                               **({"aim": aim} if aim else {}), **loc})
        return Observation(True, detections=[det], image=img, camera=cam)

    def pick(self, obs_row: dict) -> Outcome:
        # 项目二的 hover 用的是"上一次 look 的目标"。验证器或别的 locate 之后，旧句柄对应的目标已经被换掉了。
        if obs_row.get("extra", {}).get("p2_seq") != self._adapter()["look_seq"]:
            return Outcome.refuse("stale_observation")
        if self._adapter().get("pose_supported") is False:       # 认出的姿态在物体库里没有抓法（或者认不出姿态）：不拿别的姿态的抓法去试
            return Outcome.refuse("pose_unsupported", detail={"pose": self._adapter().get("pose")})
        images: list[str] = []
        aim = obs_row.get("extra", {}).get("aim")     # 这次定位瞄的是哪个点（立着的瓶子；别的物体没有），跟着这次 pick 的结果走

        def soft(reason: str, **detail) -> Outcome:
            _, bad = self._step("park")          # 软失败：回 park 让出画面，再报告
            return bad or Outcome.fail(reason, evidence={"images": images}, detail={**detail, "strategy": self._adapter().get("strategy"), "aim": aim})

        tried = []
        while True:
            got = self._grasp_once(obs_row, images, soft)
            if isinstance(got, Outcome):
                return got
            status, p, info = got
            ad = self._adapter()
            tried.append(dict(pose=ad.get("pose"), mode=ad.get("grasp_mode"), grasp_k=ad.get("grasp_k"), close=ad.get("grip_close"), hover_extra=ad.get("hover_extra"),
                              retry=bool(tried), status=status, gripper=p.get("gripper"), command=p.get("command")))
            if status == "empty" and ad.get("retry"):
                # 局部重试：这个姿态的第二种抓法（夹爪已经张开；项目二的 hover 从现在的位置直接过去）。只来一次，不往下探
                ad.update(ad["retry"], retry=None)
                (self.out / "adapter.json").write_text(json.dumps(ad))
                continue
            break
        if status == "empty":
            return soft("empty_grasp", gripper=p.get("gripper"), command=p.get("command"), tried=tried)
        # 12-04 起合爪有上限（GRIP_CAP），夹爪读数分不出夹没夹住：holding 是 null，这里如实写"不知道"
        return Outcome.ok(claims={"object_in_gripper": p.get("holding")}, evidence={"images": images},
                          detail={**info, "gripper": p.get("gripper"), "command": p.get("command"), "judged": p.get("holding") is not None,
                                  "pose": self._adapter().get("pose"), "grasp_k": self._adapter().get("grasp_k"), "tried": tried,
                                  "strategy": self._adapter().get("strategy"), "aim": aim,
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
        calls = 0
        mode = self._adapter().get("align", "p2_native")
        if mode not in ("p2_native", "none", "wrist_ref"):
            return Outcome.refuse("backend_refused", detail={"error": f"对正方式 {mode!r} 还没有实现"})
        if mode == "wrist_ref":
            # 动之前先查：没有参考画面就不去夹（不退回"不对正直接夹"，那就是 12-08 一直夹空的做法）。
            # 只看不动（act: false，本人 2026-12-09 03:5x 取消了对正判定）时参考只用来留档，没有也照样夹
            wr = self._adapter().get("wrist_ref") or {}
            if not wr.get("ok") and self._align_acts():
                return Outcome.refuse("wrist_ref_missing", detail={"error": wr.get("why") or "没有手腕参考画面"})
            if self._adapter().get("grasp_mode") != "fixed" or self._adapter().get("grip_close") != "p2":
                return Outcome.refuse("backend_refused", detail={"error": "按手腕相机对正只接了\"示范高度 + 合到示范指令\"这一种抓法"})
        _, bad = self._step("hover")
        if bad:
            return bad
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
        guard, walign = None, None
        if mode == "wrist_ref":
            # 本人 2026-12-08 定：降到示范的抓取高度（一次，不往下探），在这个高度按手腕相机平移对正，对正了再合爪
            _, bad = self._step("descend")
            if bad:
                return bad
            walign = self._wrist_align(images, soft)
            if isinstance(walign, Outcome):
                return walign
            calls = len([r for r in walign if r.get("step_ref")])
            p, bad = self._step("grip", "close")
        elif self._adapter().get("grasp_mode") == "guarded":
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
        elif self._adapter().get("grasp_mode") == "hover":
            # 就在悬停高度合爪，不再往下（本人 2026-12-08 定）
            full = self._adapter().get("grip_close") == "full"
            p, bad = self._step("rtgrip", flags=("--grip-full",) if full else ())
            if not bad and (full or self._adapter().get("grip_pin")) and p.get("holding"):
                self._pin_grip(p)
        elif self._adapter().get("grip_close") in ("limited", "full"):
            # 高度照示范：降到示范的抓取高度（项目二的 descend，带 --grasp-k）。合爪：limited 合到刚好顶住为止；full（软物体）一路合到底、一直顶着
            _, bad = self._step("descend")
            if bad:
                return bad
            full = self._adapter().get("grip_close") == "full"
            p, bad = self._step("rtgrip", flags=("--grip-full",) if full else ())
            if not bad and (full or self._adapter().get("grip_pin")) and p.get("holding"):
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
                "depth": self._adapter().get("depth"), **({"wrist_align": walign} if walign is not None else {})}
        if p.get("holding") is False:
            if p.get("at") != "hover":        # 项目二自己的 pick 夹空时已经张开、回到上方；别的情况这里张开
                _, bad = self._step("grip", "open")
                if bad:
                    return bad
            return "empty", p, info
        return "held", p, info

    def _align_acts(self) -> bool:
        """物体库 align.act：true（默认）= 按手腕相机平移对正、对不正就不夹；false = 只看不动：拍一张、和参考比、记下来，不挪、不拒绝，直接合爪。"""
        return (self._adapter().get("align_cfg") or {}).get("act") is not False

    def _wrist_align(self, images: list, soft):
        """在夹取高度按手腕相机平移对正。返回每一轮的记录（对正了），或者 Outcome（对不正：先竖直抬回悬停，再回 park 报告）。

        每一轮：手腕相机拍一张 → 和参考画面比，瓶子差几个像素 → 用标定的雅可比换成要挪几个基准像素 → 在容差以内就算对正；
        否则挪（一次最多 step_max，累计超过 total_max 启动器拒绝）。分数太低不挪；挪了反而更远就停。
        只看不动（align.act: false）时只拍一张、比一次、记下来就返回，不挪、不报失败。
        """
        import cv2
        import numpy as np

        from .. import wristref

        ad = self._adapter()
        cfg, seq = ad["align_cfg"], ad["look_seq"]
        wr = ad.get("wrist_ref") or {}
        ref = wristref.load(Path(wr["dir"])) if wr.get("ok") and wr.get("dir") else None
        rows: list[dict] = []
        if not self._align_acts():
            # 本人 2026-12-09 03:5x："删除或者取消这个对正判定，因为第一次就已经对正了"。03:49 那次两回到夹取高度瓶盖都在两指中间，
            # 对正却算出要挪 13–16 个基准像素（大部分在手腕相机几乎看不出的伸缩方向），挪那一下又被启动器拒绝，没合爪就抬回去了
            path = self.out / f"wrist_align_{seq}_{time.strftime('%H%M%S')}_0.png"
            r = self._cmd("rtsnap", "wrist", path)
            row = dict(n=0, acted=False, image=str(path) if r.get("ok") else None)
            if not r.get("ok"):
                row["error"] = r.get("error")
            elif ref is None:
                row["error"] = wr.get("why") or "没有手腕参考画面，只拍不比"
            else:
                images.append(str(path))
                m = wristref.match_best(cv2.imread(str(path)), ref)
                row.update(score=m.get("score"), second=m.get("second"), shot=m.get("shot"), e_px=m.get("e"))
                if m.get("ok"):
                    row["need_ref"] = [round(v, 2) for v in wristref.needed_shift(ref["jacobian"]["J"], m["e"])]
            return [row]

        def fail(reason: str, **detail) -> Outcome:
            _, bad = self._step("hover")          # 竖直抬回悬停（和下来的路线一样），夹爪张着，不碰瓶子
            return bad or soft(reason, wrist_align=rows, **detail)

        if ref is None:
            return fail("wrist_ref_missing", error="参考画面的照片或掩码读不出来")
        J = ref["jacobian"]["J"]
        flags = ("--shift-step-max", cfg["step_max_ref_px"], "--shift-total-max", cfg["total_max_ref_px"])
        for n in range(int(cfg["calls_max"]) + 1):
            path = self.out / f"wrist_align_{seq}_{time.strftime('%H%M%S')}_{n}.png"
            r = self._cmd("rtsnap", "wrist", path)
            if not r.get("ok"):
                return fail("align_low_confidence", error=r.get("error"))
            images.append(str(path))
            m = wristref.match_best(cv2.imread(str(path)), ref)
            row = dict(n=n, score=m.get("score"), second=m.get("second"), shot=m.get("shot"), e_px=m.get("e"), image=str(path))
            rows.append(row)
            if not m.get("ok") or m["score"] < cfg["min_score"]:
                return fail("align_low_confidence", min_score=cfg["min_score"])
            need = wristref.needed_shift(J, m["e"])
            row["need_ref"] = [round(v, 2) for v in need]
            dist = float(np.linalg.norm(need))
            if dist <= cfg["tol_ref_px"]:
                row["aligned"] = True
                return rows
            if len(rows) >= 2 and dist >= float(np.linalg.norm(rows[-2]["need_ref"])):
                # 挪了却没近：先看机械臂有没有按指令走（读数），再说是标定不对还是瓶子动了
                return fail("align_no_progress", **self._align_why(rows[-2], dist))
            if n == int(cfg["calls_max"]):
                return fail("align_limit", calls_max=cfg["calls_max"], **self._align_why(rows[-2] if len(rows) >= 2 else None, dist))
            # 限到 step_max 以后往零的方向截到两位小数：四舍五入可能让长度比上限多一点点，启动器会拒绝（03:49 两次 12.0 > 12）
            step = wristref.step_to_send(need, float(cfg["step_max_ref_px"]))
            s = self._cmd("rtshift", step[0], step[1], flags=flags)
            bad = self._bad(s)
            if bad:
                return bad
            if not s.get("ok"):
                return fail("align_limit" if s.get("refused") == "total" else "align_refused", error=s.get("error"))
            row.update(step_ref=[round(v, 2) for v in step], offset=s.get("offset"), target=s.get("target"), joints=s.get("joints"),
                       err=s.get("err"))
            if s.get("before") and s.get("target_before") and s.get("target") and s.get("joints"):
                row["followed"] = wristref.followed(s["before"], s["target_before"], s["target"], s["joints"])
        return fail("align_limit")

    ALIGN_FOLLOW_MIN = 0.5      # 一下平移，读数沿指令方向走了不到这么多成：算机械臂没跟上（舵机死区、肩关节下沉）。Claude 定的

    @classmethod
    def _align_why(cls, last: dict | None, dist: float) -> dict:
        """对正失败时的原因说明：先看上一下平移机械臂走了几成（读数），再说画面。"""
        from .. import wristref

        if not last or last.get("followed") is None:
            return dict(why=f"还差 {dist:.1f} 个基准像素")
        f = last["followed"]
        err = last.get("err") or []
        worst = wristref.worst_joint([(0, err)]) if err else None
        tail = f"；走完{wristref.JOINT_NAMES[worst[1]]}读数比指令{'低' if worst[2] < 0 else '高'} {abs(int(worst[2]))} 计数" if worst and worst[2] else ""
        if f < cls.ALIGN_FOLLOW_MIN:
            return dict(cause="arm_lag", followed=f,
                        why=f"机械臂没跟上：上一下平移读数只沿指令方向走了 {f:.0%}{tail}；还差 {dist:.1f} 个基准像素")
        return dict(cause="image", followed=f,
                    why=f"机械臂按指令走了（{f:.0%}{tail}），瓶子在画面里却没有更近：标定的雅可比不对，或者瓶子被碰动了；还差 {dist:.1f} 个基准像素")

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

    def say(self, text: str) -> bool:
        return bool(self._cmd("rtsay", text).get("ok"))

    def region_clear(self, region: str) -> dict:
        """支架相机拍一张，和这个区域的空桌面照片做差：区域范围里（不放宽）有面积够大的变化就是"有东西"。只拍照，不开从臂串口。
        不认是什么：垫子空不空不能靠"找某个物体"来问——项目二的检测在空垫子上会把垫子边的细线认成药盒（真机 2026-12-07 01:23）。"""
        stale = library.empty_photo_problem(self.scene, region)
        if stale:
            return dict(ok=False, error="empty_photo_stale", detail=stale)
        img_dir = self.out / "img"
        img_dir.mkdir(parents=True, exist_ok=True)
        path = img_dir / f"clear_{region}_{time.strftime('%H%M%S')}_{time.monotonic_ns() % 1000:03d}.png"
        r = self._cmd("rtsnap", "front", path)
        cam = r.get("camera_check") or {}
        if not r.get("ok"):
            return dict(ok=False, error="camera_error", detail=str(r.get("error", "")))
        if r.get("affine") is None:
            return dict(ok=False, error="camera_error", detail="没有相机对齐", image=str(path), camera=cam)
        if r.get("align_source") == "cache" and cam.get("status") != "ok":
            return dict(ok=False, error="camera_moved" if cam.get("status") == "moved" else "camera_error", image=str(path), camera=cam)
        import cv2                              # 只在这里才需要 OpenCV
        import numpy as np

        from ..register import changed

        reg = self.scene["regions"][region]
        b = reg["bounds_px"]
        poly = np.array(reg.get("polygon_px") or [[b["x"][0], b["y"][0]], [b["x"][1], b["y"][0]], [b["x"][1], b["y"][1]], [b["x"][0], b["y"][1]]], float)
        poly = poly.mean(axis=0) + CLEAR_SHRINK * (poly - poly.mean(axis=0))
        inv = cv2.invertAffineTransform(np.array(r["affine"], float))          # 基准画面 → 这张照片
        roi = [inv[:, :2] @ pt + inv[:, 2] for pt in poly]
        empty = config.lib_dir() / "scenes" / self.scene["id"] / f"empty_{region}.png"
        got = changed(cv2.imread(str(path)), cv2.imread(str(empty)), np.array(roi))
        return dict(ok=True, clear=not got["blobs"], area_px=got["area_px"], blobs=got["blobs"][:5], image=str(path), camera=cam)

    def park(self) -> Outcome:
        r, bad = self._step("park")
        return bad or Outcome.ok(claims={"arm_parked": True})

    def recover(self) -> Outcome:
        r, bad = self._step("recover")
        return bad or Outcome.ok(claims={"arm_parked": True}, detail={k: r.get(k) for k in ("recovered_from", "nearest", "gripper_opened")})
