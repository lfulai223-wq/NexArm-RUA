# 可复用代码盘点（项目一、项目二）

2026-12-06 ｜ 只盘点，没有复制任何代码 ｜ 状态：待本人审

**怎么得到的**：只读方式读了两个仓库的源码、文档和 git 记录。没有运行任何脚本、测试或 Python 模块，没有碰机械臂、相机、串口。所以下面凡是"测试通过""真机验证过"都来自原仓库的文档和注释，不是这次验证的。行号是 2026-12-06 工作区（含未提交改动）的行号。

路径简写：

- `P1` = `~/nexarm-teleop-latency`（项目一）
- `P2` = `~/nexarm-imitation`（项目二）
- `VL` = `P1/vendor-nexarm/finsh`（商家改过的 LeRobot 0.5.2）
- `FW` = `P1/vendor-nexarm/NexArm机械臂/…/Nex_Arm`（商家固件源码）

没有读：`~/ref-internship-teleop`、`P1/notes/`、`P1` 里的 docx、商家资料里的压缩包。

---

## 1. 先看这五条

1. **现在真机上能跑的行为，不对应任何一个提交。** 它等于：`P2 59d00d0`（tag `demo-freeze`）+ P2 的 7 个未提交文件 + `P1 ebbb595` + P1 的 5 个未提交文件 + 一处不在任何 git 里的商家驱动改动（`VL/src/lerobot/motors/nexarm/nexarm.py:40–43, 146–155, 236–247`）。项目一没有任何 tag。迁移要"记下来源 commit"，得先把这些提交掉，这一步要你来做，时机见第 6 节。
2. **12-05 从臂肩关节舵机装反了，靠软件换算顶着。** `P1/nexarm_teleop/follower_fix.py`（未跟踪）在最底层做 `舵机值 = C − 指令值`，`C = 4070`（估计误差 ±4 计数）。项目二所有手教点、限位、固定位姿都是"拆装前"的数，只有这层换算生效时才对。这层换算在标定文件缺失或端口不匹配时**不报错、直接不换算**。
3. **正在跑的对照实验直接用 P1 的工作区**（商家环境里 `nexarm_teleop` 是可编辑安装）。12-11 之前不要改 P1 工作区里的任何文件。
4. **项目二没有运动学，也没有手眼标定。** 抓取位姿来自 20 多个手教点的二次拟合：支架相机参考画面的像素和角度 → 6 个关节计数。它只对药盒的高度、当前相机位置、起始区范围有效。商家 URDF 试过，误差 1–4 cm，运行时不用。这一条对方案的影响最大，见 `plan-review.md`。
5. **抓持检查目前是失效的。** 从臂在桥接模式下读不到负载、电流、温度；原来靠"指令减读数"的位置差判断夹没夹住，12-04 为了不压坏药盒加了 `GRIP_CAP=1660` 之后这个判据不成立，`pick` 不再判断是否夹住。

---

## 2. 项目二（`P2`）

版本：HEAD `59d00d0`，tag `demo-freeze`。未提交：`agent/robot.py`（recover 时用手腕相机看指间有没有药盒）、`agent/CLAUDE.md`、`agent/collect_pad_demos.py`、3 个测试文件、`docs/roadmap.md`。

依赖：仓库里没有 `pyproject.toml` 或 requirements，完全借用 `VL/.venv`（`agent/r` 里写死了路径）。`import robot` 会连带导入 `nexarm_teleop`、cv2、`check_setup`。

### 2.1 建议原样复用（与硬件、物体无关）

| 模块 | 功能和接口 | 依赖 | 已知限制 | 测试 |
|---|---|---|---|---|
| `agent/traj.py`（170 行） | 关节空间路径混接和时间参数化：`Path`、`time_parameterize`、`plan(waypoints, vmax, amax) -> (ts, qs)` | numpy | 不限加加速度，拼接处加速度峰值约 1.5 倍 | `test_speed.py` 5 个 |
| `agent/eval_schedule.py`（124 行） | Williams 设计的试次排程，读写 CSV | 标准库 | 无 | 9 个 |
| `agent/eval_stats.py`（299 行） | `wilson`、`mcnemar_exact`、`holm`、`sign_flip_exact` 等配对检验 | numpy | 无 | 17 个 |
| `agent/frame_share.py`（51 行） | 经 `/dev/shm` 发布和读取最新一帧 | numpy、cv2 | 只在 Linux 上 | 间接 |

### 2.2 建议包一层复用（逻辑保留，参数改成从配置读）

| 模块 | 功能和接口 | 硬件假设 | 已知限制 | 迁移建议 |
|---|---|---|---|---|
| `agent/robot.py:220–412` `Arm` 和三种 `MotionFault` | 从臂读写加安全层。`read()` 两次读数一致才返回；`follow(q, monitor)` 50 Hz 流式下发，每周期读一次；故障分 `tracking` / `read` / `arrival` 三类 | 从臂计数、拆装前编号；`LIMITS`（70 行）逐关节硬限位；`LAG_STOP=200` 连续 3 周期；`SPEED_K` 默认 0.7 | 和 30 多条命令、全局常量、`state.json` 混在一个 2038 行文件里；退出时不关力矩；文档写的阈值 150 和代码 200 不一致 | 最值得带走的一块。抽成独立的 `hardware/` 模块，限位和固定位姿改从 `machine.yaml`、场景库读 |
| `agent/vision.py` 的 `to_ref`、`cached_affine`、`camera_shift`、`pad_error` | 支架画面对齐到参考画面（ArUco 或缓存的仿射）；用背景特征检查相机有没有被碰（超过 4 px 报警）；放置偏差换算成沿长轴、垂直长轴的毫米数和角度 | 参考画面 640×360；`DICT_4X4_50`，黑方块 50 mm | 模块导入时就读标定文件 | 与物体无关，可直接用作"相机没动"的前置检查和验证器的几何量 |
| `agent/vision.py:259–291` `find_box_pad` 的做法 | 和空场景照片做差分找物体 | 需要一张空场景参考图 | 尺寸判据写死为药盒 | 差分思路保留，尺寸判据改成物体库字段 |
| `agent/robot.py:1751–1826` `cmd_align` 的闭环结构 | 手腕相机对正：读两侧余量 → 判据（两侧 ≥ 35 px）→ 按标定增益挪 → 限单步、限总量、最多 4 次 | 手指内沿在手腕画面里的像素位置固定（`FINGER_L=204`、`FINGER_R=498`） | 只纠正一个方向；沿长轴的 `cmd_along` 没标定、没跑过 | 闭环骨架保留；"读余量"这一步目前靠药盒的蓝色印刷，要按物体重写（见 2.3） |
| `agent/grasp_map.py` `GraspMap` | 手教点二次拟合：像素和角度 → 关节计数；`inside(xy)` 判断是否在手教覆盖范围内，范围外直接拒绝 | 绑定相机位置、药盒高度、起始区 | 留一法误差底座中位数约 1 cm，边缘最差 140–160 计数；换物体高度要重新手教 | 作为"像素 → 关节"的一种实现保留；是否继续用它当主方案，取决于 `plan-review.md` 第 1 条的决定 |
| `agent/robot.py:1141–1166` `classify_pose` 和 `cmd_recover` | 复位时不信状态记录，按实测关节读数归类（park / table / high / bin），认不出就拒绝 | 已知位姿写死在代码里 | `retreat` 按原仓库说明还没在真机上跑过 | 做法保留，已知位姿改从场景库读 |
| `agent/auto_demo.py:24–69` `CommandRunner` 以及 `DemoLoop`、`SelfLoop` 的结构 | 编排器不碰硬件：命令通道、时钟、休眠、语音都是注入的；每条命令返回一行 JSON；失败分软、硬两类，最多重试 3 次 | 无 | 每条命令一个子进程，各自重开串口和相机，慢；覆盖范围拒绝时 JSON 打到 stderr，编排器怎么处理没追到底 | 契约和依赖注入的写法保留；流程本身由新的任务层生成 |
| `scripts/check_setup.py` | 开工检查：设备在不在、相机曝光、光照、码有没有挪、手臂位姿。`CAMERAS`（45–52 行）、`apply_exposure` | 两个相机的设备路径和曝光参数见第 4 节 | 导入时就 import `nexarm_teleop` | 相机配置搬进 `machine.yaml`；检查项保留 |
| `scripts/voice.py` | `say(text)`，Piper 语音 | 本机装的 Piper 和两个语音模型 | 阻塞调用 | 需要时包一层，改成非阻塞 |
| 测试里的 `FakePort`、`GlitchPort`、`HoldingPort`、`FakeClock`（`agent/test_recover.py:26–47` 等） | 假串口：写入直接变成读数，可注入坏读数 | 无 | 没有动力学，没有相机 | 搬过来作为正式的模拟硬件接口的起点 |

### 2.3 建议重写（思路可参考，代码绑死在药盒任务上）

| 模块 | 为什么不能直接用 |
|---|---|
| `agent/vision.py` 的 `find_box`、`find_box_start_diff` | 完全针对"白底蓝字药盒"：HSV 阈值、像素尺寸范围、`BOX_MM=145` 都写死。换成由物体库驱动的检测 |
| `agent/wrist_vision.py`（217 行） | 靠蓝色印刷读药盒左右边缘；`BOX_WIDTHS` 是药盒在手腕画面里的像素宽度 |
| `agent/robot.py` 的 `cmd_hover`、`cmd_pick`、`cmd_carry`、`cmd_place` | 阶段结构（先竖直抬高、高处平移、再竖直下；每个阶段有前置检查）值得照搬，但 `PARK`、`CARRY_MID`、`RELEASE` 等固定位姿写死，放置目标只有收纳盒和垫子两种 |
| `agent/robot.py:764` `holding` | 位置差判据，`GRIP_CAP` 启用后失效，见第 1 节第 5 条 |
| `agent/teach.py`（297 行） | 手教流程是"一次示范"的雏形（后台 50 Hz 跟随主臂，方向键微调），但文件路径和药盒写死，交互式，没有测试 |
| `agent/robot.py:415–461` `snap` | 每次调用都重开相机并丢 15 帧。改成常驻采集，可参考 `agent/collect_demos.py:95–169` 的 `Cam` 线程 |
| 日志（`robot.py:202–208` `out()`） | 一行 JSON 加 jsonl 追加的做法可以沿用；但现有记录没有运行编号、技能名、代码版本这些字段 |
| 失败标签 | 现在有三套互不统一的标签（`auto_demo`、`selfloop.REASON_ZH`、`eval_agent.STAGES`）。新仓库合并成一套枚举，名字尽量沿用 |

### 2.4 不复用

- ACT / π0.5 的训练、采集、数据集脚本，`scripts/rollout_safe.py`（靠给商家 LeRobot 内部符号打补丁，商家一升级就失效）。以后要把学习策略当技能调用，就照 `agent/policy_eval.py:119–165` 的做法用子进程调它。
- `agent/kinematics.py`（URDF 正运动学，误差 1–4 cm）。
- `agent/eval_agent.py`、`scripts/eval_trials.py` 等绑定收纳盒任务的评测脚本，只作格式参考。
- `agent/CLAUDE.md` 和 `agent/.claude/settings.json`：不复制，但值得当设计参考。它的做法是：Claude Code 交互会话只能调 `./r <命令>`；只读命令（`state`、`look`、`wrist`、`front`）自动放行，会动的命令逐条确认；命令表里每条都写了"之后要检查什么"。项目二里**没有**任何用 API 或无头方式调用大模型的代码。

### 2.5 `~/nexarm-agent-v3-f935e7d` 是什么

提交 `f935e7d`（2026-12-01，v3 19/20 那一版）的导出目录，不是 git 仓库，66 个文件里 65 个和该提交字节一致。它是"Claude 逐条调度 + 收纳盒任务"最后一个有成绩的干净快照，但没有 `LAG_STOP`、`ReadFault`、`ArrivalFault`、两次读数一致这些保护。只当参照，不从它迁移代码。

---

## 3. 项目一（`P1`）

版本：HEAD `ebbb595`，没有 tag。未提交：`nexarm_teleop/__init__.py`（主从端口对调）、`nexarm_teleop/driver.py`（读写套肩关节换算），未跟踪：`follower_fix.py`、`follower_shoulder.json`、`tests/test_follower_fix.py`。

依赖：Python ≥ 3.12，numpy、pyserial，都没有锁版本。测试 29 个，都不需要硬件（这次没有运行）。

| 模块 | 功能和接口 | 硬件假设 | 已知限制 | 迁移建议 |
|---|---|---|---|---|
| `nexarm_teleop/protocol.py`（139 行） | 组帧、流式解析、位置打包、主从映射。`build_frame`、`FrameParser.feed`、`pack_positions`、`map_leader_to_follower` | 帧 `FF FF ID LEN CMD ARGS CHECKSUM`；主臂回复帧的校验和不覆盖数据字节 | `unpack_positions` 不做范围检查 | 原样复用 |
| `nexarm_teleop/driver.py`（160 行） | `NexArmPort`：`read_positions() -> Reading`（带请求、回复时刻）、`write_positions`、`set_torque`、`enter_bridge_mode`。串口异常统一成 `ConnectionLost` | 1 Mbps；从臂要先进桥接模式，进去后只能两路断电退出 | 没有线程锁；读回值不查范围；写位置没有应答；臂的身份靠端口路径常量判断；`set_motion_params` 实测无效 | 包一层：主从角色和肩关节标定改成显式参数，**标定缺失时报错**；加范围检查和锁 |
| `nexarm_teleop/follower_fix.py` 和 `follower_shoulder.json` | 肩关节镜像换算，见第 1 节 | 只在起始姿势一个点上标定过，全行程是否线性没测 | 静默失效；坏读数 0 经换算变成 4070，会绕过"贴近 0 或 4095 算坏值"的判据（按代码推断） | 逻辑保留，结构重写成显式的标定对象。如果舵机之后装回原样，这层要去掉 |
| `nexarm_teleop/latency.py`（90 行） | 互相关估计滞后；`stale_mask` 标记从臂"卡住后跳变"的旧读数 | 无 | 无 | 原样复用。`stale_mask` 可以直接用来清洗单次示范 |
| `nexarm_teleop/filters.py`、`predictor.py` | One Euro、低通；线性前馈预测 | 无 | 预测让从臂超调从约 12% 升到约 32% | 可选组件。**录示范时不要开预测** |
| `scripts/teleop.py`（206 行） | 主从遥操作加录制：对齐检查（主从差 ≤ 500 计数）、渐入、每周期限幅 60 计数、坏读数沿用上一值、掉线时保存。录成 25 列 CSV | 50 Hz；结束时不关力矩 | 全部逻辑在 `main()` 里，没有可导入的函数；数据在内存里结束时才写盘；没有图像、墙钟、任务标签；除 0–4095 外没有关节限位 | 重构后复用：循环抽成类，留每周期回调接相机，改流式写盘。录单次示范就靠它 |
| `scripts/replay.py` | 把录下的 CSV 回放到从臂；起点差超过 600 计数拒绝启动 | 同上 | 同上 | `load_trajectory` 可原样用；回放逻辑重构后是"示范回放"技能的基础 |
| `scripts/probe_ports.py`、`check_bridge.py` | 只读探测哪个口是哪条臂；读耗时统计 | 会让从臂进桥接模式 | 文档字符串有过时的说法 | 包一层做开工检查，替代写死的端口常量 |
| `lerobot_plugin/` | 带前馈预测的 LeRobot 遥操作器插件 | 只能配商家改版的 LeRobot 0.5.2 | 依赖声明里没写 lerobot | 这个项目用不上 |
| `media/print/make_print_sheets.py` | 生成 ArUco（50 mm）和 9×6 棋盘格（25 mm）的 A4 打印页 | 无 | 不在 git 里 | 做相机标定时用得上 |

项目一没有任何相机代码，也没有计数到角度的换算函数或按关节的限位表（这些在项目二的 `LIMITS` 里）。

---

## 4. 硬件事实汇总（全部待本人确认）

来源都是两个仓库里的代码和文档，这次没有实测。写进 `CLAUDE.md` 之前请逐条确认。

### 4.1 机械臂和通信

| 事实 | 来源 |
|---|---|
| 从臂 5 个关节加夹爪；舵机 ID 1–6 依次是底座、肩、肘、腕俯仰、腕旋转、夹爪 | `P1/docs/compatibility.md:33–38` |
| 位置 0–4095，4096 计数一圈，1 计数约 0.088°，11.4 计数约 1° | `P1/nexarm_teleop/protocol.py:23–25` |
| 链路：主臂 USB → CH340 → ESP32 → 舵机；从臂多一级 AT32F421，要先发 68 号进桥接模式 | `P1/docs/report.md:31, 51` |
| 波特率 1 Mbps | `P1/nexarm_teleop/driver.py:16` |
| 桥接模式下可用的指令只有：96 读位置、97 写位置、98 力矩（外加 56 运动参数，实测无效）。只有位置控制 | `P1/nexarm_teleop/protocol.py:15–20`；`FW/system_task_handle.cpp:101–110` |
| 56 号指令的加速度、速度上限在桥接模式下没有可测的影响；实际限速靠软件每周期步长 | `P1/docs/report.md:261`；`P1/docs/roadmap.md:452–454` |
| 桥接模式退不出，要 USB 和机械臂电源同时断开 | `P1/docs/compatibility.md:93–101` |
| 从臂在桥接模式下读不到负载、电流、温度、电压（按固件源码推断，未实测）；电压只能在进桥接之前读 | `P2/docs/roadmap.md:1260, 1749–1750` |
| 关节 4、5 的可用范围是中心 ±1040 计数（约 ±91°）；关节 5 指令超过约 ±1360 会跳变 | `P2/docs/roadmap.md:1003–1026` |
| 项目二用的逐关节软限位：`[1520,2700] [1400,2080] [1320,2880] [1860,3078] [1018,3078] [1190,2100]`（拆装前编号） | `P2/agent/robot.py:70` |
| 从臂肩关节舵机 2026-12-05 装反，软件换算 `C = 4070`（±4 计数） | `P1/nexarm_teleop/follower_shoulder.json` |
| 主从端口 2026-12-03 对调过：从臂在 `…usb-0:11:1.0-port0`，主臂在 `…usb-0:4.4:1.0-port0`（CH340 没有序列号，只能按 USB 口区分） | `P1/nexarm_teleop/__init__.py:7–8`（未提交） |
| 主从映射：2 号关节 `4096 − pos`，夹爪 `2833 + (pos − 2048) × 4`，从臂夹爪范围 [1195, 2833] | `P1/nexarm_teleop/protocol.py:134–137` |
| 夹爪：张开约 1198；空合读数 2096–2109；夹住药盒宽面 1838、窄面 2033 | `P2/agent/grasp_map.py:26`；`P2/docs/roadmap.md:1029–1072` |
| 读从臂 6 个位置约 4.6 ms，读主臂约 13.8 ms；控制循环用 50 Hz | `P1/docs/report.md:130–134` |
| 从臂 10° 阶跃走完九成要 113–174 ms；不补偿时各关节滞后 68–109 ms | `P1/docs/report.md:142–146, 209` |
| 坏读数的特征值 16385 / 544 / 8192；连上后第一次读数可能是坏的 | `P2/docs/roadmap.md:79` |
| 肩关节：保持力矩约 13 小时后下垂 77–94 计数；12-01 起有间歇性跟踪故障，12-05/06 录制中 11 次故障伴随控制板掉电，根因没定 | `P2/agent/ARCHITECTURE.md:426–444`；`P2/docs/roadmap.md` 约 1828–2001 行 |
| 商家 URDF 做正运动学误差 1–4 cm | `P2/agent/kinematics.py` |
| 商家的协议 PDF（V1.2）和固件源码、实测都对不上，不能按它写驱动 | `P1/vendor-nexarm/…/9. NexArm通信协议(V1.2).pdf` |

### 4.2 相机和场景

| 事实 | 来源 |
|---|---|
| 支架相机：640×360 MJPG，曝光 30 ms，白平衡 4000，实际约 20 fps；认码时用 1920×1080 | `P2/scripts/check_setup.py:45–52` |
| 手腕相机：640×480 YUYV，曝光 25 ms，自动白平衡，约 23 fps；拔插后会恢复自动曝光 | 同上，53–57 行 |
| 两个相机都掉过线（支架相机 USB 错误 −71） | `P2/agent/ARCHITECTURE.md` |
| 光照：拉窗帘、只开顶灯 | `P2/docs/roadmap.md:8–19` |
| 垫子任务里约 1.84 mm/px | `P2/docs/roadmap.md` 末尾 |
| 没有相机内参标定，没有手眼标定 | 两个仓库里都没有相关文件 |

### 4.3 资料之间互相矛盾的地方

- **手腕限位**：±1030（`grasp_map.py:25`、`robot.py:70` 的 `LIMITS`）、±1036（`teach.py:48`）、±1040（roadmap，实测的边界）。12-06 定：新仓库用 ±1030。
- **跟踪故障阈值**：文档 150，代码 200。
- **56 号指令是否有效**：几处文档字符串写有效，实测无效。以实测为准。
- **舵机型号**：商家文档写全是 HX-30HM；商家分布图写主臂 HX-10HM / HX-12H、从臂 HX-30HM / HX-65HM；实测主臂是 5 个 STS3215（型号 777）加 1 个型号 258。从臂型号读不到。
- **相机帧率**：配置里写 30，实际支架约 20、手腕 10–23。
- **`demo-freeze` 标签**：说明里写 12-07，提交在 12-04，实际录制在 12-05/06。

---

## 5. 许可证和密钥

| 对象 | 许可证 | 对新仓库意味着什么 |
|---|---|---|
| 项目一、项目二自己的代码 | 两个仓库都**没有 LICENSE 文件**，也没有许可声明 | 是你自己的代码，复制到新仓库没有问题；但两个仓库已经在 GitHub 上，建议补一个许可证 |
| `VL`：huggingface/lerobot 0.5.2 加商家的 NexArm 适配 | Apache-2.0（`VL/LICENSE`）；商家新增的文件头也是 Apache-2.0 的声明 | 可以引用和修改，要保留版权和许可声明、标明改动。目前它被 `.gitignore` 忽略，没进任何仓库 |
| 商家资料包 `P1/vendor-nexarm/NexArm机械臂/`（固件源码、教程、上位机、图纸、URDF） | **整个目录没有任何 LICENSE**，固件源码没有版权头 | ~~没有再分发授权。新仓库不复制、不提交其中任何内容，只引用从中读到的事实~~（12-06 的判断）。**2026-12-12 本人告知商家允许使用，特别是用于二次开发**：可以复制、修改，文件头写明来源路径并在这里登记（见 CLAUDE.md 硬规则 4） |
| π0.5 / PaliGemma 权重 | Gemma 许可，受限模型 | 新仓库默认不用 |

密钥：两个仓库已跟踪的文件里没有发现令牌、密钥或凭据。商家固件源码里有写死的 Wi-Fi 热点名和密码（`FW/system_task_handle.cpp:181–182`）：复制这个文件时要先去掉（12-12 起商家资料允许复制，这两行仍然不进仓库）。没有扫描的范围：`P2/data/`、`P2/outputs/`、git 历史里的旧版本。

---

## 6. 迁移顺序建议

1. **12-11 对照实验结束后**，你在 P1、P2 各提交一次并打 tag（P1 目前没有 tag）。商家驱动里那处改动（`VL/…/nexarm.py`）不在任何 git 里，建议把 diff 存一份到 P1 的 `docs/` 或补丁文件里一起提交。这一步之前，新仓库里的来源只能写"工作区，2026-12-06"。
2. 新仓库先建模拟硬件接口（从 `FakePort` 起步），再迁硬件层（`protocol`、`driver`、`Arm` 安全层），让它们在模拟接口上过测试。
3. 然后迁感知里与物体无关的部分（`to_ref`、`camera_shift`、`pad_error`、对正闭环骨架）和 `traj.py`。
4. 抓放、手教、检测按新的技能接口重写。
5. 每迁完一块，真机日再跑冒烟测试。

## 7. 没能确定的

- **12-06 补：项目二的命令会写哪些文件。** 路径都按 `robot.py` 的位置写死，没有环境变量可改。`outputs/agent_runs/` 下的 `log.jsonl`、`state.json`、`img/` 每条命令都写；已跟踪的标定文件里，`look` 认出 3 个以上的码时写 `stand_camera.json`（`robot.py:551`），`camref / startref / padref` 写基准图，`align` 不带 `--strict` 时每次实测增益都写 `wrist_align.json`（`robot.py:1797`），`along` 的探测和定轴写 `along.json`（`robot.py:1901, 1908`）。只查了 `robot.py`、`vision.py`、`grasp_map.py`，没有逐条命令跑过。

- 两个仓库的测试现在是否全部通过（没有运行）。
- 手腕 ±1040 的限制来自舵机设置还是协处理器固件。
- 夹爪 1195 和 2833 哪头是开、哪头是合的物理含义，以及主臂夹爪的行程。
- 除 2 号关节外，各关节计数增大对应哪个物理方向，没有文档。
- 从臂舵机的实际型号。
- `C = 4070` 在全行程上的线性度。
- 肩关节故障和掉电的根因。
- 当前物理接线是否和未提交的端口常量一致（没有探测）。

---

## 8. 2026-12-18 登记：商家固件里的运动学常数（只抄数字，没有复制源码）

`scripts/fk_check.py`（只读的正运动学分析，不进执行路径）用了商家资料包里的两组数，按硬规则 4 登记在这里：

| 用了什么 | 来源（`P1/vendor-nexarm/NexArm机械臂/1.教程资料/1. 快速入门/02 NexArm出厂程序/Nex_Arm/Nex_Arm/`） | 怎么用的 |
|---|---|---|
| 连杆常数 110.45、225.0、36.97、145.0、0.0、130.23（mm） | `at32_firmware.h`（协处理器固件的字节数组）偏移 0x552c 起的 6 个 float32 | 抄成脚本里的 `LINKS_MM`；脚本每次运行会重读这个文件对一遍（文件不在就跳过） |
| 零位 `PS3_SERVO_HOME = {2048, 2087, 1198, 1238}`，对应 `arm.move(200, 0, 200, 俯仰 0)` | `system_task_handle.cpp:694` | 抄成 `HOME_COUNTS`，用来定四个关节的方向和零点 |

- 固件没有给这 6 个常数起名字；"L1、L2、d、L3、L4"是按 `1.教程资料/3. 运动控制/3. 运动控制教程.pdf` 1–2 页模型的顺序推的。
- `system_task_handle.cpp` 181–182 行有写死的 Wi-Fi 热点名和密码：脚本只用正则读 `PS3_SERVO_HOME` 那一行，不复制文件，仓库里没有它的内容。
- 没有用商家的 URDF（12-12 离线分析里拿它交叉核对过，两个模型在 26 个手教抓取点上差中位数 2.1 mm；那次的脚本没收进仓库）。

