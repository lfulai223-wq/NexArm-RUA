# 仓库结构和接口设计提议

2026-12-06 ｜ 设计提议。12-06 晚本人说“开始”后第一轮已实现，实现了的接口以 `contracts.md` 为准 ｜ 依据见 `plan-review.md`、`research-notes.md`、`reuse-inventory.md`

## 1. 和原方案第 9 节相比改了什么

| 改动 | 原因 |
|---|---|
| **配方（recipe）成为一等公民**，和物体库、场景库并列 | 换型的产物就是一份配方：物体 + 槽位 + 技能序列 + 验证标准。大模型只负责生成和修改配方、在验证失败时选恢复办法；配方本身由确定性代码执行。这和你给鞋厂定的原则"大模型只生成配方、人签字后上线"是同一个结构，原型可以直接验证它 |
| **两份 CLAUDE.md 分开**：根目录一份管"写代码"，`operator/` 一份管"运行时操作机械臂" | 两种会话的权限和规则完全不同。项目二也是这么做的（`agent/CLAUDE.md` 是操作规程） |
| **大模型传给技能的位置参数只能是"观测句柄"**，不能是数字 | "不让大模型输出坐标"从约定变成接口上做不到 |
| **验证器是独立的包，不读技能返回值** | 调研里有实测：给 VLM 裁判看一句"任务完成"的日志，判断会被带偏（见 `research-notes.md`） |
| **默认后端是模拟**，真机要显式打开 | 12-11 之前不能碰硬件；之后也应该默认安全 |
| 自己的 `pyproject.toml` 和虚拟环境 | 项目二借用商家 LeRobot 的环境，`import` 就会带起硬件依赖 |
| 去掉 `tools/` 里的"发关节目标"起步脚本 | 任务层不应该有直接发关节角的入口 |

## 2. 目录结构

```
nexarm-retasking/
├── CLAUDE.md                  # 开发规则：给写代码的 Claude Code
├── README.md
├── pyproject.toml
├── machine.yaml               # 机器事实，每项带来源和"是否已确认"
├── docs/
│   ├── nexarm-fast-retasking-plan.md
│   ├── plan-review.md  research-notes.md  reuse-inventory.md
│   ├── contracts.md           # 技能契约、状态和失败码的权威定义
│   └── roadmap.md             # 逐日实测记录（沿用项目一、二的习惯）
├── src/nexarm_rt/
│   ├── hardware/              # 协议、串口、Arm 安全层、相机；mock 后端
│   ├── calib/                 # 画面对齐、像素→桌面、像素→关节映射、标定文件读写
│   ├── perception/            # 检测、手腕对正读数、相机移动检查
│   ├── skills/                # 一个技能一个文件：契约 + 实现
│   ├── gate/                  # 安全门
│   ├── verify/                # 验证器（不依赖 skills/）
│   ├── library/               # 物体、场景、配方、示范的 schema 和读写
│   ├── runlog/                # 事件日志
│   └── cli.py                 # `rt` 命令：任务层能碰的唯一入口
├── libraries/
│   ├── objects/<id>/object.yaml, ref/*.jpg
│   ├── scenes/<id>/scene.yaml, 标定文件
│   ├── demos/<id>/meta.yaml, joints.csv, front/ wrist/
│   └── recipes/<id>.yaml
├── operator/                  # 运行时工作区：任务层的 Claude Code 在这里启动
│   ├── CLAUDE.md              # 操作规程
│   └── .claude/settings.json  # 只读命令自动放行，会动的命令逐条确认
├── tests/                     # 全部在 mock 后端上跑
├── runs/                      # 不进 git：每次运行一个目录
└── data/                      # 不进 git：真机日采的标定数据和图像
```

依赖方向只许向下：`cli → skills / gate / verify → perception / calib → hardware`。`verify` 不 import `skills`，`hardware` 不 import 上面任何一层。

## 3. 技能接口契约

### 3.1 契约怎么写

每个技能用一个带类型的声明（pydantic 模型）定义输入和结果，旁边一段 YAML 写前置条件、效果、失败码。`rt skills --json` 把它们导出成 JSON Schema，`docs/contracts.md` 和 `operator/CLAUDE.md` 里的命令表都从这里生成，不手写两份。

```yaml
name: pick
version: 1
summary: 从桌面抓起一个已登记的物体
motion: true
inputs:
  target: {type: ObsRef, 说明: locate 返回的观测句柄，例如 obs_0007}
preconditions:
  - arm_pose_is: hover_ready        # 按实测关节读数归类，不信状态记录
  - gripper_is: open
  - camera_unmoved
  - target_fresh: 10 s              # 观测不能太旧
  - target_in_coverage
effects: [object_in_gripper]
verify_with: grasp_check
failure_codes: [stale_observation, out_of_coverage, align_no_progress,
                align_limit, empty_grasp, motion_fault]
local_retries: 对正最多 4 次（在技能内部，不回到大模型）
on_cancel: 停在当前读数，保持力矩
max_duration_s: 30                  # 待实测后定
```

### 3.2 结果格式

所有技能返回同一个信封，标准输出一行 JSON：

```json
{
  "skill": "pick", "version": 1, "call_id": "c_0012",
  "status": "failed",
  "reason": "empty_grasp",
  "retryable": true,
  "claims": {"object_in_gripper": false},
  "observations": ["obs_0009"],
  "evidence": {"images": ["img/0012_wrist_after.jpg"], "joints": "joints/c_0012.txt"},
  "motion": {"fault": null, "max_lag_counts": 41},
  "t_start": "…", "t_end": "…"
}
```

`status` 只有五个值：

| 值 | 含义 | 任务层该怎么办 |
|---|---|---|
| `succeeded` | 技能走完，且自查通过 | 交给验证器确认效果 |
| `failed` | 走了但没达到效果，原因在 `reason` | 按配方的重试规则处理 |
| `refused` | 安全门或前置条件没过，**机械臂没动** | 解决前置条件，或者问人 |
| `cancelled` | 被停止词、停止文件或监视器中断 | 先 `recover`，再决定 |
| `unknown` | 结果不确定：超时、掉线、读数坏 | 不许重试；先 `state` 和 `recover` |

`claims` 是技能自己的说法，只给日志和任务层看，**验证器不读**。

### 3.3 坐标系和单位

| 名字 | 含义 | 单位 | 谁能用 |
|---|---|---|---|
| `joint` | 从臂关节计数（拆装前编号） | 计数 | 只在 `hardware/`、`calib/` 内部 |
| `ref_px` | 支架相机参考画面（640×360）像素 | px | `perception/`、`calib/` |
| `wrist_px` | 手腕相机画面像素 | px | `perception/` |
| `table` | 桌面坐标系 | mm、度 | 技能接口、库文件、验证器、日志 |

库文件里凡是长度都用 mm，角度用度，时间用秒，文件里写明单位。

**`table` 的定义（2026-12-06 你让我定，这是我的决定）**

- 原点：从臂底座旋转轴（关节 1 的轴）和桌面的交点。
- +x 指向底座正前方（工作区一侧），+y 是站在机械臂后面往前看时的左手边，+z 向上，桌面 z = 0。右手系，和 ROS 的惯例（REP-103）一致。
- 朝向角 yaw：俯视逆时针为正，0° 沿 +x。夹爪和长条物体转 180° 等价，取 [−90°, 90°)。
- 为什么放在底座上：机械臂够得着的范围绕底座对称，可达性检查就是一个半径范围；夹爪竖直朝下、高度固定时，关节 1 只取决于方位角，关节 2–4 只取决于到底座的距离（推断，12-12 的数据验证，不成立就退回二维拟合）；相机被碰动时这个坐标系不变，只需重做"像素 → 桌面"。
- **12-06 晚改：12-12 不落地。** 你不想打印标定纸，底座也固定在桌面上。那就沿用项目二的做法：位置在内部用 `ref_px`，"像素 → 关节"直接用手教表；mm 只在报告偏差时近似换算（项目二拿药盒的已知长度当尺子，`vision.py:303`）。大模型只见句柄不见坐标，所以以后换成真正的 `table` 坐标只改内部。代价：mm 数是近似值；相机一旦被碰，手教表跟着失效，只能把相机调回原位（项目二有 `align_camera.py`）。
- 相机"不会被碰"和记录不符：项目二的 roadmap 里支架相机被碰歪过至少 5 次（摆药盒、重插线、主臂挥到支架）。所以开工检查里"相机有没有动"这一项保留（背景特征比对，超过 4 px 报警），它不需要标定纸。

### 3.4 观测句柄

`locate` 把每个检测结果存进本次运行的观测表，返回 `obs_0007` 这样的句柄和一张标了框的图。之后的 `pick --target obs_0007`、`place --slot pad_1` 都只收句柄或库里的名字。命令行不接受任何坐标数字。任务层能做的是：选哪个句柄、选哪个槽位、选哪个技能、失败后怎么办。

### 3.5 第一批技能

`state`、`look`（拍照）、`locate`、`pick`、`place`、`recover`、`park`、`verify`。前三个和 `verify` 不动机械臂。

12-12 之前这些技能在真机后端上先用适配器实现，直接调项目二现成的命令（见 `plan-review.md` 第 3 条）；模拟后端从第一天就有。

## 4. 库的数据格式

都是 YAML 加旁边的图片或数据文件，方便人审、方便 diff。每个文件带 `schema_version`。下面例子里的数字都是占位，实际值要实测。

### 4.1 物体库 `libraries/objects/<id>/object.yaml`

登记一个物体只要两样东西：物体摆在桌上 1–3 个朝向、由支架相机和手腕相机各拍的照片，加一次示教。不用量长宽高（12-06 你的提议）。照片必须是这两台相机自己拍的，手机拍的不算，因为识别用的就是这两台相机。

```yaml
schema_version: 1
id: earbud_case
names: [耳机盒, earbud case]
registered: {scene: desk_v1, date: 2026-12-12, by: operator, demo: demos/earbud_case_pick_01, code: <git sha>}
detect: {method: scene_diff_match, params: {...}}   # 和空桌面做差得到轮廓，再和 appearance 比；或 open_vocab
appearance:                       # 从登记照片自动提取；单位是像素，只在这个场景、这个相机位置下有效
  front:
    ref_images: [ref/front_01.jpg, ref/front_02.jpg, ref/front_03.jpg]
    footprint_px: {length: [61, 66], width: [44, 47], area: [2500, 2800]}   # 几张照片里的范围
    color: color_hist.npz
    features: features.npz
  wrist:
    templates: [ref/wrist_01.jpg]     # 悬停位拍的近照，对正用
grasp:                            # 从那一次示教里读出来
  angle_offset_deg: 90            # 夹爪相对物体长轴
  center_offset_px: [0, 0]        # 夹点相对轮廓中心
  height: {layer: grasp, joint_delta: [0, 0, 0, 0]}   # 相对场景抓取层的关节差量；高度相近的物体接近 0
  close_count: 1540               # 合爪停住时的夹爪读数，代替"物体宽度"
grasp_check: {method: wrist_view, params: {...}}   # 抬起后用相机看，读不到负载
size_mm: null                     # 可选。不量也能登记
stats: {attempts: 0, successes: 0, last_failure: null}
```

- 相机拍不出来的量（抓多高、夹多宽、夹哪里）都由示教给：示教时的关节读数就是测量值。
- **12-06 晚改**：夹多宽不再从示教里学。默认按力道合爪（`grip.mode: force`），软的物体才固定位置；窄的物体不对正直接下降（`align.mode: none`）。已实现的字段以 `contracts.md` 第 4 节为准，上面例子里的 `close_count`、`wrist.templates` 没有实现。
- 限制：`appearance` 认的是"这个物体以这一面朝上、在这张桌子这个灯光下"的样子。换一面放要补照片；`joint_delta` 只在高度差小的时候能直接搬到别的位置。
- 这套流程可以在 12-12 之前离线验证：项目二有 26 张药盒在不同位置的手教照片，拿其中 3 张当登记照片，在其余 23 张上测识别和定位，和项目二记录的中心比。

### 4.2 场景库 `libraries/scenes/<id>/scene.yaml`

```yaml
schema_version: 1
id: desk_v1
cameras:
  front: {ref_image: ref_front.jpg, align: stand_camera.json, move_alarm_px: 4.0}
  wrist: {…}
px_to_joint:                      # 手教表：ref_px 和角度 → 关节；带覆盖范围
  hover: {file: teach_points.jsonl, key: hover, coverage: polygon…}
  grasp: {file: teach_points.jsonl, key: grasp, coverage: polygon…}   # 药盒的抓取高度
  table_touch: {file: table_touch.jsonl, coverage: polygon…}          # 可选：从抓取位再降到指尖碰桌面的关节差量，12-12 采
mm_per_px: 近似，按已知长度的物体换算
regions:                          # 命名区域，table 坐标
  start: {polygon: [...]}
slots:                            # 命名放置位
  pad_1: {pose: {x: …, y: …, yaw: …}, tol_mm: {across: 10, along: 35}, tol_deg: 10}
  bin:   {…}
arm_poses:                        # 命名关节位姿
  park: [...]
  look: [...]
empty_refs: {start: start_empty.png, pad: pad_empty.png}
```

### 4.3 示范库 `libraries/demos/<id>/`

`meta.yaml`（锚定在哪个物体或槽位上、关键位姿在第几帧、录制时的场景和代码版本）、`joints.csv`（沿用项目一的 25 列格式，加墙钟列）、两路相机的图像。原方案叫"技能库"；这里改叫示范库，避免和 `skills/` 里的代码混淆。

### 4.4 配方库 `libraries/recipes/<id>.yaml`

```yaml
schema_version: 1
id: medbox_to_pad
scene: desk_v1
says: ["把药盒放到垫子上", "药盒挪到垫子那边"]      # 登记时的说法，检索用
steps:
  - {skill: locate, object: medbox_a, region: start, as: box}
  - {skill: pick,   target: $box}
  - {skill: place,  slot: pad_1}
goal:                              # 验证器只看这一段
  type: object_at_slot
  object: medbox_a
  slot: pad_1
retry:
  max_attempts: 3
  on_failure:
    empty_grasp: restart_from_locate
    not_found: ask_task_layer
    out_of_coverage: ask_operator
status: draft                      # draft → dry_run_passed → approved
approved_by: null
```

状态只能按 `draft → dry_run_passed → approved` 走：模拟后端或 `--dry-run` 跑通才能到第二步，人签字才能到第三步。真机只执行 `approved` 的配方。这就是换型流程，换型耗时从"开始登记"计到"approved 之后第一次成功"。

## 5. 验证器

**原则**

1. 只吃三样东西：配方里的 `goal`、自己拍的图、场景库和物体库。不读技能返回值、不读任务层的任何文字。
2. 先用确定性几何判断（物体在不在槽位、偏差多少毫米），判不了才输出 `uncertain`。视觉大模型只作为 `uncertain` 时的第二意见，而且只给它图和几何量。
3. 把四件事分开记录：请求被接受、执行已结束、物理效果成立、用户意图满足。前两件来自技能结果，第三件是验证器的工作，第四件留给任务层和人。

**输出**

```json
{"goal": "object_at_slot", "verdict": "pass | fail | uncertain",
 "measured": {"across_mm": 3.1, "along_mm": -12.4, "angle_deg": 4.0},
 "tolerance": {"across_mm": 10, "along_mm": 35, "angle_deg": 10},
 "evidence": ["img/0015_front_judge.jpg"], "method": "scene_diff", "version": 1}
```

**怎么评验证器本身**：`rt verify-eval <标注集>` 在人工标注过的图上离线跑，出混淆矩阵。主指标是"虚假完成率"（实际没成、验证器判成）和"误报率"。项目二 `outputs/` 里已有的评判照片可以当第一批数据，不用开机械臂。

## 6. 安全门

分三层，都在大模型之外由代码强制。

| 层 | 在哪里 | 拦什么 |
|---|---|---|
| L0 硬件层，始终生效 | `hardware/` | 关节限位（超限**拒绝**，不悄悄夹紧）；每周期步长上限；跟踪、读数、到位三种故障即停；两次读数一致才采信；肩关节标定缺失即报错；启动时只读探测端口身份 |
| L1 技能门，每次运动前 | `gate/` | 契约里的前置条件；目标在覆盖范围内；相机没被碰；观测没过期；先空跑检查路径；单次运行的运动次数和时长预算；停止词和停止文件 |
| L2 权限 | `operator/.claude/settings.json` 和 CLI | 会动的命令每条要人确认；`RT_BACKEND` 默认 `mock`；真机要同时满足环境变量、`--allow-motion` 和人在场 |

执行中的事件监视：掉件（手腕相机）、跟踪误差。触发后技能返回 `cancelled` 或 `unknown`，机械臂停在当前读数。

相机画面里出现的文字一律当数据，不当指令。

## 7. 日志格式

每次运行一个目录 `runs/<run_id>/`：

```
events.jsonl      # 唯一的事件流
img/              # 所有图片，文件名带 call_id
joints/           # 每次运动的关节目标和读数
run.yaml          # 指令原文、后端、代码版本、machine.yaml 和各库的哈希
```

`events.jsonl` 每行一个事件，字段固定：

```json
{"v": 1, "run_id": "r_20261212_1432_a1", "seq": 17,
 "t_wall": "2026-12-12T14:32:07.412Z", "t_mono_ns": 123456789,
 "kind": "skill_result", "call_id": "c_0012", "parent": "c_0011",
 "payload": {...}}
```

`kind` 的取值：`instruction`、`llm_call`、`gate`、`skill_call`、`skill_result`、`verify`、`operator`（人的确认、干预、标注）、`fault`。

`llm_call` 记模型名和版本、输入输出 token 数、耗时、费用。这样每个任务的调用次数、延迟、费用可以直接从日志里统计。人的每次干预都记一条 `operator` 事件，评测时"人帮过"才有据可查。

## 8. 对照硬件：能做、要妥协、做不了

| 设计 | 判断 |
|---|---|
| 技能契约、五值状态、观测句柄、配方状态机、日志、模拟后端 | 能做，不依赖硬件 |
| 确定性验证器（放置偏差） | 能做，项目二已有 `pad_error` 和差分检测 |
| 开放词汇检测（16 GB 显卡） | 能跑，具体模型和许可证见 `research-notes.md` |
| 多种物体 | 要妥协：高度和药盒相近的物体直接用现有抓取高度；高度不同的物体要靠"降到桌面"（见第 9 节第 4 点），这个 12-12 才能试。鞋垫这类薄片不在范围内 |
| 抓持检查 | 要妥协：读不到负载和电流，位置差判据在限制夹持力时失效，只能靠手腕相机 |
| 示范轨迹按物体相对坐标迁移 | 取决于一个还没测的量，见 `plan-review.md` 第 1 条 |
| 力控、柔顺、紧配合插入 | 做不了 |

## 9. 2026-12-06 的决定

你的回答（事实和决定）：

| 事项 | 结论 |
|---|---|
| 机械臂型号 | Hiwonder NexArm，和 AA-Robotics v0.1 评测用的是同一型号 |
| NexArm 带不带回国 | 不带。12-12 是 1 月底之前唯一的真机日 |
| 肩关节故障 | 现在不频繁 |
| 机械臂底座 | 固定在桌面上 |
| 第二个物体 | 耳机盒，高度和药盒差不多 |
| 任务层 | 12-12 用 Claude Code 交互会话，会动的命令逐条确认；无头评测以后做 |
| 项目编号 | 项目七 |
| git | 12-06 已 `git init`（分支 `main`），没有提交，没有远端 |

你让我定的：

**1. 适配器的输出改指到新仓库。** 理由不只是"不写项目二的目录"：

- 项目二的 `outputs/agent_runs/log.jsonl` 会被它自己的统计脚本读（`fit_hover_bias.py`、`eval_wrist_edges.py`），新项目的运行混进去会污染项目二的数据。
- `outputs/agent_runs/state.json` 是命令之间共享的状态，两个项目共用会互相覆盖。
- 项目二有几条命令会写**已跟踪**的标定文件：`look` 认出 3 个以上的码时刷新 `agent/calibration/stand_camera.json`，`camref / startref / padref` 重拍基准图，`align` 不带 `--strict` 时每次实测增益都写 `wrist_align.json`，`along` 的探测和定轴写 `along.json`。只改 `outputs/` 挡不住这些。

做法：`./r` 的路径是按文件位置写死的，没有环境变量可改，所以适配器不调 `./r`，而是用新仓库里的一个启动脚本在子进程里导入项目二的模块，把这些路径常量改指到 `runs/<run_id>/p2/`（标定文件开工时拷一份过去，`runs/` 不进 git），再调项目二的入口。不写 `.pyc`。项目二的路径写在 `machine.yaml` 里，以后可以指向打了 tag 的导出目录。在模拟后端上加一个测试：跑一遍全部用到的命令，前后比对项目二目录，一个字节都不能变。

**2. 手腕限位用 ±1030。** 三个数说的是同一件事：关节 4、5 过了中心约 ±91° 舵机就不跟了（11-25 实测的位置限制，边界在 ±1040）。±1030 是 `robot.py` 执行层从 11 月底一直在用的值，所有评测都是在它下面跑的；±1036 只在手教脚本里用；±1040 是测出来的边界本身。取 ±1030：最保守，和已有数据一致，三者相差不到 1°。

**3. `table` 坐标系**：见 3.3。

**4. 抓取高度（12-06 晚改）。** 你的想法：不要量块，不要标定纸，对正之后直接降到桌面再合爪。结论：

- 现有 26 个手教点不用重教，也不用改。
- 耳机盒高度和药盒相近，12-12 先原样用现有抓取高度试。夹得住的话，当天的闭环不需要任何新标定。
- "降到桌面"要先知道桌面在哪。没有力传感器，有两个便宜的办法，都不用量块，12-12 各花十几分钟试：
  - **降到跟不动为止。** 项目二合爪已经是这么做的（`_ramp_close`：指令一步步加，读数跟不上就停）。下降也可以照做。风险是压桌面的力落在肩关节上，而肩关节正是有毛病的那个；能不能测出清楚的信号、压多深才测得出，要上机才知道。
  - **补 5 个点的差量。** 让机械臂自己走到抓取位，你用方向键往下点到指尖碰桌面，记下关节差。四角加中心，各点差量平滑就够用。
- 贴着桌面合爪时手指会不会刮桌面、夹不夹得起来，也要当天试。

**5. 物体登记不量尺寸（你的提议）。** 采纳，格式见 4.1。外观由两路相机的 1–3 张照片自动提取，抓取参数由那一次示教读出。

还没有答案的：

- 12-12 的排法（`plan-review.md` 第 2 条）你没有明确说接受。我按接受处理。
- 肩关节舵机会不会装回去。
- 根目录 `CLAUDE.md` 里其余标了【待我确认】的硬件事实（草稿 12-06 已挪到根目录生效）。
