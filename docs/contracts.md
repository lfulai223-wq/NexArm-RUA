# 接口定义

2026-12-06 ｜ 对应代码 `src/nexarm_rt/` ｜ 只在模拟后端和假硬件上验证过，没有上过真机

这里写的是已经实现的接口。设计理由在 `repo-proposal.md`。两处和提议不同：模块是单文件而不是分包（代码量还小）；
契约用 YAML 加 dataclass，没有用 pydantic。

## 1. 技能

契约的唯一来源是 `src/nexarm_rt/skills/contracts.yaml`，`rt skills` 把它导出成 JSON。下表是 12-06 的拷贝。

| 技能 | 作用 | 会动 | 输入 | 前置条件 | 失败码 |
|---|---|---|---|---|---|
| `state` | 读机械臂现在的姿态类别和夹爪状态（按实测读数判断，不看记录） | 否 | 无 | 无 | read_error |
| `view` | 把机械臂移到不挡住某个区域的拍照姿态（已经在那里就只读一次姿态、不发运动命令；项目二适配器上 park 的门槛见 `p2.PARK_SKIP_TOL`） | 是 | `region`: RegionId | no_pending_unknown、not_stopped、within_budget、gripper_not_holding | pose_unrecognised、gripper_not_open、backend_refused、motion_fault、timeout、no_result |
| `locate` | 在一个区域里找一个已登记的物体，返回观测句柄 | 否 | `object`: ObjectId、`region`: RegionId | no_pending_unknown、region_visible | not_found、camera_moved、camera_error、unsupported_object |
| `pick` | 抓起 locate 找到的物体（悬停、手腕相机对正、下降、合爪） | 是 | `target`: ObsRef | no_pending_unknown、not_stopped、within_budget、gripper_open、target_fresh、target_is_latest、target_reachable | align_low_confidence、align_refused、align_no_progress、align_limit、empty_grasp、out_of_coverage、stale_observation、pose_unrecognised、backend_refused、motion_fault、timeout、no_result |
| `place` | 把夹着的物体放到一个命名槽位 | 是 | `slot`: SlotId；可选 `rest_at`: RegionId（放完停在不挡这个区域的拍照姿态；不给 = 槽位的 `leaves_arm_at`。不验证的运行由执行器填取物区域） | no_pending_unknown、not_stopped、within_budget、gripper_holding | dropped、not_holding、out_of_coverage、backend_refused、motion_fault、timeout、no_result |
| `park` | 回到停放位 | 是 | 无 | no_pending_unknown、not_stopped、within_budget | pose_unrecognised、gripper_not_open、backend_refused、motion_fault、timeout、no_result |
| `recover` | 按实测姿态判断机械臂在哪，先抬高再回停放位；认不出就不动 | 是 | 无 | not_stopped | pose_unrecognised、gripper_not_open、backend_refused、motion_fault、timeout、no_result |

输入只有四种类型，没有一种能装坐标：

| 类型 | 形状 | 从哪来 |
|---|---|---|
| `ObsRef` | `obs_0007` | `locate` 返回的观测句柄 |
| `ObjectId` | 库里的名字 | `libraries/objects/` |
| `SlotId` | 库里的名字 | 场景库的 `slots` |
| `RegionId` | 库里的名字 | 场景库的 `regions` |

## 2. 结果信封

每次技能调用返回一行 JSON：

```json
{"skill": "pick", "version": 1, "call_id": "c_0003", "status": "failed", "reason": "empty_grasp", "retryable": true,
 "claims": {"object_in_gripper": false}, "observations": [], "evidence": {"images": []}, "motion": {}, "detail": {},
 "t_start": "…Z", "t_end": "…Z"}
```

| `status` | 含义 | 执行器怎么处理 |
|---|---|---|
| `succeeded` | 走完且自查通过。物理效果要验证器确认 | 下一步 |
| `failed` | 走了但没达到效果，原因在 `reason` | 查配方的 `retry.on_failure`，没写就交给任务层 |
| `refused` | 安全门或前置条件没过，机械臂没动 | 同上；`motion_not_allowed` 不算一次失败 |
| `cancelled` | 被中断 | 一律交给人 |
| `unknown` | 超时、没有结果、运动故障 | 一律交给人；之后 `recover` 成功前，其他会动的技能都被拒绝 |

`claims` 是技能自己的说法，验证器不读。

## 3. 安全门

每个技能执行前逐条检查契约里的前置条件（`gate.py`），每次检查记一条 `gate` 事件。

| 检查 | 拒绝原因 | 依据 |
|---|---|---|
| `no_pending_unknown` | `pending_unknown` | 上一个结果是 unknown / cancelled，还没 recover |
| `not_stopped` | `stop_requested` | `runs/STOP` 或运行目录里有 `STOP` 文件 |
| `within_budget` | `budget_exceeded` | 本次运行的运动次数到了配方的 `budget.max_motions` |
| `gripper_open` / `gripper_not_holding` | `gripper_not_open` | 实测夹爪读数 |
| `gripper_holding` | `not_holding` | 实测夹爪是合着的（读不到负载，真夹住没有要靠验证器） |
| `region_visible` | `view_blocked` | 实测机械臂姿态是不是那个区域的拍照姿态 |
| 上面三条读不到机械臂时 | `arm_unreadable` | 读姿态的命令失败（串口不在、没返回读数）。不当成"夹爪没张开""姿态不对"；和故障一样只能交给人（`library.FORCED_OPERATOR`）。验证器和放完复查读不到时也报这个原因，结论是 `uncertain` |
| `target_fresh` | `stale_observation` | 观测不超过 120 秒（占位值） |
| `target_is_latest` | `stale_observation` | 句柄必须是最近一次观测 |
| `target_reachable` | `out_of_coverage` | 观测时后端判断的可达性 |

另外三道开关在门之外：

- 后端默认 `mock`。真机后端 `p2` 要本人设 `RT_ALLOW_HARDWARE=1`，并且 `machine.yaml` 里肩关节装反与否已确认、和实际换算状态一致。
- 真机上会动的技能要带 `--allow-motion`，而且只能通过 `approved` 的配方执行（`park`、`recover` 除外）。
- 项目二自己的安全层（限位、限速、故障即停、手教覆盖范围）原样在底下生效。

## 4. 配方

格式见 `libraries/recipes/medbox_to_pad.yaml`。`rt recipe check` 检查：技能存在、输入合法、名字在库里、变量先绑定后使用、
重试规则只用 `restart / ask_task_layer / ask_operator / abort`，且故障类原因只能 `ask_operator`。

状态 `draft → dry_run_passed → approved` 存在配方旁边的 `<id>.status.json` 里，和配方内容的哈希绑定：

- `rt recipe dry-run <id>`：在模拟后端上一次跑通（含验证）才记 `dry_run_passed`。
- `rt recipe approve <id> --by 名字`：只有本人用。
- 配方改一个字，状态退回 `draft`；运行中途配方被改，运行中止。

### 物体库里和抓取有关的两项

| 字段 | 取值 | 含义 |
|---|---|---|
| `grip.mode` | `force` | 合到被顶住为止，再多压固定的计数（项目二 `_ramp_close` 的原规则）。能用夹爪读数判断夹没夹住 |
| | `width`（带 `cap`） | 合到固定指令就停。给软的物体用；判不出夹没夹住 |
| | `p2_default` | 沿用项目二现在的设置（药盒：固定 1660） |
| `align.mode` | `p2_native` | 项目二为药盒写的自动读尺，最多对正 4 次 |
| | `none` | 不对正，直接下降。只该用在比两指开口窄得多的物体上（依据见 `roadmap.md` 2026-12-06 晚） |

没有登记外观（`appearance.npz`）又不是项目二认识的物体，`locate` 报 `unsupported_object`。

登记过的物体怎么认（`register.match` / `claim`）：一块变化轮廓要同时满足
① 长、宽、面积在这个区域登记照片的范围里（放宽 `margin`，默认 40%）；
② 面积还要对得上认出的摆放姿态在这个区域的登记照片（同样放宽；姿态分不清时几种都算；没有这个姿态的照片就不查。2026-12-07 起）；
③ 颜色直方图和最像的一张登记照片的交集 ≥ 0.5；
④ 库里别的物体尺寸也对得上、颜色分更高时让给它。药盒是项目二原生的物体，没有登记外观，不参加 ④。

## 5. 验证器

`verify.py`，不 import `skills`。输入只有配方的 `goal`、它自己触发的一次观测、场景库。

```json
{"goal": {"type": "object_at_slot", "object": "medbox_a", "slot": "pad_1"},
 "verdict": "pass | fail | uncertain", "reason": null,
 "measured": {"along_mm": 0.4, "across_mm": -21.9, "angle_deg": 0.0, "along_px": 0.2, "across_px": -11.9, "mm_per_px": 1.84, "point": "center"},
 "tolerance": {"across_mm": 10, "along_mm": 35, "angle_deg": 10},
 "evidence": ["…look_pad.jpg"], "method": "p2_observe", "version": 2}
```

- `measured.point`：量的是物体的哪个点。`center` 是轮廓中心；`base` 是立着的细长物体的底（观测的 `extra.base_px`，算法见 `register.base_point`）。
  版本 2（2026-12-07）起有这一项：立着的瓶子按中心量会偏约 17 mm，版本 1 的这类结果不可比。

- `fail` 的原因：`object_missing`（槽位所在区域里没找到）、`placement_off`（找到了但超差）。
- `uncertain` 的原因：`view_blocked`（机械臂挡着）、`camera_moved`、`camera_error`。看不清就说看不清，不猜。
- 偏差的定义和项目二 `vision.pad_error` 相同：沿槽位长边、垂直长边、角度按 180° 对称。mm 是近似换算。
- 目前只有 `object_at_slot` 一种目标。

### 5.1 放完复查取物区域（`check_left_source`，2026-12-07）

不验证的运行（`rt queue` / `rt ask` 的默认）没有人看放置垫。执行器在配方的技能做完、结束之前做一次复查：机械臂已经停在取物区域的拍照姿态
（`place` 的 `rest_at`），不动，读一次姿态、拍一张，看物体还在不在这个区域。只认整块轮廓（`observe(..., whole_only=True)`，不拆连成一块的大块）。

```json
{"check": "left_source", "object": "plush", "region": "start", "verdict": "still_there", "reason": "still_at_source",
 "found_px": {"x": 339.0, "y": 186.0, "yaw": 12.0}, "before_px": {"x": 340.6, "y": 172.0}, "moved_px": 14.1,
 "evidence": ["…locate.jpg"], "camera": {}, "method": "p2_observe", "version": 1}
```

- `verdict`：`still_there`（还在 = 没搬走，按失败处理，原因码 `still_at_source`）/ `left`（这个区域里找不到它了）/ `uncertain`（姿态不对、相机被碰、相机打不开；不猜，照常结束为 `done_unverified`）。
- `left` 只说明它离开了取物区域，**不说明放好了**。`done_unverified` 的含义不变。
- 判断只看这一张照片：整个区域里还认得出它就是 `still_there`，不按"离原来的位置多近"判（真机三次夹空，物体被碰开了 14、39、67 px）。
  `before_px`、`moved_px` 是执行器从抓之前的定位补记的，只用来事后看被碰开了多远。
- 记成事件 `source_check`，不是 `verify`：抓取记录要分得开"复查过"和"验证过"。

## 6. 日志

每次运行一个目录 `runs/<run_id>/`：`events.jsonl`（唯一的事件流）、`run.yaml`（指令、后端、代码版本、库和 machine.yaml 的哈希）、
`observations.jsonl`（观测表，含坐标，任务层看不到）、`state.json`（游标和计数）、`p2/`（项目二适配器的全部输出）。

```json
{"v": 1, "run_id": "r_20261206_174047_91ab", "seq": 17, "t_wall": "2026-12-06T09:40:49.412Z", "t_mono_ns": 123456789,
 "kind": "skill_result", "call_id": "c_0003", "parent": "attempt_1", "payload": {}}
```

`kind`：`instruction`、`llm_call`（选配方、选恢复办法）、`gate`、`skill_call`、`skill_result`、`verify`、`source_check`（5.1）、`executor`、
`operator`（人的放行、停止；事后标"夹错了物体"：`action: wrong_object`，带 `call`、`recorded_as`、`actual`、`why`，由 `rt lib wrong-object` 追加，原来的事件不改）、`fault`。`rt log` 给出一次运行的统计。

`llm_call` 的字段（2026-12-07 起，`rt ask` 走真的规划器时）：`purpose`（`choose_recipe` / `choose_recovery`）、`planner`、`model`（要的）、
`served_model`（实际答的；服务端换过模型时不同）、`choice`；选恢复办法时还有 `call`：`latency_s`、`input_tokens`、`output_tokens`、`request_id`、
`fallback`、`input`（给模型看的情况摘要）、`raw`（原始输出）。规划本身的完整记录在 `runs/ask_*.json`（指令、库的哈希、原始输出、检查结果），
每件的 `llm_call` 用 `plan_file` 指过去。`rt run start --instruction` 和 `rt run decide` 仍是由调用方带进来的选择，没有 token 数。

还没做的：每次运动的关节轨迹文件（项目二适配器下暂时只有它自己的记录）。

## 6.1 任务层（`rt ask`，`src/nexarm_rt/tasklayer.py`）

- 输入一句话，输出 `{recipes: [配方 id…], unsupported: [原话片段…], clarify: "要问的话"}`。配方 id 由结构化输出限定在库里的枚举中，代码再查一遍（`check_plan`）。
- 模型看到的库（`catalog()`）只有名字：物体的 id、叫法、材质；配方的 id、物体、从哪个区域到哪个区域、例句。没有任何数字。
- 只有"格式对、`unsupported` 为空、`clarify` 为空、至少一件"才执行；一部分做不了就整句不做。执行走 `rt queue` 的同一条路（确认一次、同样的停机规矩）。
- 失败恢复（`--recovery model`）：只在配方的 `task_layer_options` 里选；输入是 `situation()` 的摘要（原因码和解释、第几次、之前的失败、验证器量的偏差），没有图像和坐标。
  模型没给出有效答案时按队列的规矩选，并记成 `by: policy`。
- 规划器：`keyword`（确定性基线，不联网）、`claude`（Anthropic API，`RT_TASK_MODEL` 默认 `claude-opus-5-5`，`RT_TASK_EFFORT` 默认 `medium`，
  开了服务端的拒答换模型 `fallbacks: "default"`，换了会记下来）、`deepseek`（2026-12-18 加，只为离线评测；DeepSeek 的 OpenAI 兼容接口，`RT_DEEPSEEK_MODEL` 默认 `deepseek-flash`，
  `RT_DEEPSEEK_THINKING` 取 `on` / `off`；要装 `pip install -e '.[deepseek]'`，密钥只从环境变量 `DEEPSEEK_API_KEY` 读、不进任何记录）。`rt ask` 的默认规划器没变。
  评测：`scripts/eval_task_layer.py`，用例 `evals/task_layer_v1.yaml`，结果 `evals/results/`。
- 评测的口径（判分版本 2，2026-12-18）：
  - 输出没过 `check_plan` 的一律记 `invalid_output`，在"该拒绝"的用例上也不算对（版本 1 里一个每次都出错的规划器能拿 15/41）。恢复用例里按队列规矩兜底的（`by: policy`）记 `fallback`，不算模型答对，兜底碰巧对了几条单列。
  - 汇总里另有 `plan_refuse_n`（该拒绝的用例数，一个什么都不做的规划器白拿这么多）和 `plan_correct_execute`（该执行的用例里对了几条）；比较规划器时看后一个。
  - 花钱的规划器不带 `--yes` 不发请求，只打印要发多少次和估的费用（估的，按高峰价、没用它的分词器核过）；带了 `--yes` 先查凭据，没有就在第一次请求之前退出。
  - 每轮一个结果文件，记着提示词和用例的哈希（`prompt_sha`、`prompt_template_sha`、`cases_sha`）、提交号和有没有未提交的改动、用量和按用量算的费用。
    退出码：0 跑完，1 评测自己的代码出错（连着 3 条就停，一条规划器结果都没有时不写文件），2 没带 `--yes`，130 被打断（已跑的照存，标 `incomplete`）。
  - 两个模型不是同等条件：Claude 的格式由结构化输出限定，DeepSeek 只有 JSON 模式、格式写在提示词里；两边的思考设置不对等；DeepSeek 有自动的前缀缓存。写结果时要带上这几句。
  - DeepSeek 的单次请求超时是 60 秒一段、不是总时限，最多发 3 次；没有接进 `rt ask` 的真机恢复决策，接之前要先定总时限。**DeepSeek 这条路没有发过一次真的请求**（没装 SDK、没给密钥），只在假客户端上测过。

## 7. 登记采集（`rt capture`）

不是技能，任务层用不了会动的那几条；由本人在自己的终端里做。实现在 `src/nexarm_rt/capture.py`，都只在 `p2` / `p2fake` 后端上可用。

| 命令 | 碰什么 | 产物 |
|---|---|---|
| `rt capture status` | 不碰硬件 | 空桌面有没有、差量量了几个点、每个物体几张照片 |
| `rt capture state` | 开串口、上力矩，不移动 | 姿态类别 |
| `rt capture empty --region R [--replace]` | 开串口读姿态；不在拍照姿态就先过去（会动，先问）；支架相机 | `libraries/scenes/<场景>/empty_<R>.png`（旧的改名留着） |
| `rt capture photo --object ID [--name 叫法] [--shots N] [--pick N]` | 同上；带 `--pick` 时什么都不碰 | `libraries/objects/<ID>/` 下的 `photos/`、`registration.json`、`appearance.npz`、`object.yaml` |
| `rt capture register --object ID [--name 叫法] [--start-shots N] [--pad-shots N] [--keep-empty]` | 会动；一气呵成：每个区域先拍空的再拍 N 张（默认各 3），全程语音，只在开头问一次 | 同 `empty` + `photo` |
| `rt capture view --region R` / `recover` | 会动 | — |
| `rt capture touch` | 会动；键盘往下点 | `libraries/scenes/<场景>/table_touch.jsonl`，每点一行 |
| `rt capture demo --object ID` | 会动；主臂遥操作 | `libraries/objects/<ID>/demo.json`、`demo.joints.txt` |
| `rt capture fit --object ID [--out-of-range clamp\|give_up] [--why 原因]` | 不碰硬件（只算数） | 把示范换成物体库里的抓放参数，见下面"示范 → 物体库" |

- 拍照的固定流程（本人 2026-12-06 定）：读姿态 → 不在这个区域的拍照姿态就先过去 → 语音提示摆物体、手拿开 → 等 `--delay` 秒（默认 5）→ 拍 → 语音报结果。
- 参数里没有坐标：`--pick` 是叠加图上的编号。
- 会动的命令每条动作前问一次 `[y/N]`；标准输入不是终端时一律当没同意。真机上还要 `--allow-motion`。
- `table_touch.jsonl` 和 `demo.json` 里是关节计数（`frame: joint_counts`），只给标定用，不进技能接口。
  一行差量的字段：`target`（项目二的目标：基准画面像素和角度）、`k`（往下走了几个 UP）、`up`、`grasp_cmd`、`grasp_read`、`touch_cmd`、`touch_read`、`delta_read`、`backed_off`、`steps`。
- 照片和 `.png` 不进 git（`.gitignore`）；`appearance.npz`、`registration.json` 只有数。

**新物体的几条规矩（本人 2026-12-18 定，为 RT-New；只在模拟后端和假硬件上测过）。** "新物体"指 `rt capture photo` 新建的条目，`object.yaml` 的 `registered` 里带两个记号；库里原有的四件没有记号，行为不变。

- `registered.photo_rule: start_two_rows`：起点区的登记照片至少两张、前后不在同一行（基准画面的 y 差 40 以上；分了摆法的只数示范那个摆法的）。
  `photo` 的结果和 `status` 里有 `photo_rule`（`ok`、各张在第几行、`need`）；不满足时 `fit` 返回 `photo_rule_unmet`，什么都不写。
- 碎块提醒：选中的那一块旁边 12 像素以内还有别的变化块（包括小到不算候选的），`photo` 的结果带 `fragments` 和 `warning`，overlay 里画黄圈，`registration.json` 里那张照片记下 `fragments`。只提醒，照片照收。
- `registered.demo_grip_max: ceiling`：录示范时夹爪上限放到 `machine.yaml` 的 `p2.grip_max_ceiling`（现在 2601），`demo.json` 的 `grip_limit` 记着用的是哪个上限。
- 录示范前先在起点区找一次物体（`--trial` 除外）：没找到、或者物体中心出了手教表的覆盖范围，停在拍照之后、遥操作之前（`stopped_at: locate`，原因码 `demo_locate_failed` / `demo_object_not_located` / `demo_object_out_of_coverage`），不写 `demo.json`。

**示范 → 物体库（`rt capture fit`）。** 抓取高度来自示范，松手高度 = 抓取高度 + 0.1 个 UP。另外按规则库写三样，每样带着"是 fit 写的"记号；没有记号的是手写的，fit 不改、不删、不接管：

| 写什么 | 什么时候 | 记号 |
|---|---|---|
| `hover: high` | 示范抓取高度超过 0.8 个 UP（规则 `tall_hover_high`） | `hover_rule` |
| `grip_max` = 示范合爪时的指令 | 合爪方式是"合到示范的指令"、指令超过项目二的 2100；超过 `machine.yaml` 的上限就拒绝 | `grip_max_source.by` |
| `aim_correct: landing_field` | 没分摆法、示范抓取高度超过 0.8 个 UP（规则 `tall_landing_correct`） | `aim_correct_rule` |

分了摆法（`poses`）的物体这三样写在各摆法里，fit 不写，规则要而库里没有时在结果里提示（`hover_hint`、`aim_hint`）。重新 fit 出不再需要的，只删 fit 自己写的。

抓取或松手高度出了启动器的范围（−0.3 到 0.8，抬高悬停时到 2.4）时不自己定：终端里当场问，没有终端要 `--out-of-range`。
`clamp` 把抓取夹到边界、松手按"抓取 + 0.1"重算；`give_up` 不写高度、标 `unusable`（定位时适配器拒绝，`object_unusable`）。选了什么记在 `fit_decision`（谁、什么时候、从哪条路、算出来的和用的各是多少、原因）。
两样都没有就什么都不写，返回 `k_out_of_range` 和两条重跑命令。`--out-of-range` 只能带本人在当前对话里选的那个，Claude 不替本人选。

适配器在定位时多查两样（查不过就是 `unsupported_object`，不动）：合爪目标 `grip.cap` 超过 `grip_max`（没写就是 2100）；`unusable`。

## 8. 抓法规则库和抓取记录（2026-12-07）

规则在 `libraries/strategies/rules.yaml`，查表在 `src/nexarm_rt/strategy.py`，命令 `rt lib rules | strategy | records`。

- **事实**（`strategy.facts`）：`native`、`rigidity`（从材质来）、`has_demo`（这个摆法有没有示范）、`tall_at_demo`、`elongated`（这次轮廓长宽比 ≥ 1.5）、`pose`。
  每一项带来源：`user` 本人填的、`measured` 这次拍照量的、`library` 库里的登记、`derived:…` 从别的项推的、`llm` 大模型猜的（还没有）。不知道就是 `null`，不匹配任何规则。
- **决定**：`descent`（`fixed` 照示范的高度 / `guarded` 限力往下探 / `p2`）、`close`（`demo_command` 合到示范指令 / `limited` 限力合爪 / `full` 软物体一路合到底、一直顶着 / `p2`）、
  `hover`（`normal` / `high`）、`orient`（`short_side` / `unreliable` / `p2`，目前只记录）。每个决定由文件里最先匹配的规则给出。
- **第五项 `aim_correct`**（2026-12-18）：瞄的点要不要按落点误差场修。不在上面四个决定里，只有规则给了才有（`upright_landing_correct`、`tall_landing_correct`），没有规则给就是不修。
  物体库写的和规则给的不一样时，那次抓取不算任何规则的证据（`explain` 的 `agrees`）。
- **现在的作用范围**：规则只解释和记录，执行用的仍是物体库里写的抓法；`rt capture fit` 写物体库时查规则（合爪方式；2026-12-18 起还有悬停和落点修正）。让规则直接决定没有示范的新物体怎么抓，是下一步。

抓取记录 `records/grasps.jsonl`，一次真的去抓了的 `pick` 一行，只由运行日志生成（`strategy.collect`），只收真机运行：

| 字段 | 含义 |
|---|---|
| `schema` `run` `call` `t` `backend` `code` `libraries_hash` `recipe` | 哪次运行的哪次调用，当时的代码和库版本 |
| `object` `material` `facts` `sources` `assumed` | 物体和当时的事实；`assumed` 是回填时反推的项 |
| `located` | 这次定位：中心、角度、轮廓长宽（px）、颜色相似度 |
| `rules` `rules_source` `method` | 用的规则（`编号@版本`）；`run` = 运行时记下的，`backfill` = 事后按规则重算且和实际命令一致 |
| `observed` | 从实际发给项目二的命令读出的抓法（不看技能自己怎么说） |
| `note` | 抓法和规则不一致、或者夹错了物体时的说明；这种记录 `rules` 为空，不算任何规则的证据 |
| `wrong_object` | 本人事后标的"夹错了物体"：`actual`（实际夹到的）、`why`（依据）、`marked`（标的时间）；没标是 `null` |
| `pick` `place` `source_check` `verify` `outcome` | 夹爪读数和指令、放置结果、放完复查（5.1）、验证结论；`outcome` ∈ `verified` / `verify_failed` / `not_verified` / `not_moved`（"放下"了，复查时它还在取物区域）/ `not_placed` / `pick_failed` / `wrong_object`（夹到的不是记录里的物体）等 |

记录的 `schema` 2（2026-12-07）起有 `source_check` 和 `not_moved`；schema 1 的记录那时没复查，夹空却判成夹住的也记成了 `not_verified`。
`schema` 3（2026-12-08）起有 `wrong_object`。标了之后用 `strategy.refresh` 从日志重算这次运行的记录，原位替换文件里原来的行（记录仍然不手写）。

`picked`（夹爪判为夹住）会高估成功：搬运途中滑掉的那次、夹空却判成夹住的那次都算夹住。说成功率用 `verified`，并且要看 `verify.reason`——验证失败里有验证器自己量不准的情况。

