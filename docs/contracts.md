# 接口定义

2026-12-06 ｜ 对应代码 `src/nexarm_rt/` ｜ 只在模拟后端和假硬件上验证过，没有上过真机

这里写的是已经实现的接口。设计理由在 `repo-proposal.md`。两处和提议不同：模块是单文件而不是分包（代码量还小）；
契约用 YAML 加 dataclass，没有用 pydantic。

## 1. 技能

契约的唯一来源是 `src/nexarm_rt/skills/contracts.yaml`，`rt skills` 把它导出成 JSON。下表是 12-06 的拷贝。

| 技能 | 作用 | 会动 | 输入 | 前置条件 | 失败码 |
|---|---|---|---|---|---|
| `state` | 读机械臂现在的姿态类别和夹爪状态（按实测读数判断，不看记录） | 否 | 无 | 无 | read_error |
| `view` | 把机械臂移到不挡住某个区域的拍照姿态 | 是 | `region`: RegionId | no_pending_unknown、not_stopped、within_budget、gripper_not_holding | pose_unrecognised、gripper_not_open、backend_refused、motion_fault、timeout、no_result |
| `locate` | 在一个区域里找一个已登记的物体，返回观测句柄 | 否 | `object`: ObjectId、`region`: RegionId | no_pending_unknown、region_visible | not_found、camera_moved、camera_error、unsupported_object |
| `pick` | 抓起 locate 找到的物体（悬停、手腕相机对正、下降、合爪） | 是 | `target`: ObsRef | no_pending_unknown、not_stopped、within_budget、gripper_open、target_fresh、target_is_latest、target_reachable | align_low_confidence、align_refused、align_no_progress、align_limit、empty_grasp、out_of_coverage、stale_observation、pose_unrecognised、backend_refused、motion_fault、timeout、no_result |
| `place` | 把夹着的物体放到一个命名槽位 | 是 | `slot`: SlotId | no_pending_unknown、not_stopped、within_budget、gripper_holding | dropped、not_holding、out_of_coverage、backend_refused、motion_fault、timeout、no_result |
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

## 6. 日志

每次运行一个目录 `runs/<run_id>/`：`events.jsonl`（唯一的事件流）、`run.yaml`（指令、后端、代码版本、库和 machine.yaml 的哈希）、
`observations.jsonl`（观测表，含坐标，任务层看不到）、`state.json`（游标和计数）、`p2/`（项目二适配器的全部输出）。

```json
{"v": 1, "run_id": "r_20261206_174047_91ab", "seq": 17, "t_wall": "2026-12-06T09:40:49.412Z", "t_mono_ns": 123456789,
 "kind": "skill_result", "call_id": "c_0003", "parent": "attempt_1", "payload": {}}
```

`kind`：`instruction`、`llm_call`（选配方、选恢复办法）、`gate`、`skill_call`、`skill_result`、`verify`、`executor`、
`operator`（人的放行、停止）、`fault`。`rt log` 给出一次运行的统计。

还没做的：`llm_call` 里的 token 数和费用（交互会话里 CLI 拿不到）；每次运动的关节轨迹文件（项目二适配器下暂时只有它自己的记录）。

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

- 拍照的固定流程（本人 2026-12-06 定）：读姿态 → 不在这个区域的拍照姿态就先过去 → 语音提示摆物体、手拿开 → 等 `--delay` 秒（默认 5）→ 拍 → 语音报结果。
- 参数里没有坐标：`--pick` 是叠加图上的编号。
- 会动的命令每条动作前问一次 `[y/N]`；标准输入不是终端时一律当没同意。真机上还要 `--allow-motion`。
- `table_touch.jsonl` 和 `demo.json` 里是关节计数（`frame: joint_counts`），只给标定用，不进技能接口。
  一行差量的字段：`target`（项目二的目标：基准画面像素和角度）、`k`（往下走了几个 UP）、`up`、`grasp_cmd`、`grasp_read`、`touch_cmd`、`touch_read`、`delta_read`、`backed_off`、`steps`。
- 照片和 `.png` 不进 git（`.gitignore`）；`appearance.npz`、`registration.json` 只有数。

## 8. 抓法规则库和抓取记录（2026-12-07）

规则在 `libraries/strategies/rules.yaml`，查表在 `src/nexarm_rt/strategy.py`，命令 `rt lib rules | strategy | records`。

- **事实**（`strategy.facts`）：`native`、`rigidity`（从材质来）、`has_demo`（这个摆法有没有示范）、`tall_at_demo`、`elongated`（这次轮廓长宽比 ≥ 1.5）、`pose`。
  每一项带来源：`user` 本人填的、`measured` 这次拍照量的、`library` 库里的登记、`derived:…` 从别的项推的、`llm` 大模型猜的（还没有）。不知道就是 `null`，不匹配任何规则。
- **决定**：`descent`（`fixed` 照示范的高度 / `guarded` 限力往下探 / `p2`）、`close`（`demo_command` 合到示范指令 / `limited` 限力合爪 / `full` 软物体一路合到底、一直顶着 / `p2`）、
  `hover`（`normal` / `high`）、`orient`（`short_side` / `unreliable` / `p2`，目前只记录）。每个决定由文件里最先匹配的规则给出。
- **现在的作用范围**：规则只解释和记录，执行用的仍是物体库里写的抓法；`rt capture fit` 选合爪方式时查规则。让规则直接决定没有示范的新物体怎么抓，是下一步。

抓取记录 `records/grasps.jsonl`，一次真的去抓了的 `pick` 一行，只由运行日志生成（`strategy.collect`），只收真机运行：

| 字段 | 含义 |
|---|---|
| `schema` `run` `call` `t` `backend` `code` `libraries_hash` `recipe` | 哪次运行的哪次调用，当时的代码和库版本 |
| `object` `material` `facts` `sources` `assumed` | 物体和当时的事实；`assumed` 是回填时反推的项 |
| `located` | 这次定位：中心、角度、轮廓长宽（px）、颜色相似度 |
| `rules` `rules_source` `method` | 用的规则（`编号@版本`）；`run` = 运行时记下的，`backfill` = 事后按规则重算且和实际命令一致 |
| `observed` | 从实际发给项目二的命令读出的抓法（不看技能自己怎么说） |
| `note` | 抓法和规则不一致时的说明；这种记录 `rules` 为空，不算任何规则的证据 |
| `pick` `place` `verify` `outcome` | 夹爪读数和指令、放置结果、验证结论；`outcome` ∈ `verified` / `verify_failed` / `not_verified` / `not_placed` / `pick_failed` 等 |

`picked`（夹爪判为夹住）会高估成功：搬运途中滑掉的那次也算夹住。说成功率用 `verified`，并且要看 `verify.reason`——验证失败里有验证器自己量不准的情况。

