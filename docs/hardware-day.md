# 真机日清单（12-12）

一天只有一次，按优先级排。前三段是当天的目标（一条完整闭环 + 一次失败后重试 + 一个新物体），后面三段是顺手采的数据，时间不够就不做。

这份清单里的命令**没有一条在真机上跑过**。写它时（2026-12-06）依据的是：模拟后端和"项目二代码 + 假串口假相机"上的 49 个测试。
每一段第一次执行都按"先看、再低速、一次一条"来。

## 0. 前一天（不碰硬件）

- [ ] `machine.yaml` 里 `p2.follower_shoulder_flipped` 填 `true` 或 `false`（肩关节舵机现在是不是装反的）。不填，所有开串口的命令都会拒绝。
- [ ] 项目一、二的工作区提交并打标签；`machine.yaml` 的 `p2.source` 改成新的提交号。
- [ ] `.venv/bin/pytest` 全过。
- [ ] `rt recipe status medbox_to_pad` 是 `dry_run_passed`；批准留到当天看过真机状态之后。
- [ ] 耳机盒带上。夹持方向（两指夹的那个方向）比药盒宽面的六成窄才能直接下降；更宽的话当天只做药盒的闭环。

## 1. 开工检查（只看，不动）

- [ ] 拉窗帘、只开顶灯。支架、相机没人碰过。
- [ ] 没有别的程序占着相机和串口：`lsof /dev/video* /dev/ttyUSB*` 应该什么都不打印（别的会话的监看窗口要关掉）。
- [ ] 手能够到机械臂电源开关。软件的停：另开一个终端 `touch runs/STOP`（之后会动的技能全部拒绝）；它停不了正在走的那一条命令，正在走的只有断电能停。
- [ ] 在**自己的终端**里：`export RT_BACKEND=p2 RT_ALLOW_HARDWARE=1`。第一次想放慢就再加 `export AGENT_SPEED_K=0.3`（项目二允许 0.3–1.0，平时 0.7；只影响搬运段，下降和合爪速度不变）。
- [ ] `rt capture state`。**这一条会打开串口、进桥接模式、上力矩**（项目二的 `Arm()` 就是这样），机械臂应该原地不动。看返回的 `pose` 和 `joints` 像不像眼前的姿态。
      不像，或者报肩关节换算不一致：到此为止，先查。
- [ ] `rt capture empty --region start --replace --allow-motion`：机械臂不在停放位会先问一次再过去，然后语音提示清空起点区、5 秒后拍。（12-06 已经在停放位拍过的话，这里重拍一张当天的。）
      是 `moved`：相机被碰过，手教表不能用，先把相机调回去（对着项目二的基准照片），不要往下走。
- [ ] `rt capture empty --region pad --allow-motion`：在停放位拍（2026-12-12 起；原来是起始姿势），垫子空着拍。机械臂在停放位时影子落在垫子左上部，照片里要有它。

## 2. 药盒的完整闭环（目标一）

- [ ] `rt recipe approve medbox_to_pad --by <名字>`
- [ ] 药盒摆在起点区中间。`rt run start --recipe medbox_to_pad --instruction "把药盒放到垫子上"`
- [ ] `rt run next --allow-motion`，一次一条，读完结果再发下一条。顺序应该是：view → locate → pick → place → view → 验证。
- [ ] 每一步对照：技能说的（`status`、`claims`）、眼睛看到的、最后验证器的 `verdict`。三者有一处对不上就记下来，这是当天最值钱的数据。
- [ ] 走通之后换到 `operator/` 目录开 Claude Code 会话，用一句话指令再走一遍（任务层选配方）。

遇到 `unknown` / `cancelled` / `needs_operator`：不重试。先看机械臂，再 `rt skill state`，再决定 `rt skill recover --allow-motion` 还是断电。

## 3. 失败后重试（目标二）

各做一次，看系统自己的反应对不对：

- [ ] **夹空**：`locate` 之后、`pick` 之前把药盒拿走。应该：`pick` 失败（读尺先发现就是 `align_low_confidence`，合爪才发现就是 `empty_grasp`）→ 配方重来 → 重新 `locate` 报没找到 → 问任务层。
- [ ] **放偏 / 没放上**：`place` 之后、验证之前把药盒从垫子上拿走。应该：技能说成功，验证器说 `object_missing` → 重来。
- [ ] **停**：搬运途中 `touch runs/STOP`。应该：下一条会动的命令被拒绝，状态 `needs_operator`。

## 4. 登记一个新物体并执行（目标三）

- [ ] `rt capture photo --object earcase --name 耳机盒 --shots 3 --allow-motion`：先回停放位，每张之前语音提示摆放、5 秒后拍。别把物体放进夹爪的影子里。
      返回 `need_pick` 时打开 `overlay` 那张图，看编号，`rt capture photo --object earcase --pick N`。
- [ ] 换位置和朝向再拍 1–2 张。每次看 `found_back`（应该是 n/n）和 `size_range_px`。
- [ ] `rt recipe clone medbox_to_pad --object earcase` → `RT_BACKEND=mock rt recipe dry-run earcase_to_pad` → 看一眼配方 → `approve`。
- [ ] 执行，和第 2 段一样一步一步来。**第一次合爪手放在电源开关上**：按力道合爪（顶住后多压 25 计数）从来没在真物体上跑过。
- [ ] 已知会不对的：放到垫子上时，松手的位置和高度还是药盒的；耳机盒比药盒矮的话是从半空松手。

## 5. 抓取位到桌面的差量，5 个点（顺手）

`rt capture touch --allow-motion`，每次量一个点，一共 5 个（起点区四角附近 + 中间）：

1. 药盒摆到要量的位置 → 工具拍照定位 → **把药盒拿走**（桌面空着量）。
2. 工具依次问：去上方、下降到抓取位。每条回答 y 才动。
3. 到抓取位后用方向键：↓ 往下一步（约 2 mm），↑ 往上一步，f 切细步（约 1 mm），指尖刚碰到桌面时按回车记下，q 放弃。
4. 工具自己回抓取位，再问一次回停放位。

工具的保护：最多往下 0.6 个 UP（约 3 cm）；目标超出项目二的关节限位就拒绝那一步；关节读数比指令高出 30 计数（看起来被桌面顶住）会自动退一步。
**30 这个数没有实测依据**，第一个点请盯着指尖自己判断，别等它退。往下点的时候手放在电源开关上。

量完看 `rt capture status` 里的 `k_spread`：5 个点的下探量差得小，说明桌面和手教的抓取层平行，以后全场用一个差量就行。

**2026-12-06 补：自动量。** `rt capture touch --point N --allow-motion`（N = 1–5，位置来自场景库，桌面空着）：机械臂自己往下探，
读数落后指令多出 12 计数就停、回抓取位、回停放位，不用键盘。当天量了 5 个点，结果见 `docs/roadmap.md`。不带 `--point` 还是上面的手动量法。

## 6. 录一条示范（顺手）

`rt capture demo --object earcase --allow-motion`。工具会：去停放位拍照记下物体在哪 → 去起始姿势 → 等主臂对齐 → 跟随。
夹起、放到垫子上、松开夹爪停 1 秒就结束，从臂自己回起始姿势。读出来的三样（在哪合爪、夹住时夹爪读数、在哪松手）存进 `libraries/objects/earcase/demo.json`。

- 硬物体录示范时夹爪限力（指令最多比读数多 40）是新加在串口这一层的，**没上过真机**。第一次先空着夹爪试一条（不放物体，合一下再张开）。
- 这条示范当天只是存下来：抓取高度、松手高度还没有接进自动抓放。

## 7. 顺手采的两样数据

- [ ] 几种已知厚度的薄片各合一次爪，记夹爪读数：量出"读数 2080 以上算夹空"对应多厚。
- [ ] 夹着东西和空着各抬起来拍几张手腕照片：以后做"薄边抬起来看有没有离地"用。

## 8. 收工

- [ ] `rt skill park --allow-motion`（或 `rt capture recover --allow-motion`），断机械臂电源（长时间上力矩肩关节会下垂）。
- [ ] `unset RT_ALLOW_HARDWARE`。
- [ ] 当天的数字、对不上的地方、出过的故障，当天记进 `docs/roadmap.md`；`runs/` 留着别删。
