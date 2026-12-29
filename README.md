# NexArm RUA

在 Hiwonder NexArm 低成本六轴主从臂上做的研究型 Robot Use Agent（RUA）：机器人在有限的人类干预下自己感知、理解任务、获得技能、验证结果、从失败里恢复、积累经验。
应用场景和验证方式是"语言指令 + 一次示范"的快速换型：新物体、新任务靠登记一份**配方**（物体、槽位、技能序列、验证标准）完成，不改代码。
大模型只做三件事：按指令选配方、起草新配方、失败后在配方允许的选项里选一个。执行由确定性代码完成，结果由独立的验证器确认，限位和安全检查由代码强制。

定位和取舍原则见 [docs/positioning.md](docs/positioning.md)：上面一段是方向，哪些已经有证据、哪些还没做，在那份文档里逐项写明。仓库 2026-12-18 之前叫 `nexarm-retasking`（旧名字的链接已经失效；Python 包名 `nexarm_rt` 和命令 `rt` 没改）。

状态（2026-12-18）：2026-12-06 到 12-13 在真机上开发和测试，真机抓取记录共 220 条（[records/grasps.jsonl](records/grasps.jsonl)，由运行日志生成，含失败、取消和重复尝试）；12-14 起只做离线工作。逐日记录见 [docs/roadmap.md](docs/roadmap.md)。

```
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/rt recipe dry-run medbox_to_pad
```

- 真机日清单：[docs/hardware-day.md](docs/hardware-day.md)；登记采集（空桌面、物体照片、桌面差量、示范）：`rt capture …`，见 `rt --help`
- 接口：[docs/contracts.md](docs/contracts.md)
- 设计和评审：[docs/repo-proposal.md](docs/repo-proposal.md)、[docs/plan-review.md](docs/plan-review.md)
- 调研：[docs/research-notes.md](docs/research-notes.md)
- 运行时操作规程：[operator/CLAUDE.md](operator/CLAUDE.md)
