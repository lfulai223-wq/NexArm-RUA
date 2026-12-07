# nexarm-retasking

在 NexArm 低成本六轴主从臂上做"语言指令 + 一次示范"的快速换型。换型的产物是一份**配方**：物体、槽位、技能序列、验证标准。
大模型只做三件事：按指令选配方、起草新配方、失败后在配方允许的选项里选一个。执行由确定性代码完成，结果由独立的验证器确认。

状态（2026-12-06）：只在模拟后端和"项目二代码 + 假串口假相机"上跑过，**还没有上过真机**。逐日记录见 [docs/roadmap.md](docs/roadmap.md)。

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
