"""后端接口：技能层和验证器只通过它碰机械臂和相机。mock 是默认；p2 是项目二命令的适配器。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

from ..contracts import Outcome


@dataclass
class Detection:
    object: str
    region: str
    pose_px: dict                     # {x, y, yaw}，支架相机基准画面像素和度
    reachable: bool
    mm_per_px: float | None = None    # 后端量得出就给，量不出用场景库里的近似值
    extra: dict = field(default_factory=dict)

    def row(self) -> dict:
        return asdict(self)


@dataclass
class Observation:
    ok: bool
    error: str | None = None          # view_blocked / camera_moved / camera_error / unsupported_object
    detections: list[Detection] = field(default_factory=list)
    image: str | None = None
    camera: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)


class Backend(ABC):
    name = "base"
    real = False

    @abstractmethod
    def arm_state(self) -> dict:
        """按实测读数：{ok, pose: park|start|table|carry|unknown, gripper: open|closed|unknown, detail}"""

    @abstractmethod
    def view(self, region: str) -> Outcome: ...

    @abstractmethod
    def observe(self, region: str, objects: list[str], whole_only: bool = False) -> Observation:
        """whole_only：只认整块轮廓，不把连在一起的大块拆开找（放完复查"还在不在原处"用，见 verify.check_left_source）。"""

    @abstractmethod
    def pick(self, obs_row: dict) -> Outcome: ...

    @abstractmethod
    def place(self, slot: str, picked_from: str | None, rest_at: str | None = None) -> Outcome:
        """rest_at：放完停在不挡这个区域的拍照姿态（场景库 regions.<区域>.view_pose）；None = 槽位的 leaves_arm_at。"""

    @abstractmethod
    def park(self) -> Outcome: ...

    @abstractmethod
    def recover(self) -> Outcome: ...
