"""ACT with options: ``--policy.type=act_extras --policy.n_registers=8 --policy.hide_joints=0.45 --policy.direct_maps=true``.
LeRobot finds the model and the processors by the names of the two modules next to this one."""

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("act_extras")
@dataclass
class ACTExtrasConfig(ACTConfig):
    n_registers: int = 0  # learned tokens that belong to no image cell
    hide_joints: float = 0.0  # share of the training samples whose joint angles the model does not get
    direct_maps: bool = False  # height maps become tokens of relative heights instead of going through the ResNet
    strip_head: bool = False  # the action head also gets the front map's strip around the teeth (inputs.strip)
