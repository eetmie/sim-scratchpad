"""LeRobot's ACT plus options; with both off it is plain ACT.

n_registers: transformers use image cells with nothing in them as scratch space, which shows as attention on bare floor
("Vision Transformers Need Registers", arXiv 2309.16588). Registers give them a place for that: they go through the
encoder behind the image cells, and the decoder can attend to them.

hide_joints: a scripted expert's actions are close to a function of the joint angles, so a model can read them off
there and neglect the images. During training a learned token takes the place of the joint angles in this share of the
samples. The VAE encoder, which is only there in training, still gets them.

direct_maps: a height map is no photo, and an ImageNet ResNet need not be the right reader for it. With this option the
maps skip it: the 64 x 64 grid of heights, minus the mean of its known cells (a real map is trustworthy in relative,
not absolute height), is cut into 8 x 8 patches, and a small network learnt from scratch turns each patch's heights and
known-flags into one token. That gives 8 x 8 tokens per map, as many as the ResNet gave the 256-pixel map image.
"""

import einops
import torch
from configuration_act_extras import ACTExtrasConfig
from inputs import MAPS, NAMES, PREFIX
from lerobot.policies.act.modeling_act import ACTDecoder, ACTEncoder, ACTPolicy


class RegisterEncoder(ACTEncoder):
    def forward(self, x, pos_embed, key_padding_mask=None):
        registers = self.registers.weight.unsqueeze(1)  # (registers, 1, width), empty tokens told apart by position
        x = torch.cat((x, x.new_zeros(len(registers), *x.shape[1:])))
        return super().forward(x, torch.cat((pos_embed, registers.to(pos_embed.dtype))), key_padding_mask)


class RegisterDecoder(ACTDecoder):
    def forward(self, x, encoder_out, decoder_pos_embed=None, encoder_pos_embed=None):
        # The decoder tells the registers apart by their contents, which the encoder has filled.
        missing = len(encoder_out) - len(encoder_pos_embed)
        empty = encoder_pos_embed.new_zeros(missing, *encoder_pos_embed.shape[1:])
        return super().forward(x, encoder_out, decoder_pos_embed, torch.cat((encoder_pos_embed, empty)))


class HidingLinear(torch.nn.Linear):
    """The joint angles' projection; in training some samples get the ``hidden`` token instead."""

    def forward(self, x):
        token = super().forward(x)
        if not self.training:
            return token
        hide = torch.rand(len(x), 1, device=x.device) < self.share
        return torch.where(hide, self.hidden.to(token.dtype), token)


class MapPatches(torch.nn.Module):
    GRID, PATCH = 64, 8
    GREY_ZERO, GREY_RANGE, SCALE = 128, 112, 3  # map coding (ros2/map_contract.py) and the relative heights' gain
    RED_MEAN, RED_STD = 0.485, 0.229  # ImageNet statistics, which train.py gives every image input

    def __init__(self, width):
        super().__init__()
        inputs = 2 * self.PATCH**2
        self.embed = torch.nn.Sequential(torch.nn.Linear(inputs, width), torch.nn.GELU(), torch.nn.Linear(width, width))

    def cells(self, image):
        """(batch, 2, 64, 64) relative heights and known-flags from a normalised (batch, 3, height, width) map image,
        whose cells were enlarged."""
        grey = (image[:, :1].float() * self.RED_STD + self.RED_MEAN) * 255
        grey = torch.nn.functional.interpolate(grey, size=(self.GRID, self.GRID), mode="nearest-exact")[:, 0]
        known = (grey > 0.5).float()  # unknown cells are 0, known ones at least 16
        height = (grey - self.GREY_ZERO) / self.GREY_RANGE * known  # in units of the map's height limit
        mean = height.sum((1, 2), keepdim=True) / known.sum((1, 2), keepdim=True).clamp(min=1)
        return torch.stack(((height - mean) * known * self.SCALE, known), dim=1)

    def forward(self, image):
        """(batch, width, 8, 8) tokens, in the layout of a ResNet feature map."""
        patches = einops.rearrange(self.cells(image), "b c (h p) (w q) -> b h w (c p q)", p=self.PATCH, q=self.PATCH)
        return einops.rearrange(self.embed(patches.to(image.dtype)), "b h w d -> b d h w")


class MapBackbone(torch.nn.Module):
    """ACT calls its backbone once per image, in the order of the image features: maps go to MapPatches."""

    def __init__(self, backbone, is_map, width):
        super().__init__()
        self.backbone, self.is_map, self.count = backbone, is_map, 0
        self.maps = MapPatches(width)

    def forward(self, image):
        is_map = self.is_map[self.count % len(self.is_map)]
        self.count += 1
        return {"feature_map": self.maps(image) if is_map else self.backbone(image)["feature_map"]}


class ACTExtrasPolicy(ACTPolicy):
    config_class = ACTExtrasConfig
    name = "act_extras"

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        # Modules are changed in place, so their initial weights are those of plain ACT with this seed.
        if config.n_registers:
            self.model.encoder.__class__, self.model.decoder.__class__ = RegisterEncoder, RegisterDecoder
            self.model.encoder.registers = torch.nn.Embedding(config.n_registers, config.dim_model)
        if config.hide_joints:
            joints = self.model.encoder_robot_state_input_proj
            joints.__class__, joints.share = HidingLinear, config.hide_joints
            joints.hidden = torch.nn.Parameter(torch.zeros(config.dim_model))
        if config.direct_maps:
            is_map = [NAMES.get(name := key.removeprefix(PREFIX), name) in MAPS for key in config.image_features]
            if not any(is_map):
                raise ValueError("direct_maps needs a height map among the inputs")
            width = self.model.encoder_img_feat_input_proj.in_channels  # the ResNet's channels, projected after
            self.model.backbone = MapBackbone(self.model.backbone, is_map, width)
            self.model.register_forward_pre_hook(lambda model, inputs: setattr(model.backbone, "count", 0))
