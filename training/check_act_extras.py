"""Checks of the ACT options in modeling_act_extras.py; prints what it checks and stops at the first failure.

    .venv/bin/python check_act_extras.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from configuration_act_extras import ACTExtrasConfig  # noqa: E402
from inputs import (  # noqa: E402
    LANES, OFFSETS, PREFIX, SIZES, STRIP, STRIP_SIZE, VARIANTS, policy_image, strip, teeth)
from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from modeling_act_extras import ACTExtrasPolicy, MapPatches  # noqa: E402

FRAMES = HERE.parent / "logs/frames/sand-mpm-2026-12-24"
MAP_RUN = HERE.parent / "logs/act/cabin_current/checkpoints/last/pretrained_model_ema"  # its saved preprocessor
IMAGENET = torch.tensor((0.485, 0.456, 0.406))[:, None, None], torch.tensor((0.229, 0.224, 0.225))[:, None, None]


def real_maps(count=8):
    described = json.loads((FRAMES / "frames.json").read_text())["images"]["heightmap"]
    maps = np.memmap(FRAMES / described["file"], np.uint8, "r", shape=tuple(described["shape"]))
    return [np.asarray(maps[frame]) for frame in np.linspace(len(maps) * 0.9, len(maps) - 1, count).astype(int)]


def normalised(grey):
    image = torch.from_numpy(policy_image("heightmap", grey)).float()[None] / 255
    return (image - IMAGENET[0]) / IMAGENET[1]


def check_map_decoding():
    patches = MapPatches(16)
    for grey in real_maps():
        cells = patches.cells(normalised(grey))[0]
        known = grey > 0
        assert torch.equal(cells[1].bool(), torch.from_numpy(known)), "known cells"
        height = (grey.astype(float) - 128) / 112
        expected = (height - height[known].mean()) * known * MapPatches.SCALE
        assert np.abs(cells[0].numpy() - expected).max() < 1e-4, "relative heights"
        raised = np.where(known, grey.astype(int) + 9, 0).clip(0, 255).astype(np.uint8)
        if raised[known].max() < 255:  # no cell saturated: the same map, all of it higher
            assert torch.allclose(patches(normalised(raised)), patches(normalised(grey)), atol=1e-5), "absolute height"
    print(f"map decoding: known cells and relative heights exact, absolute height ignored ({len(real_maps())} maps)")


def check_saved_preprocessor():
    if not MAP_RUN.exists():
        print(f"saved preprocessor: NOT CHECKED, no trained map model in {MAP_RUN}")
        return
    from policy_server import Policy

    policy = Policy(MAP_RUN)
    for grey in real_maps(3):
        images = {"cabin": np.zeros(SIZES["cabin"], np.uint8), "heightmap": grey}
        batch = policy.batch(images, np.zeros(4, np.float32))
        mine = normalised(grey)
        assert torch.allclose(batch[PREFIX + "heightmap"].float().cpu(), mine, atol=1e-5), "preprocessor normalises otherwise"
    print("saved preprocessor: the map arrives with ImageNet statistics, as MapPatches assumes")


def config(variant, **options):
    features = {PREFIX + name: PolicyFeature(FeatureType.VISUAL, (3, *SIZES[name]))
                for name in VARIANTS[variant] if name != "strip"}
    if "strip" in VARIANTS[variant]:
        features[STRIP] = PolicyFeature(FeatureType.ENV, (STRIP_SIZE,))
    features["observation.state"] = PolicyFeature(FeatureType.STATE, (3,))
    return ACTExtrasConfig(input_features=features, output_features={"action": PolicyFeature(FeatureType.ACTION, (4,))},
                           device="cpu", pretrained_backbone_weights=None, **options)


def batch_for(cfg, size=2):
    torch.manual_seed(1)
    batch = {key: torch.randn(size, *feature.shape) for key, feature in cfg.input_features.items()}
    for grey, row in zip(real_maps(size), range(size)):
        if PREFIX + "heightmap" in batch:
            batch[PREFIX + "heightmap"][row] = normalised(grey)[0]
    batch["action"] = torch.randn(size, cfg.chunk_size, 4)
    batch["action_is_pad"] = torch.zeros(size, cfg.chunk_size, dtype=torch.bool)
    return batch


def check_policy():
    cfg = config("cabin_arm_current", direct_maps=True)
    torch.manual_seed(0)
    policy = ACTExtrasPolicy(cfg)
    resnet_calls = []
    policy.model.backbone.backbone.register_forward_hook(lambda module, inputs, output: resnet_calls.append(1))
    batch = batch_for(cfg)
    loss, _ = policy.forward(dict(batch))
    loss.backward()
    assert len(resnet_calls) == 2, f"the ResNet ran {len(resnet_calls)} times for two cameras"
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.model.backbone.maps.parameters()), "grad"
    policy.eval()
    with torch.no_grad():
        chunk = policy.predict_action_chunk(dict(batch))
        assert torch.allclose(policy.predict_action_chunk(dict(batch)), chunk), "the map counter drifts between calls"
        alone = torch.cat([policy.predict_action_chunk({k: v[i:i + 1] for k, v in batch.items()}) for i in range(2)])
        assert torch.allclose(alone, chunk, atol=1e-5), "samples of a batch influence each other"
        other = dict(batch, **{PREFIX + "heightmap": batch[PREFIX + "heightmap"].flip(0)})
        assert not torch.allclose(policy.predict_action_chunk(other), chunk), "the map has no effect"
    with tempfile.TemporaryDirectory() as folder:
        policy.save_pretrained(folder)
        loaded = ACTExtrasPolicy.from_pretrained(folder).eval()
        with torch.no_grad():
            assert torch.allclose(loaded.predict_action_chunk(dict(batch)), chunk, atol=1e-6), "save and load"
    print("policy: the ResNet sees only the cameras, the map layers learn, the map matters, save and load agree")


def check_off_is_plain():
    from lerobot.policies.act.modeling_act import ACTPolicy

    cfg = config("cabin_current")
    torch.manual_seed(0)
    plain = ACTPolicy(cfg).eval()
    torch.manual_seed(0)
    extras = ACTExtrasPolicy(cfg).eval()
    batch = batch_for(cfg)
    with torch.no_grad():
        assert torch.equal(plain.predict_action_chunk(dict(batch)), extras.predict_action_chunk(dict(batch)))
    print("options off: identical to plain ACT")


def check_strip():
    joints = np.array((40.0, -20.0, 80.0, -30.0))
    reach, height = teeth(joints)
    grey, ground = np.zeros((64, 64), np.uint8), 128 + round((height + 0.05) * 112 / 0.12)
    grey[:] = ground  # flat sand 5 cm over the teeth
    row = int((0.9 - (reach + OFFSETS[3])) / 0.0125)
    grey[row - 3:row + 3, LANES[2]] = 0  # nothing known there in the right lane
    over, known = strip(grey, joints)[:-2].reshape(2, len(LANES), len(OFFSETS))
    assert not known[2, 3] and over[2, 3] == 0 and known[:2].all() and known[2, 6:].all()
    assert np.abs(over[known > 0] - 0.5).max() < 0.01, "5 cm over the teeth is 0.5"
    assert np.allclose(strip(grey, joints, 0.01)[:-2].reshape(2, 3, -1)[0][known > 0], over[known > 0] + 0.1)
    cfg = config("cabin_arm_strip", strip_head=True, hide_joints=0.5)
    torch.manual_seed(0)
    policy, batch = ACTExtrasPolicy(cfg), batch_for(cfg, 8)
    plain = ACTExtrasPolicy(config("cabin_arm_strip"))
    plain.load_state_dict({k.replace("action_head.head", "action_head"): v for k, v in policy.state_dict().items()
                           if "action_head.read" not in k and "action_head.join" not in k and "hidden" not in k})
    with torch.no_grad():
        chunks = [p.eval().predict_action_chunk(dict(batch)) for p in (plain, policy)]
        assert torch.equal(*chunks), "the added part is not zero at first"
    policy.train()
    policy.forward(dict(batch))[0].backward()
    hidden = policy.model.encoder_robot_state_input_proj.hide[:, 0]
    assert 0 < hidden.sum() < 8 and not policy.model.action_head.strip[hidden].any(), "hidden joints, strip left"
    assert torch.equal(policy.model.action_head.strip[~hidden], batch[STRIP][~hidden])
    assert policy.model.action_head.join[-1].weight.grad.abs().sum() > 0
    print("strip: heights over the teeth right, the head starts as plain ACT, learns, and hides it with the joints")


if __name__ == "__main__":
    check_strip()
    check_map_decoding()
    check_saved_preprocessor()
    check_policy()
    check_off_is_plain()
