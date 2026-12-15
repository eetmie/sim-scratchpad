"""Straighten the scanned room in demo_env.usd, which leaned 2.3 degrees, and raise it to the machine's tracks.

    uv run --no-sync python tools/level_room.py           # once; refuses a room that is already level

``UP`` is the scan's up direction in the old stage, the mean of plane fits to the carpet, the machine's platform,
the top of the wooden frame, and the vertical surfaces; they agree within 0.3 degrees. The room turns about the middle
of the sand and then rises by ``LIFT``, which leaves 5 mm between the green platform and the tracks: the real machine
stood flat on the platform, and the model has no track pieces. The machine does not move.

``irRoomRegistration`` matched the scan to recorded IR images, seen from a machine that was assumed to stand level.
The pit's corners now lie 15 to 50 pixels from there (1 to 14 without the lift). assets/sand/sand_pit_fit.json keeps the old transform.
"""

import json
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdShade
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scene_sand

UP = np.array((0.0364, 0.0184, 1.0))
PIVOT = np.array((*scene_sand.PIT_CENTER, -0.0408864))
TRACKS, PLATFORM, GAP = 0.0012, -0.0330, 0.005  # underside of the machine, top of the levelled platform, between [m]
LIFT = TRACKS - GAP - PLATFORM
SCAN = "/Environment/_dgs_40k_1m_sh3"
FIT = ROOT / "assets/sand/sand_pit_fit.json"


def main():
    fit = json.loads(FIT.read_text())
    if "levelled" in fit:
        raise SystemExit("The room is level already")
    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"))
    turn = Rotation.align_vectors([(0, 0, 1)], [UP / np.linalg.norm(UP)])[0].as_matrix()
    level = np.eye(4)  # row vectors, as USD multiplies them
    level[:3, :3] = turn.T
    level[3, :3] = PIVOT - PIVOT @ turn.T + (0, 0, LIFT)

    op = UsdGeom.Xformable(stage.GetPrimAtPath(SCAN)).GetOrderedXformOps()[0]
    before = np.asarray(op.Get())
    after = before @ level
    op.Set(Gf.Matrix4d(after.tolist()))
    texture = UsdShade.Shader.Get(stage, f"{scene_sand.PIT_PATH}/Material/ColorTexture").GetInput("file").Get().path
    scope = UsdGeom.Imageable(stage.GetPrimAtPath(scene_sand.COLLISION_SCOPE)).GetVisibilityAttr()
    shown = scope.Get()
    scene_sand.build(stage, texture)
    scope.Set(shown)
    # The truck's box was already upright; it only follows the room. robot_base and slide, the platform under the
    # machine, stay: the scan now meets them within 5 mm.
    move = stage.GetPrimAtPath(f"{scene_sand.COLLISION_SCOPE}/truck").GetAttribute("xformOp:translate")
    place = np.append(np.asarray(move.Get(), dtype=float), 1) @ level
    move.Set(type(move.Get())(*place[:3]))
    container = stage.GetPrimAtPath("/World/container").GetAttribute("xformOp:translate")
    x, y, z = container.Get()
    old_floor = np.asarray(fit["outside_support"]["floor_plane"])
    container.Set(type(container.Get())(x, y, z + scene_sand.ROOM_FLOOR_PLANE[2] - float(old_floor @ (x, y, 1))))
    stage.GetRootLayer().Save()

    fit["levelled"] = {
        "up_in_old_stage": UP.tolist(), "pivot_m": PIVOT.tolist(), "lift_m": LIFT, "tilt_degrees": float(np.degrees(np.arccos(1 / np.linalg.norm(UP)))),
        "old_retained_to_world": fit["retained_to_world"], "old_rim_plane": fit["rim_plane"],
        "old_floor_plane": fit["outside_support"]["floor_plane"],
    }
    fit["retained_to_world"] = after.tolist()
    fit["rim_plane"] = scene_sand.RIM_PLANE.tolist()
    fit["outside_support"]["floor_plane"] = scene_sand.ROOM_FLOOR_PLANE.tolist()
    FIT.write_text(json.dumps(fit, indent=2) + "\n")
    print(f"Room turned by {fit['levelled']['tilt_degrees']:.2f} degrees")


if __name__ == "__main__":
    main()
