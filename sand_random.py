"""Sand settings in one editable file: soil parameters, a starting terrain made of shapes, and random ranges.

A terrain is a plain dict, so a hand-written one, a random draw and a logged episode share one format::

    {"level": -0.01,                 # mean surface relative to the rim [m]
     "tilt": [0.0, 0.03],            # rise over run along pit-local x and y
     "roughness": 0.002, "roughness_scale": 0.05, "seed": 0,   # smooth unevenness: RMS [m], bump size [m]
     "shapes": [{"type": "hill", "x": 0.05, "y": -0.1, "height": 0.04, "radius": 0.06},
                {"type": "hole", "x": -0.1, "y": 0.1, "height": 0.05, "radius": 0.09,
                 "elongation": 2.5, "heading_deg": 30, "flat": 0.4}]}

Shape positions are metres from the pit centre in pit-local axes (x away from the machine). Real dry
sand lies in flat faces that meet in sharp creases, so a shape is a cone: ``radius`` is where its
straight side meets the surroundings, ``elongation`` stretches it along ``heading_deg``, and ``flat``
is the share of the radius taken by a level top or bottom (0 is a point). Sides steeper than the
soil's angle of repose slide down to it when the episode starts.
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/sand.json"
# How strongly sand on the bucket loads each joint; 2 feels like half the stall torque on that joint.
LOAD_GAINS = ("load_slew", "load_boom", "load_arm", "load_bucket")
# Solver settings that can change between episodes without rebuilding its grid or particle pool.
SOIL_PARAMETERS = ("friction", "cohesion", "repose", "settle_seconds", "settle_speed", "bulk_density",
                   "cut_resistance", "min_soil_speed", *LOAD_GAINS)
TERRAIN_RANGES = ("level", "roughness", "roughness_scale", "tilt", "hills", "hill_height", "hill_radius",
                  "holes", "hole_depth", "hole_radius", "elongation", "flat", "heaps", "heap_height", "heap_radius")
TERRAIN_SETTINGS = ("level", "tilt", "roughness", "roughness_scale", "seed", "shapes")
SHAPE_SETTINGS = ("type", "x", "y", "height", "radius", "elongation", "heading_deg", "flat")


def load_config(path=None, backend="pbd"):
    """Read ``soil``, ``terrain`` and ``randomize``; a custom file only needs the parts it changes.

    ``backends`` in the default file holds what a soil solver needs different, such as its load on the arm.
    """
    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    own = config.pop("backends", {}).get(backend, {})
    config["soil"].update(own.get("soil", {}))
    for group, values in own.get("randomize", {}).items():
        config["randomize"][group].update(values)
    if path is not None:
        custom = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = sorted(set(custom) - {"soil", "terrain", "randomize"})
        if unknown:
            raise ValueError(f"Unknown sand setting {unknown}")
        config["soil"].update(custom.get("soil", {}))
        config["terrain"] = custom.get("terrain", config.get("terrain"))
        for group, values in custom.get("randomize", {}).items():
            config["randomize"][group] = values
    ranges = config.get("randomize", {})
    terrain = config.get("terrain") or {}
    for label, names, allowed in (("soil", config["soil"], SOIL_PARAMETERS),
                                  ("terrain", terrain, TERRAIN_SETTINGS),
                                  ("randomize", ranges, ("soil", "terrain")),
                                  ("randomize.soil", ranges.get("soil", {}), SOIL_PARAMETERS),
                                  ("randomize.terrain", ranges.get("terrain", {}), TERRAIN_RANGES),
                                  *(("terrain shape", shape, SHAPE_SETTINGS) for shape in terrain.get("shapes", ()))):
        unknown = sorted(set(names) - set(allowed))
        if unknown:
            raise ValueError(f"Unknown {label} setting {unknown}; expected some of {list(allowed)}")
    for group in ranges.values():
        for name, (low, high) in group.items():
            if not (np.isfinite((low, high)).all() and low <= high):
                raise ValueError(f"Range {name} must be [low, high] with low <= high")
    return config


def random_soil(rng, ranges):
    """Draw each listed soil parameter uniformly from its [low, high] range."""
    return {name: float(rng.uniform(*ranges[name])) for name in sorted(ranges)}


def random_terrain(rng, half, ranges):
    """Draw a terrain dict for a pit with half-size ``half`` [m]; unlisted ranges stay flat."""
    def draw(name, default=(0, 0)):
        return float(rng.uniform(*ranges.get(name, default)))

    heading = rng.uniform(0, 2 * np.pi)
    tilt = draw("tilt")
    shapes = []
    for kind in ("hill", "hole"):
        low, high = ranges.get(f"{kind}s", (0, 0))
        for _ in range(int(rng.integers(low, high + 1))):
            x, y = rng.uniform(-np.asarray(half), half)
            shapes.append({"type": kind, "x": float(x), "y": float(y),
                           "height": draw("hill_height" if kind == "hill" else "hole_depth"),
                           "radius": draw(f"{kind}_radius", (0.05, 0.05)), "elongation": draw("elongation", (1, 1)),
                           "heading_deg": float(rng.uniform(0, 180)), "flat": draw("flat")})
    terrain = {"level": draw("level"), "tilt": [tilt * np.cos(heading), tilt * np.sin(heading)],
               "roughness": draw("roughness"), "roughness_scale": draw("roughness_scale", (0.05, 0.05)),
               "seed": int(rng.integers(2**31)), "shapes": shapes}
    # A heap is one tall dumped pile, well above the rim, near the middle so it has to be dug from the top down.
    for _ in range(int(rng.integers(ranges["heaps"][0], ranges["heaps"][1] + 1) if "heaps" in ranges else 0)):
        x, y = rng.uniform(-np.asarray(half) / 2, np.asarray(half) / 2)
        shapes.append({"type": "hill", "x": float(x), "y": float(y), "height": draw("heap_height"),
                       "radius": draw("heap_radius", (0.2, 0.2)), "elongation": float(rng.uniform(1, 1.5)),
                       "heading_deg": float(rng.uniform(0, 180)), "flat": float(rng.uniform(0, 0.3))})
    return terrain


def terrain_surface(terrain, xy, half, depth, cell):
    """Surface height relative to the rim [m] at pit-local grid points ``xy`` (rows, columns, 2).

    Sand stays at least 5 mm above the pit bottom, and anything above the rim fades out over the
    last 3 cm before the walls so the start does not spill. The solver then relaxes faces steeper
    than its angle of repose.
    """
    surface = np.full(xy.shape[:-1], float(terrain.get("level", 0)))
    surface += xy @ np.asarray(terrain.get("tilt", (0, 0)), dtype=float)
    if terrain.get("roughness"):
        noise = np.random.default_rng(terrain.get("seed", 0)).standard_normal(surface.shape)
        noise = gaussian_filter(noise, terrain.get("roughness_scale", 0.05) / cell)
        surface += terrain["roughness"] * noise / max(noise.std(), 1e-12)
    for shape in terrain.get("shapes", ()):
        if shape["type"] not in ("hill", "hole"):
            raise ValueError(f"Terrain shape type must be hill or hole, not {shape['type']!r}")
        heading = np.deg2rad(shape.get("heading_deg", 0))
        offset = xy - (shape.get("x", 0), shape.get("y", 0))
        along = (offset @ (np.cos(heading), np.sin(heading))) / (shape["radius"] * shape.get("elongation", 1))
        across = (offset @ (-np.sin(heading), np.cos(heading))) / shape["radius"]
        side = (1 - np.hypot(along, across)) / (1 - min(shape.get("flat", 0), 0.95))
        bump = shape["height"] * np.clip(side, 0, 1)
        surface += bump if shape["type"] == "hill" else -bump
    wall = np.clip((np.asarray(half) - np.abs(xy)).min(axis=-1) / 0.03, 0, 1)
    surface = np.where(surface > 0, surface * wall * wall * (3 - 2 * wall), surface)
    return np.maximum(surface, -depth + 0.005)
