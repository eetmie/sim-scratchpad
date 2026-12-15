"""Kinematic hard stops for the measured sand basin and authored world colliders."""

import numpy as np
from pxr import UsdGeom
from scipy.spatial import ConvexHull

from scene_sand import DEPTH, OVERLAP, PIT_SIZE, RIM_WIDTH, local_xy, rim_height
from world_contact import WorldColliders

_INNER = PIT_SIZE / 2 + OVERLAP
_OUTER = _INNER + RIM_WIDTH


def _hits_basin(before, after, edges, bow):
    """Test the swept link hull in pit XY, with Z measured from the sloping rim."""
    # Curvature error vanishes at both endpoints. A coordinate moving at least
    # 4 * bow is monotonic, so a tool touching the floor can lift away immediately.
    pad = 1e-7 + np.maximum(bow - 0.25 * np.abs(after - before), 0.0)
    lo = np.minimum(before, after) - pad
    below = lo[:, 2] <= 0
    if not below.any():
        return False
    hi = np.maximum(before[:, :2], after[:, :2]) + pad[:, :2]
    # Clip the hull at the open top. A boom can cross a wall between two vertices.
    a, b = edges[below[edges[:, 0]] != below[edges[:, 1]]].T
    t = (lo[a, 2] / (lo[a, 2] - lo[b, 2]))[:, None]
    low = np.vstack((lo[below, :2], lo[a, :2] + t * (lo[b, :2] - lo[a, :2])))
    high = np.vstack((hi[below], hi[a] + t * (hi[b] - hi[a])))
    left, right = low.min(axis=0), high.max(axis=0)
    if np.any((left > _OUTER) | (right < -_OUTER)):
        return False
    if np.all((left > -_INNER) & (right < _INNER)):
        return lo[:, 2].min() <= -DEPTH
    if np.any(np.all((low <= _OUTER) & (high >= -_OUTER), axis=1)):
        return True
    # A diagonal link can clear an exterior corner even when its XY bounds overlap.
    footprint = np.vstack((low, high, np.c_[low[:, 0], high[:, 1]], np.c_[high[:, 0], low[:, 1]]))
    planes = ConvexHull(footprint).equations
    return np.all(planes[:, 2] <= np.abs(planes[:, :2]) @ _OUTER)


class BasinContact:
    def __init__(self, rig):
        self.rig = rig
        self.fk = rig.world_transforms
        self.recent = []  # the last poses' points: a tick starts where the previous one ended
        self.obstacles = WorldColliders(rig.stage)
        cache = UsdGeom.XformCache()
        self.links = {}
        for name in ("lift_boom", "tilt_boom", "tool_body", "bucket"):
            path = f"{rig.root}/{name}"
            mesh = UsdGeom.Mesh.Get(rig.stage, f"{path}/colliders/Mesh")
            to_body = np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim())) @ np.linalg.inv(
                np.asarray(cache.GetLocalToWorldTransform(rig.stage.GetPrimAtPath(path)))
            )
            points = np.asarray(mesh.GetPointsAttr().Get()) @ to_body[:3, :3] + to_body[3, :3]
            hull = ConvexHull(points)
            vertices, faces = np.unique(hull.simplices.ravel(), return_inverse=True)
            faces = faces.reshape(-1, 3)
            edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
            self.links[path] = points[vertices], np.unique(np.sort(edges, axis=1), axis=0)

    def _points(self, position):
        base = getattr(self.rig, "base", None)  # replaced when the machine itself moves
        for known, at, points in self.recent:
            if at is base and np.array_equal(known, position):
                return points
        points = self._transform(position)
        self.recent = [(np.array(position), base, points), *self.recent[:3]]
        return points

    def _transform(self, position):
        world = self.fk(position)
        result = {}
        for path, (points, _) in self.links.items():
            matrix = world[path]
            xyz = points @ matrix[:3, :3].T + matrix[:3, 3]
            xy = xyz[:, :2]
            result[path] = xyz, np.column_stack((local_xy(xy), xyz[:, 2] - rim_height(xy)))
        return result

    def limit(self, position, target):
        if np.array_equal(position, target):
            return target
        start = self._points(position)

        def clear(candidate):
            end = self._points(candidate)
            # The chain including teeth is <1 m. Bound the arc away from its
            # chord by reach * (sum of joint rotations)^2 / 8, allowing for rim slope.
            bow = 1.01 * np.sum(np.abs(candidate - position)) ** 2 / 8
            for path, (_, edges) in self.links.items():
                world_start, basin_start = start[path]
                world_end, basin_end = end[path]
                if _hits_basin(basin_start, basin_end, edges, bow) or self.obstacles.hits(world_start, world_end, bow):
                    return False
            return True

        if clear(target):
            return target
        accepted = position.copy()
        axes = np.flatnonzero(target != position)
        if len(axes) > 1:
            # Allow independent slew or lift along a wall while another valve pushes into it.
            for axis in axes:
                candidate = accepted.copy()
                candidate[axis] = target[axis]
                if clear(candidate):
                    accepted = candidate
        # Approach contact to within 1/16 of this tick's remaining travel.
        blocked = target
        for _ in range(4):
            middle = (accepted + blocked) / 2
            if clear(middle):
                accepted = middle
            else:
                blocked = middle
        return accepted
