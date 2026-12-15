"""Static contact geometry shared by the joystick hard stops and the sand bed."""

from itertools import product

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull


COLLISION_SCOPE = "/Environment/collisions"
# Objects on the floor that the arm and the sand collide with. Unlike the scope they may move between episodes,
# so the sand reads their pose at every reset.
OBJECTS = ("/World/container",)
BLOCK = 64  # triangles per box in the first collision check


def _triangles(prim):
    if prim.IsA(UsdGeom.Cube):
        half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        corners = np.array(list(product((-half, half), repeat=3)))
        return corners[ConvexHull(corners).simplices]
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    triangles = []
    start = 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = indices[start:start + count]
        triangles.extend((face[0], a, b) for a, b in zip(face[1:-1], face[2:]))
        start += count
    return points[triangles]


def _triangle_hits_hull(triangle, planes, padding, section_point, outward, border):
    """Test a triangle against the link's cross-section in the triangle plane."""
    distances = triangle @ planes[:, :3].T + planes[:, 3] - padding
    if (distances > 0).all(axis=0).any():
        return False
    # The section can fit entirely inside a large face of the room collider.
    if (section_point @ outward.T <= border).all():
        return True
    # Otherwise overlap requires a triangle edge to enter the convex volume.
    # Intersect each edge's [0, 1] parameter interval with all hull half-spaces.
    slopes = np.roll(distances, -1, axis=0) - distances
    bounds = np.divide(-distances, slopes, out=np.zeros_like(slopes), where=slopes != 0)
    enter = np.max(bounds, axis=1, where=slopes < 0, initial=0.)
    leave = np.min(bounds, axis=1, where=slopes > 0, initial=1.)
    parallel_outside = ((slopes == 0) & (distances > 0)).any(axis=1)
    return ((enter <= leave) & ~parallel_outside).any()


def _world_triangles(stage, paths):
    """World-space triangles of the enabled meshes and cubes under ``paths``."""
    surfaces = []
    cache = UsdGeom.XformCache()
    for path in paths:
        root = stage.GetPrimAtPath(path)
        if not root:
            continue
        for prim in Usd.PrimRange(root):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
                continue
            collision = UsdPhysics.CollisionAPI(prim)
            if collision and not collision.GetCollisionEnabledAttr().Get():
                continue
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            surfaces.append(_triangles(prim) @ matrix[:3, :3] + matrix[3, :3])
    return np.concatenate(surfaces) if surfaces else np.empty((0, 3, 3))


def object_stamp(stage, x, y, *, sample=0.002):
    """Per-cell top of the objects' near-horizontal faces [m] on the soil grid ``x``, ``y``; NaN where there is none.

    This is ``Soil.restamp``'s input. The highest such face in a cell is the rim over a wall and the inner
    floor inside, so an open container stays open and holds what falls in. Faces are sampled every ``sample``
    metres, so a wall thinner than a cell still marks the cells it crosses.
    """
    stamp = np.full(x.shape, np.nan, np.float32)
    triangles = _world_triangles(stage, OBJECTS)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    flat = np.abs(normals[:, 2]) > 0.2 * np.linalg.norm(normals, axis=1)  # winding varies, and the max needs none
    cell = x[0, 1] - x[0, 0]
    x0, y0 = x[0, 0] - cell / 2, y[0, 0] - cell / 2
    for a, b, c in triangles[flat]:
        n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / sample)) + 1
        u, v = np.mgrid[:n + 1, :n + 1].reshape(2, -1) / n
        keep = u + v <= 1
        points = a + np.outer(u[keep], b - a) + np.outer(v[keep], c - a)
        ix = np.floor((points[:, 0] - x0) / cell).astype(int)
        iy = np.floor((points[:, 1] - y0) / cell).astype(int)
        inside = (ix >= 0) & (ix < x.shape[1]) & (iy >= 0) & (iy < x.shape[0])
        np.fmax.at(stamp, (iy[inside], ix[inside]), points[inside, 2].astype(np.float32))
    return stamp


class WorldColliders:
    def __init__(self, stage):
        # shortcut: object poses are read once; a robot run that moves the container needs a new WorldColliders.
        self.ground = _world_triangles(stage, (COLLISION_SCOPE,))  # fixed surfaces raised into the soil's floor
        objects = _world_triangles(stage, OBJECTS)
        # The machine rocks on its tracks when the bucket presses down, so an object's floor gives a little rather
        # than stopping the arm: only its walls stop it, and the room floor under the object still does.
        upright = np.cross(objects[:, 1] - objects[:, 0], objects[:, 2] - objects[:, 0])
        flat = np.abs(upright[:, 2]) > 0.7 * np.linalg.norm(upright, axis=1)
        triangles = np.concatenate((self.ground, objects[~flat]))
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        valid = np.flatnonzero(lengths > 1e-12)
        # Neighbours in space share a block, so a link far from the container skips its 11,000 triangles at once.
        cell = np.floor(triangles[valid].mean(axis=1) / 0.05)
        valid = valid[np.lexsort(cell.T)]
        self.triangles = triangles[valid]
        self.normals = normals[valid] / lengths[valid, None]
        edges = np.roll(self.triangles, -1, axis=1) - self.triangles
        self.outward = np.cross(edges, self.normals[:, None, :])
        self.outward /= np.linalg.norm(self.outward, axis=2, keepdims=True)
        self.lo = self.triangles.min(axis=1)
        self.hi = self.triangles.max(axis=1)
        starts = np.arange(0, len(valid), BLOCK)
        if len(starts):
            self.block_lo = np.minimum.reduceat(self.lo, starts)
            self.block_hi = np.maximum.reduceat(self.hi, starts)
            # the last block repeats its final triangle
            self.members = np.minimum(starts[:, None] + np.arange(BLOCK), len(valid) - 1)

    def hits(self, before, after, bow):
        if not len(self.triangles):
            return False
        lo = np.minimum(before.min(axis=0), after.min(axis=0)) - bow
        hi = np.maximum(before.max(axis=0), after.max(axis=0)) + bow
        blocks = ((self.block_lo <= hi) & (self.block_hi >= lo)).all(axis=1)
        if not blocks.any():
            return False
        candidates = self.members[blocks].ravel()
        candidates = candidates[((self.lo[candidates] <= hi) & (self.hi[candidates] >= lo)).all(axis=1)]
        if not len(candidates):
            return False
        triangles = self.triangles[candidates]
        normals = self.normals[candidates]
        offsets = (triangles[:, 0] * normals).sum(axis=1)
        start = before @ normals.T - offsets
        end = after @ normals.T - offsets
        # A joint arc bows away from its chord. Monotonic vertex motion along a
        # face normal needs no padding past its endpoints, so a tool can back out.
        pad = np.maximum(bow - 0.25 * np.abs(end - start), 0.0)
        # A link already flush with a face may slide along it or move away.
        crosses = (np.minimum(start, end) < pad - 1e-10).any(axis=0) & (np.maximum(start, end) > 1e-10 - pad).any(axis=0)
        if not crosses.any():
            return False
        swept = planes = None
        for i in np.flatnonzero(crosses):
            triangle = triangles[i]
            outward = self.outward[candidates[i]]
            border = (triangle * outward).sum(axis=1)
            # Reject links alongside the triangle even if they cross its infinite plane.
            if (np.minimum((before @ outward.T).min(axis=0), (after @ outward.T).min(axis=0)) > border + bow).any():
                continue
            a, b = start[:, i], end[:, i]
            through = (a * b <= 0) & (a != b)
            if through.any():
                t = a[through] / (a[through] - b[through])
                hit = before[through] + (after[through] - before[through]) * t[:, None]
                if (hit @ outward.T <= border).all(axis=1).any():
                    return True
            if planes is None:
                swept = np.vstack((before, after))
                planes = ConvexHull(swept).equations
            # A chord between the two extremal vertices provides one point of
            # the cross-section, including contact within the arc padding.
            dist = np.concatenate((a, b))
            low, high = dist.argmin(), dist.argmax()
            span = dist[high] - dist[low]
            fraction = np.clip(-dist[low] / span, 0, 1) if span else 0
            point = swept[low] + fraction * (swept[high] - swept[low])
            point -= normals[i] * (dist[low] + fraction * span)
            if _triangle_hits_hull(triangle, planes, bow, point, outward, border):
                return True
        return False

    def raise_ground(self, x, y, ground):
        """Rasterize the upper surface into the soil's existing support height field."""
        for triangle in self.ground:
            lo, hi = triangle.min(axis=0), triangle.max(axis=0)
            a, b, c = triangle
            u, v = b - a, c - a
            det = u[0] * v[1] - u[1] * v[0]
            if abs(det) < 1e-12:
                continue
            ix = slice(x[0].searchsorted(lo[0]), x[0].searchsorted(hi[0], side="right"))
            iy = slice(y[:, 0].searchsorted(lo[1]), y[:, 0].searchsorted(hi[1], side="right"))
            dx, dy = x[iy, ix] - a[0], y[iy, ix] - a[1]
            f = (dx * v[1] - dy * v[0]) / det
            g = (u[0] * dy - u[1] * dx) / det
            inside = (f >= -1e-9) & (g >= -1e-9) & (f + g <= 1 + 1e-9)
            region = ground[iy, ix]
            np.maximum(region, a[2] + f * u[2] + g * v[2], out=region, where=inside)
