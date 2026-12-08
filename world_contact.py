"""Static contact geometry shared by the joystick hard stops and the sand bed."""

from itertools import product

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull


COLLISION_SCOPE = "/Environment/collisions"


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


class WorldColliders:
    def __init__(self, stage):
        surfaces = []
        scope = stage.GetPrimAtPath(COLLISION_SCOPE)
        if scope:
            cache = UsdGeom.XformCache()
            for prim in Usd.PrimRange(scope):
                if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
                    continue
                collision = UsdPhysics.CollisionAPI(prim)
                if collision and not collision.GetCollisionEnabledAttr().Get():
                    continue
                matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
                surfaces.append(_triangles(prim) @ matrix[:3, :3] + matrix[3, :3])
        triangles = np.concatenate(surfaces) if surfaces else np.empty((0, 3, 3))
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 1e-12
        self.triangles = triangles[valid]
        self.normals = normals[valid] / lengths[valid, None]
        edges = np.roll(self.triangles, -1, axis=1) - self.triangles
        self.outward = np.cross(edges, self.normals[:, None, :])
        self.outward /= np.linalg.norm(self.outward, axis=2, keepdims=True)
        self.lo = self.triangles.min(axis=1)
        self.hi = self.triangles.max(axis=1)

    def hits(self, before, after, bow):
        if not len(self.triangles):
            return False
        lo = np.minimum(before.min(axis=0), after.min(axis=0)) - bow
        hi = np.maximum(before.max(axis=0), after.max(axis=0)) + bow
        candidates = np.flatnonzero(((self.lo <= hi) & (self.hi >= lo)).all(axis=1))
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
        for triangle, lo, hi in zip(self.triangles, self.lo, self.hi):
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
