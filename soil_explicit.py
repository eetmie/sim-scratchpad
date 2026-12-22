"""Sand as explicit MPM with frictional grains, behind the same interface as ``soil_mpm.MpmSoil``.

Every particle carries its elastic strain and yields by Mohr-Coulomb, so heaps form at the friction angle by
themselves, and small steps make the bucket push them directly. After ``soil2d`` in Isaac-hydraulic-actuator
(quadratic MLS-MPM/APIC, Hencky strain), in 3D, with three additions it needed here:

- Steel is thinner than a grid cell, so sand would feel the sand behind it. A particle ignores nodes on the far side.
- Strain drifts away from the real packing, and sand slowly shrank. The grid's density is fed back as pressure.
- Sand far from the bucket sleeps, and acts as a fixed wall on the sand that moves.
"""

import math
from types import SimpleNamespace

import numpy as np
import warp as wp

from mpm_skin import in_bucket, spline_above
from soil import HALF_WIDTH, PROFILE
from soil_mpm import STILL_POSE, MpmSoil, record

wp.set_module_options({"enable_backward": False})

DX = 0.012  # grid cell [m]
SPACING = DX / 2  # particle spacing [m]
DT = 0.0008  # largest substep [s]; elastic waves cross a third of a cell in it
YOUNG, POISSON = 3.0e4, 0.2  # soft for sand, to allow that step; a full pit sinks by about 1 mm under its weight
COHESION = 37.0  # [Pa] slightly damp sand; lets the load heap over the rim as the real one does
STEEL = 0.004  # half thickness of the bucket's steel to the sand, all of it outside the traced cavity [m]
STEEL_FRICTION = 0.8  # with 0.4 the bucket was empty 0.7 s before the real one in the same pour
NEAR = 3.0  # cells from the steel within which sides matter
SQUEEZE_TIME = 0.004  # [s] in which too densely packed sand builds up its pressure
SLACK = 1.05  # packing, against that of the fill, above which sand counts as too dense
LOOSEST = 1.5  # largest volume gain (log) that sand must close up again before it carries
THIN = 0.35  # packing below which sand carries nothing
SLEEP_SPEED = 0.03  # [m/s] sand slower than this lets its column sleep
WAKE_REACH = 0.11  # [m] from the middle of the bucket within which sand is awake
CEILING = 0.5  # [m] of grid above the pit's floor


@wp.struct
class Params:
    dx: float
    inv: float
    dt: float
    substeps: float
    mass: float
    volume: float
    mu: float
    lam: float
    sine: float
    pull: float  # tension at which cohesion gives [Pa]
    low: wp.vec3
    n: wp.vec3i
    base_cell: float
    base_origin: float
    box: int
    squeeze: float


@wp.func
def weights(f: float):
    return wp.vec3(0.5 * (1.5 - f) * (1.5 - f), 0.75 - (f - 1.0) * (f - 1.0), 0.5 * (f - 0.5) * (f - 0.5))


@wp.func
def pose_at(ends: wp.array[wp.transform], s: float):
    a, b = ends[0], ends[1]
    return wp.transform(wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(b), s),
                        wp.quat_slerp(wp.transform_get_rotation(a), wp.transform_get_rotation(b), s))


@wp.func
def from_steel(x: wp.vec3, steel: wp.array[wp.vec2]):
    """The vector from the nearest point of the steel's middle surface, in the bucket's frame."""
    p = wp.vec2(x[1], x[2])
    n = steel.shape[0]
    best, hit = float(1.0e9), int(0)
    foot = wp.vec2(0.0, 0.0)
    for k in range(n):
        a, b = steel[k], steel[(k + 1) % n]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            hit = 1 - hit
        if k < n - 1:
            f = a + wp.clamp(wp.dot(p - a, b - a) / wp.dot(b - a, b - a), 0.0, 1.0) * (b - a)
            if wp.length(p - f) < best:
                best, foot = wp.length(p - f), f
    side = float(HALF_WIDTH + STEEL)
    shell = x - wp.vec3(wp.clamp(x[0], -side, side), foot[0], foot[1])
    on_plate = p
    if hit == 0:
        last, first = steel[n - 1], steel[0]
        mouth = first - last
        across = last + wp.clamp(wp.dot(p - last, mouth) / wp.dot(mouth, mouth), 0.0, 1.0) * mouth
        on_plate = wp.where(wp.length(p - across) < best, across, foot)
    plate = x - wp.vec3(wp.where(x[0] > 0.0, side, -side), on_plate[0], on_plate[1])
    return wp.where(wp.length(plate) < wp.length(shell), plate, shell)


@wp.func
def slide(v: wp.vec3, wall: wp.vec3, normal: wp.vec3):
    """Velocity after contact with a wall that may push but not pull."""
    into = wp.dot(v - wall, normal)
    if into >= 0.0:
        return v
    along = v - wall - into * normal
    return wall + along * wp.max(0.0, 1.0 + STEEL_FRICTION * into / wp.max(wp.length(along), 1.0e-9))


@wp.func
def ground_at(base: wp.array2d[float], x: float, y: float, c: Params):
    i = wp.clamp(int((x - c.base_origin) / c.base_cell), 0, base.shape[1] - 1)
    j = wp.clamp(int((y - c.base_origin) / c.base_cell), 0, base.shape[0] - 1)
    return base[j, i]


@wp.func
def box_corner(bucket: wp.transform, c: Params):
    """First grid node of the box around the bucket in which ``facing`` is stored."""
    middle = (wp.transform_point(bucket, wp.vec3(0.0, 0.036, -0.043)) - c.low) * c.inv
    return wp.vec3i(int(middle[0]) - c.box / 2, int(middle[1]) - c.box / 2, int(middle[2]) - c.box / 2)


@wp.func
def facing_at(facing: wp.array3d[wp.vec4], corner: wp.vec3i, i: int, j: int, k: int, c: Params):
    a, b, d = i - corner[0], j - corner[1], k - corner[2]
    if a < 0 or b < 0 or d < 0 or a >= c.box or b >= c.box or d >= c.box:
        return wp.vec4(0.0, 0.0, 0.0, 1.0e3)
    return facing[a, b, d]


@wp.func
def steel_between(a: wp.vec4, b: wp.vec4, c: Params):
    if a[3] > NEAR * c.dx or b[3] > NEAR * c.dx:
        return False
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < -0.15


@wp.kernel
def _face_steel(ends: wp.array[wp.transform], tick: wp.array[int], steel: wp.array[wp.vec2], c: Params,
                facing: wp.array3d[wp.vec4]):
    """Per node near the bucket: direction away from the steel (xyz) and distance to its middle (w)."""
    a, b, d = wp.tid()
    bucket = pose_at(ends, (float(tick[0]) + 1.0) / c.substeps)
    corner = box_corner(bucket, c)
    x = c.low + c.dx * wp.vec3(float(a + corner[0]), float(b + corner[1]), float(d + corner[2]))
    away = from_steel(wp.transform_point(wp.transform_inverse(bucket), x), steel)
    direction = wp.transform_vector(bucket, wp.normalize(away))
    facing[a, b, d] = wp.vec4(direction[0], direction[1], direction[2], wp.length(away))


@wp.kernel
def _to_grid(x: wp.array[wp.vec3], v: wp.array[wp.vec3], affine: wp.array[wp.mat33], strain: wp.array[wp.mat33],
             opened: wp.array[float], packing: wp.array[wp.vec2], awake: wp.array[int], side: wp.array[wp.vec4],
             facing: wp.array3d[wp.vec4], ends: wp.array[wp.transform], tick: wp.array[int], c: Params,
             mass: wp.array3d[float], asleep: wp.array3d[float], momentum: wp.array3d[wp.vec3],
             impulse: wp.array[wp.vec3]):
    p = wp.tid()
    if awake[p] == 0:
        return
    push = wp.mat33(0.0)
    if awake[p] == 2:
        u, s, r = wp.mat33(), wp.vec3(), wp.mat33()
        wp.svd3((wp.identity(3, float) + c.dt * affine[p]) * strain[p], u, s, r)
        # Volume the sand gained while loose counts as strain: it must close up again before it carries.
        e = wp.vec3(opened[p] / 3.0)
        for k in range(3):
            e[k] = e[k] + wp.log(wp.max(wp.abs(s[k]), 1.0e-4))
        trace = e[0] + e[1] + e[2]
        shear = e - wp.vec3(trace / 3.0)
        size = wp.length(shear)
        opened[p] = 0.0
        apex = c.pull / (3.0 * c.lam + 2.0 * c.mu)  # strain it can be pulled apart to
        if trace >= 3.0 * apex or packing[p][1] < THIN:
            e = wp.vec3(0.0)
            opened[p] = wp.clamp(trace, 0.0, LOOSEST)
        elif size > 1.0e-12:
            # Mohr-Coulomb: Drucker-Prager's round cone holds a trench wall at 55 degrees with a friction angle of 35
            n = -shear / size
            most, least = wp.max(n), wp.min(n)
            pressure = (c.lam + 2.0 / 3.0 * c.mu) * (3.0 * apex - trace)
            limit = pressure * c.sine / (c.mu * (most - least - (most + least) * c.sine))
            e = wp.vec3(trace / 3.0) + wp.min(1.0, limit / size) * shear
        trace = e[0] + e[1] + e[2]
        missing = wp.log(wp.max(packing[p][0] / SLACK, 1.0e-3)) + trace  # packed denser than its strain says
        if missing > 0.0:
            e = e - wp.vec3(c.squeeze * wp.min(missing, 0.1) / 3.0)
            trace = e[0] + e[1] + e[2]
        strain[p] = u * wp.diag(wp.vec3(wp.exp(e[0]), wp.exp(e[1]), wp.exp(e[2]))) * wp.transpose(r)
        stress = u * wp.diag(2.0 * c.mu * e + wp.vec3(c.lam * trace)) * wp.transpose(u)
        push = c.mass * affine[p] - (4.0 * c.dt * c.volume * c.inv * c.inv) * stress
    corner = wp.vec3i(0, 0, 0)
    near = side[p][3] < NEAR * c.dx
    if near:
        corner = box_corner(pose_at(ends, (float(tick[0]) + 1.0) / c.substeps), c)
    at = (x[p] - c.low) * c.inv
    i0, j0, k0 = int(wp.floor(at[0] - 0.5)), int(wp.floor(at[1] - 0.5)), int(wp.floor(at[2] - 0.5))
    if i0 < 0 or j0 < 0 or k0 < 0 or i0 + 2 >= c.n[0] or j0 + 2 >= c.n[1] or k0 + 2 >= c.n[2]:
        return
    f = at - wp.vec3(float(i0), float(j0), float(k0))
    wx, wy, wz = weights(f[0]), weights(f[1]), weights(f[2])
    for i in range(3):
        for j in range(3):
            for k in range(3):
                w = wx[i] * wy[j] * wz[k]
                arm = (wp.vec3(float(i), float(j), float(k)) - f) * c.dx
                part = w * (c.mass * v[p] + push * arm)
                if near and steel_between(side[p], facing_at(facing, corner, i0 + i, j0 + j, k0 + k, c), c):
                    wp.atomic_add(impulse, 0, part)
                    wp.atomic_add(impulse, 1, wp.cross(x[p] + arm, part))
                    continue
                wp.atomic_add(mass, i0 + i, j0 + j, k0 + k, w * c.mass)
                wp.atomic_add(momentum, i0 + i, j0 + j, k0 + k, part)
                if awake[p] == 1:
                    wp.atomic_add(asleep, i0 + i, j0 + j, k0 + k, w * c.mass)


@wp.kernel
def _move_grid(mass: wp.array3d[float], asleep: wp.array3d[float], solid: wp.array3d[int],
               solid_density: wp.array3d[float], facing: wp.array3d[wp.vec4], ends: wp.array[wp.transform],
               twist: wp.array[wp.vec3], tick: wp.array[int], c: Params, velocity: wp.array3d[wp.vec3],
               density: wp.array3d[wp.vec2], impulse: wp.array[wp.vec3]):
    i, j, k = wp.tid()
    m = mass[i, j, k]
    if m <= 1.0e-9:
        return
    # what a full bed would hold is one; walls and steel count as full
    sand = m * c.inv * c.inv * c.inv * c.volume / c.mass
    filled = sand + solid_density[i, j, k]
    v = velocity[i, j, k] / m - wp.vec3(0.0, 0.0, 9.81 * c.dt)
    v = v * wp.clamp(1.0 - 2.0 * asleep[i, j, k] / m, 0.0, 1.0)
    if solid[i, j, k] == 1:
        v = wp.vec3(0.0)
    elif solid[i, j, k] == 2:  # shortcut: walls have no friction; at rest there, lone grains slept in mid-air
        v = wp.vec3(0.0, 0.0, v[2])
    else:
        bucket = pose_at(ends, (float(tick[0]) + 1.0) / c.substeps)
        away = facing_at(facing, box_corner(bucket, c), i, j, k, c)
        if away[3] < NEAR * c.dx:
            filled += spline_above((away[3] - STEEL) * c.inv)
        if away[3] < STEEL:
            x = c.low + c.dx * wp.vec3(float(i), float(j), float(k))
            wall = twist[0] + wp.cross(twist[1], x - wp.transform_get_translation(bucket))
            after = slide(v, wall, wp.vec3(away[0], away[1], away[2]))
            wp.atomic_add(impulse, 0, m * (v - after))
            wp.atomic_add(impulse, 1, wp.cross(x, m * (v - after)))
            v = after
    velocity[i, j, k] = v
    density[i, j, k] = wp.vec2(filled, sand)


@wp.kernel
def _to_particles(velocity: wp.array3d[wp.vec3], density: wp.array3d[wp.vec2], base: wp.array2d[float],
                  facing: wp.array3d[wp.vec4], ends: wp.array[wp.transform], twist: wp.array[wp.vec3],
                  tick: wp.array[int], steel: wp.array[wp.vec2], c: Params, x: wp.array[wp.vec3],
                  v: wp.array[wp.vec3], affine: wp.array[wp.mat33], packing: wp.array[wp.vec2], awake: wp.array[int],
                  side: wp.array[wp.vec4], impulse: wp.array[wp.vec3]):
    p = wp.tid()
    if awake[p] != 2:
        return
    old = x[p]
    at = (old - c.low) * c.inv
    i0, j0, k0 = int(wp.floor(at[0] - 0.5)), int(wp.floor(at[1] - 0.5)), int(wp.floor(at[2] - 0.5))
    if i0 < 0 or j0 < 0 or k0 < 0 or i0 + 2 >= c.n[0] or j0 + 2 >= c.n[1] or k0 + 2 >= c.n[2]:
        awake[p] = 0
        return
    bucket = pose_at(ends, (float(tick[0]) + 1.0) / c.substeps)
    centre, corner = wp.transform_get_translation(bucket), box_corner(bucket, c)
    here = side[p]
    near = here[3] < NEAR * c.dx
    # what a node behind the steel would say: this particle's own velocity, stopped by the steel
    ghost = v[p] - wp.vec3(0.0, 0.0, 9.81 * c.dt)
    if near:
        ghost = slide(ghost, twist[0] + wp.cross(twist[1], old - centre), wp.vec3(here[0], here[1], here[2]))
    f = at - wp.vec3(float(i0), float(j0), float(k0))
    wx, wy, wz = weights(f[0]), weights(f[1]), weights(f[2])
    new, gradient, packed = wp.vec3(0.0), wp.mat33(0.0), wp.vec2(0.0, 0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                w = wx[i] * wy[j] * wz[k]
                arm = (wp.vec3(float(i), float(j), float(k)) - f) * c.dx
                node = wp.vec3(velocity[i0 + i, j0 + j, k0 + k])
                full = wp.vec2(density[i0 + i, j0 + j, k0 + k])
                if near and steel_between(here, facing_at(facing, corner, i0 + i, j0 + j, k0 + k, c), c):
                    node, full = ghost, wp.vec2(1.0, 0.0)
                    given = -w * c.mass * (ghost + wp.vec3(0.0, 0.0, 9.81 * c.dt))  # gravity does not push the bucket
                    wp.atomic_add(impulse, 0, given)
                    wp.atomic_add(impulse, 1, wp.cross(old + arm, given))
                new += w * node
                packed += w * full
                gradient += (4.0 * c.inv * c.inv * w) * wp.outer(node, arm)
    packing[p] = packed
    to = old + c.dt * new
    side[p] = wp.vec4(0.0, 0.0, 0.0, 1.0e3)
    if wp.length(to - centre) < 0.2:
        away = from_steel(wp.transform_point(wp.transform_inverse(bucket), to), steel)
        normal, distance = wp.transform_vector(bucket, wp.normalize(away)), wp.length(away)
        if distance < STEEL:
            to += (STEEL - distance) * normal
            after = slide(new, twist[0] + wp.cross(twist[1], to - centre), normal)
            wp.atomic_add(impulse, 0, c.mass * (new - after))
            wp.atomic_add(impulse, 1, wp.cross(to, c.mass * (new - after)))
            new, gradient = after, wp.mat33(0.0)
        side[p] = wp.vec4(normal[0], normal[1], normal[2], wp.max(distance, STEEL))
    if to[2] < ground_at(base, to[0], to[1], c):  # a wall if stepping back sideways clears it, else the floor
        if old[2] >= ground_at(base, to[0], old[1], c) - 1.0e-4:
            to, new = wp.vec3(to[0], old[1], to[2]), wp.vec3(new[0], 0.0, new[2])
        elif old[2] >= ground_at(base, old[0], to[1], c) - 1.0e-4:
            to, new = wp.vec3(old[0], to[1], to[2]), wp.vec3(0.0, new[1], new[2])
        floor = ground_at(base, to[0], to[1], c)
        if to[2] < floor:
            to, new = wp.vec3(to[0], to[1], floor), wp.vec3(0.0, 0.0, wp.max(new[2], 0.0))
        gradient = wp.mat33(0.0)
    x[p] = to
    v[p] = new
    affine[p] = gradient


@wp.kernel
def _advance_tick(tick: wp.array[int]):
    tick[0] = tick[0] + 1


@wp.kernel
def _find_moving(x: wp.array[wp.vec3], v: wp.array[wp.vec3], awake: wp.array[int], ends: wp.array[wp.transform],
                 c: Params, moving: wp.array2d[int]):
    p = wp.tid()
    middle = wp.vec3(0.0, 0.045, -0.045)
    reach = wp.min(wp.length(x[p] - wp.transform_point(ends[0], middle)),
                   wp.length(x[p] - wp.transform_point(ends[1], middle)))
    if reach < WAKE_REACH or (awake[p] == 2 and wp.length(v[p]) > SLEEP_SPEED):
        i = wp.clamp(int((x[p][0] - c.low[0]) * c.inv / 2.0), 0, moving.shape[0] - 1)
        j = wp.clamp(int((x[p][1] - c.low[1]) * c.inv / 2.0), 0, moving.shape[1] - 1)
        moving[i, j] = 1


@wp.kernel
def _put_to_sleep(x: wp.array[wp.vec3], moving: wp.array2d[int], c: Params, awake: wp.array[int],
                  v: wp.array[wp.vec3], affine: wp.array[wp.mat33]):
    """2 awake, 1 the wall around it, 0 left out: by the distance to the nearest column with moving sand."""
    p = wp.tid()
    i = wp.clamp(int((x[p][0] - c.low[0]) * c.inv / 2.0), 0, moving.shape[0] - 1)
    j = wp.clamp(int((x[p][1] - c.low[1]) * c.inv / 2.0), 0, moving.shape[1] - 1)
    state = int(0)
    for di in range(-2, 3):
        for dj in range(-2, 3):
            a, b = wp.clamp(i + di, 0, moving.shape[0] - 1), wp.clamp(j + dj, 0, moving.shape[1] - 1)
            if moving[a, b] != 0:
                state = wp.max(state, wp.where(wp.max(wp.abs(di), wp.abs(dj)) <= 1, 2, 1))
    awake[p] = state
    if state < 2:
        v[p] = wp.vec3(0.0)
        affine[p] = wp.mat33(0.0)


@wp.kernel
def _mark_held(x: wp.array[wp.vec3], ends: wp.array[wp.transform], profile: wp.array[wp.vec2], held: wp.array[int]):
    p = wp.tid()
    local = wp.transform_point(wp.transform_inverse(ends[1]), x[p])
    local += 0.001 * wp.normalize(wp.vec3(0.0, 0.03, -0.05) - local)  # sand touching the steel counts as inside
    held[p] = wp.where(in_bucket(local, profile, float(HALF_WIDTH)) == 1, 1, 0)


@wp.func
def is_solid(base: wp.array2d[float], i: int, j: int, k: int, c: Params):
    x = c.low + c.dx * wp.vec3(float(i), float(j), float(k))
    return x[2] <= ground_at(base, x[0], x[1], c)


@wp.kernel
def _mark_solid(base: wp.array2d[float], c: Params, solid: wp.array3d[int]):
    """1 floor or deep inside, which holds sand still; 2 the side of a wall, along which it may slide down."""
    i, j, k = wp.tid()
    solid[i, j, k] = 0
    if is_solid(base, i, j, k, c):
        solid[i, j, k] = 1
        if is_solid(base, i, j, k + 1, c):  # else sand can lie on it
            for step in range(-2, 3):
                if not is_solid(base, i + step, j, k, c) or not is_solid(base, i, j + step, k, c):
                    solid[i, j, k] = 2


@wp.kernel
def _fill_solid(base: wp.array2d[float], c: Params, density: wp.array3d[float]):
    """Spread the space under the ground over the grid as if it were full of sand, from eight points per cell."""
    a, b, d = wp.tid()
    at = 0.5 * wp.vec3(float(a) + 0.5, float(b) + 0.5, float(d) + 0.5)
    x = c.low + c.dx * at
    i0, j0, k0 = int(wp.floor(at[0] - 0.5)), int(wp.floor(at[1] - 0.5)), int(wp.floor(at[2] - 0.5))
    if x[2] >= ground_at(base, x[0], x[1], c) or i0 < 0 or j0 < 0 or k0 < 0:
        return
    if i0 + 2 >= c.n[0] or j0 + 2 >= c.n[1] or k0 + 2 >= c.n[2]:
        return
    f = at - wp.vec3(float(i0), float(j0), float(k0))
    wx, wy, wz = weights(f[0]), weights(f[1]), weights(f[2])
    for i in range(3):
        for j in range(3):
            for k in range(3):
                wp.atomic_add(density, i0 + i, j0 + j, k0 + k, 0.125 * wx[i] * wy[j] * wz[k])


def steel_middle():
    """The bucket's bent sheet as the line through the middle of its steel, which lies outside the traced cavity."""
    inside, middle = PROFILE.mean(0), []
    for k in range(len(PROFILE)):
        normals = []
        for a, b in ((k - 1, k), (k, k + 1)):
            if a >= 0 and b < len(PROFILE):
                along = PROFILE[b] - PROFILE[a]
                normal = np.array((-along[1], along[0])) / np.linalg.norm(along)
                normals.append(normal if normal @ (inside - PROFILE[a]) < 0 else -normal)
        bisector = np.mean(normals, axis=0)
        middle.append(PROFILE[k] + STEEL * bisector / (bisector @ normals[0]))
    return np.array(middle, dtype=np.float32)


class ExplicitSoil(MpmSoil):
    """``MpmSoil`` with its solver replaced; the drawing, settling and height grid are the same."""

    def __init__(self, config=None, device="cuda:0", *, dx=DX, dt=DT):
        self.dx, self.dt = dx, dt
        super().__init__(config, device)

    def _build(self):
        self.spacing = spacing = self.dx / 2
        self.particle_volume = spacing**3
        d, points = self.device, self._fill_points()
        count = len(points)
        c = self.params = Params()
        c.dx, c.inv, c.volume = self.dx, 1 / self.dx, self.particle_volume
        c.mu, c.lam = YOUNG / 2 / (1 + POISSON), YOUNG * POISSON / (1 + POISSON) / (1 - 2 * POISSON)
        c.sine = math.sin(math.radians(self.cfg.repose))
        c.pull = COHESION / math.tan(math.radians(self.cfg.repose))
        # shortcut: always COHESION, as the PBD soil's cohesion is not in pascal and does not map onto this material
        c.base_cell, c.base_origin = self.cfg.cell, self.origin
        c.box = 2 * math.ceil(0.085 / self.dx + NEAR) + 2
        bottom = float(self.base.min()) - 2 * self.dx
        c.low = wp.vec3(self.origin, self.origin, bottom)
        across = math.ceil(self.n * self.cfg.cell / self.dx) + 1
        shape = across, across, math.ceil(CEILING / self.dx)
        c.n = wp.vec3i(*shape)

        def zeros(dtype, size=count):
            return wp.zeros(size, dtype=dtype, device=d)

        self.q = wp.array(points, dtype=wp.vec3, device=d)
        self.qd = wp.full(count, wp.vec3(0.0, 0.0, -0.05), dtype=wp.vec3, device=d)  # awake, to settle
        self.affine, self.opened, self.packing = zeros(wp.mat33), zeros(float), zeros(wp.vec2)
        self.strain = wp.array(np.repeat(np.eye(3)[None], count, 0), dtype=wp.mat33, device=d)
        self.awake = wp.full(count, 2, dtype=int, device=d)
        self.side = wp.full(count, wp.vec4(0.0, 0.0, 0.0, 1.0e3), dtype=wp.vec4, device=d)
        self.was_inside = zeros(int)
        self.mass, self.asleep = zeros(float, shape), zeros(float, shape)
        self.node_density = zeros(wp.vec2, shape)
        self.velocity, self.solid, self.solid_density = zeros(wp.vec3, shape), zeros(int, shape), zeros(float, shape)
        self.facing = zeros(wp.vec4, (c.box,) * 3)
        self.moving = zeros(int, (across // 2 + 1, across // 2 + 1))
        self.ends, self.twist, self.tick = zeros(wp.transform, 2), zeros(wp.vec3, 2), zeros(int, 1)
        self.steel = wp.array(steel_middle(), dtype=wp.vec2, device=d)
        base = self.ground = wp.array(self.base, dtype=float, device=d)
        wp.launch(_mark_solid, shape, inputs=[base, c, self.solid], device=d)
        wp.launch(_fill_solid, [2 * n for n in shape], inputs=[base, c, self.solid_density], device=d)
        # what MpmSoil's drawing and measuring look at
        self.state = SimpleNamespace(particle_q=self.q, particle_qd=self.qd)
        self.model = SimpleNamespace(particle_count=count)
        self.solver = self
        self._graphs = {}
        self._still, self._pending, self._moved = 0, 0.0, False

    def enable_bucket_impulse(self, bulk_density):
        super(MpmSoil, self).enable_bucket_impulse(bulk_density)
        self._graphs = {}  # the mass of a particle is recorded in them

    def _run(self, dt, substeps):
        c, d, count = self.params, self.device, len(self.q)
        c.dt, c.substeps = dt, float(substeps)
        c.mass = (self.bulk_density or 1500.0) * self.particle_volume
        c.squeeze = min(1.0, dt / SQUEEZE_TIME)
        self.moving.zero_()
        self.tick.zero_()
        wp.launch(_find_moving, count, inputs=[self.q, self.qd, self.awake, self.ends, c, self.moving], device=d)
        wp.launch(_put_to_sleep, count, inputs=[self.q, self.moving, c, self.awake, self.qd, self.affine], device=d)
        for _ in range(substeps):
            for array in (self.mass, self.asleep, self.velocity):
                array.zero_()
            wp.launch(_face_steel, self.facing.shape, inputs=[self.ends, self.tick, self.steel, c, self.facing],
                      device=d)
            wp.launch(_to_grid, count, inputs=[self.q, self.qd, self.affine, self.strain, self.opened, self.packing,
                      self.awake, self.side, self.facing, self.ends, self.tick, c, self.mass, self.asleep,
                      self.velocity, self.bucket_impulse], device=d)
            wp.launch(_move_grid, self.mass.shape, inputs=[self.mass, self.asleep, self.solid, self.solid_density,
                      self.facing, self.ends, self.twist, self.tick, c, self.velocity, self.node_density,
                      self.bucket_impulse], device=d)
            wp.launch(_to_particles, count, inputs=[self.velocity, self.node_density, self.ground, self.facing,
                      self.ends, self.twist, self.tick, self.steel, c, self.q, self.qd, self.affine, self.packing,
                      self.awake, self.side, self.bucket_impulse], device=d)
            wp.launch(_advance_tick, 1, inputs=[self.tick], device=d)
        wp.launch(_mark_held, count, inputs=[self.q, self.ends, self.skin.profile, self.was_inside], device=d)

    def step(self, pose, dt):
        """Advance the sand to the bucket pose (xyz + xyzw) at the end of this interval."""
        if dt <= 0:
            return
        from scipy.spatial.transform import Rotation

        pose = np.asarray(pose, dtype=np.float64)
        start = pose if self.previous_pose is None else self.previous_pose
        moved = bool(np.abs(pose - start).max() > STILL_POSE)
        if self.resting and not moved:
            return
        substeps = max(1, math.ceil(dt / self.dt - 1e-6))
        key = substeps, round(dt, 9)
        if key not in self._graphs:
            self._graphs[key] = record(self.device, lambda: self._run(dt / substeps, substeps))
        turn = (Rotation.from_quat(pose[3:]) * Rotation.from_quat(start[3:]).inv()).as_rotvec() / dt
        self.ends.assign(np.array((start, pose), np.float32))
        self.twist.assign(np.array(((pose[:3] - start[:3]) / dt, turn), np.float32))
        wp.capture_launch(self._graphs[key])
        self.previous_pose = pose.copy()
        self._pending += dt
        self._moved |= moved

    def check_sparse_grid_rebuild_status(self):
        pass  # the grid is dense

    def _pick_solver(self):
        pass
