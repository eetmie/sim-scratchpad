"""Draw MPM sand like the PBD demo: a smooth bed for the height mesh, fine grains for everything loose. CUDA only.

The bed is where the sand's density, spread from the particles with a smooth kernel, falls through one half on the way
up from the support. The hard support (pit floor and walls, frame, carpet, container) counts as full density, so sand
meets a wall without sagging. The bucket's load gets a surface of its own with the same texture, cut off at the steel.
Only sand too thin for a surface, flying or trickling, is drawn as grains, several fine ones per particle.
"""

import numpy as np
import warp as wp
from scipy.ndimage import grey_opening

from soil import HALF_WIDTH, PROFILE

LAYER = 0.004  # [m] height of a density cell
HEADROOM = 0.24  # [m] of density grid above the lowest support; anything higher is loose
SPLIT = 3  # grains per particle edge
DRAWN = 24000  # most grains drawn
LOAD_CELL = 0.003  # [m] grid of the load's surface, in the bucket's frame
LOAD_BLUR = 1.5  # width of a particle in it, in particle spacings; wider is smoother
LOAD_FULL = 0.25  # density at the load's surface; low, so that the last thin sand leaves the bucket as a surface too
HEAP = 0.05  # [m] a load may stand this far out of the bucket's mouth
GRAIN_RADIUS = 0.55  # of the grain spacing; 1 mm, so that a stream reads as sand and not as beads
FULL = 0.3  # density at the surface; under a half, because poured sand lies looser than the fill
GAP = 5.0  # empty layers the bed may bridge; a thin layer counts by how empty it is, as sand that fell in lies loose
SPREAD = 1.6  # particle spacings a falling particle's grains scatter over, so they do not read as one clump
EXPOSURE = 1.0  # share of a frame over which they streak along its path, as in the real cameras' images
SLOW = 0.5  # [m/s] sand slower than this near the bed is drawn as bed; faster sand is flying and draws as grains
SINKING = 0.15  # [m/s] so is sand coming down this much faster than the bucket; a short drop is never faster than SLOW
ENCLOSED = 3.6  # sand around a bare cell, of 6.3 at most, from which the cell is a pinhole and drawn filled
ON_STEEL = 0.009  # [m] the load may lie this far out on the top edges of the side plates
RIDING = 0.1  # [m/s] loose sand slower than this, or as slow against the bucket, lies on an edge and is not drawn
LIP = 0.02  # [m] from the cutting edge, sand on its way out is drawn as falling as well, so the stream has no seam
CROWD = 0.012  # [m] grid for counting falling neighbours
STREAM = 9.0  # particles around one in a full stream; stray ones are drawn with fewer grains
WALL = 0.02  # [m] support standing this much over a cell's own is a wall beside it
REPOSE = 0.7  # steepest rise of the bed towards a wall, about the slope loose sand rests at
FADE = 0.003  # [m] surface change over which the at-rest lattice correction fades out


@wp.func
def spline(u: float):
    """Quadratic B-spline of width 3; particles on a unit lattice add up to exactly one."""
    a = wp.abs(u)
    if a < 0.5:
        return 0.75 - a * a
    if a < 1.5:
        return 0.5 * (1.5 - a) * (1.5 - a)
    return 0.0


@wp.func
def spline_above(u: float):
    """Integral of ``spline`` from ``u`` to infinity: how full a cell ``u`` above a level support is."""
    if u <= -1.5:
        return 1.0
    if u >= 1.5:
        return 0.0
    if u > 0.5:
        return (1.5 - u) * (1.5 - u) * (1.5 - u) / 6.0
    if u < -0.5:
        return 1.0 - (1.5 + u) * (1.5 + u) * (1.5 + u) / 6.0
    return 0.5 - (0.75 * u - u * u * u / 3.0)


@wp.kernel
def support_density(base: wp.array2d[float], z0: float, cell: float, width: float, out: wp.array3d[float]):
    j, i, k = wp.tid()
    z = z0 + (float(k) + 0.5) * LAYER
    reach = int(wp.ceil(1.5 * width / cell))
    total, weight = float(0.0), float(0.0)
    for dj in range(-reach, reach + 1):
        for di in range(-reach, reach + 1):
            w = spline(float(di) * cell / width) * spline(float(dj) * cell / width)
            jj = wp.clamp(j + dj, 0, base.shape[0] - 1)
            ii = wp.clamp(i + di, 0, base.shape[1] - 1)
            total += w * spline_above((z - base[jj, ii]) / width)
            weight += w
    out[j, i, k] = total / weight


@wp.func
def is_flying(move: wp.vec3, still: float, sinking: float):
    """Whether sand that moved this far since the last frame is on its way through the air."""
    return wp.length(move) > still or -move[2] > sinking


@wp.kernel
def add_particles(q: wp.array[wp.vec3], before: wp.array[wp.vec3], still: float, sinking: float,
                  held: wp.array[int], origin: float, z0: float, cell: float, width: float,
                  density: wp.array3d[float], load: wp.array2d[float]):
    p = wp.tid()
    x = q[p]
    if held[p] != 0:  # the bucket's load is loose sand, never part of the bed around it
        i, j = int((x[0] - origin) / cell), int((x[1] - origin) / cell)
        if i >= 0 and j >= 0 and i < load.shape[1] and j < load.shape[0]:
            wp.atomic_min(load, j, i, x[2])
        return
    if is_flying(x - before[p], still, sinking):
        return
    reach = 1.5 * width
    i0 = int(wp.ceil((x[0] - reach - origin) / cell - 0.5))
    j0 = int(wp.ceil((x[1] - reach - origin) / cell - 0.5))
    k0 = int(wp.ceil((x[2] - reach - z0) / LAYER - 0.5))
    i1 = int(wp.floor((x[0] + reach - origin) / cell - 0.5))
    j1 = int(wp.floor((x[1] + reach - origin) / cell - 0.5))
    k1 = int(wp.floor((x[2] + reach - z0) / LAYER - 0.5))
    if i0 < 0 or j0 < 0 or i1 >= density.shape[1] or j1 >= density.shape[0] or k1 >= density.shape[2]:
        return
    for j in range(j0, j1 + 1):
        wy = spline((origin + (float(j) + 0.5) * cell - x[1]) / width)
        for i in range(i0, i1 + 1):
            wxy = wy * spline((origin + (float(i) + 0.5) * cell - x[0]) / width)
            for k in range(wp.max(k0, 0), k1 + 1):
                wp.atomic_add(density, j, i, k, wxy * spline((z0 + (float(k) + 0.5) * LAYER - x[2]) / width))


@wp.kernel
def find_surface(density: wp.array3d[float], base: wp.array2d[float], ridge: wp.array2d[int], z0: float,
                 out: wp.array2d[float]):
    """Climb from the support to the last full cell before a real gap, then interpolate the crossing."""
    j, i = wp.tid()
    if ridge[j, i] != 0:  # a few grains on a container's rim are no bed
        out[j, i] = base[j, i]
        return
    k = wp.clamp(int((base[j, i] - z0) / LAYER - 0.5), 0, density.shape[2] - 2)
    last, gap = int(-1), float(0.0)
    while k < density.shape[2] - 1 and gap <= GAP:
        if density[j, i, k] >= FULL:
            last, gap = k, 0.0
        else:
            gap += 1.0 - density[j, i, k] / FULL
        k += 1
    height = base[j, i]
    if last >= 0:
        below, above = density[j, i, last], density[j, i, last + 1]
        if above < FULL:
            height = z0 + (float(last) + 0.5 + (below - FULL) / (below - above)) * LAYER
    out[j, i] = wp.max(height, base[j, i])


@wp.func
def by_wall(base: wp.array2d[float], j: int, i: int):
    """Whether a wall is close enough to add to the density over this cell."""
    for dj in range(-2, 3):
        for di in range(-2, 3):
            if base[wp.clamp(j + dj, 0, base.shape[0] - 1), wp.clamp(i + di, 0, base.shape[1] - 1)] > base[j, i] + WALL:
                return True
    return False


@wp.kernel
def limit_at_walls(found: wp.array2d[float], base: wp.array2d[float], bare: float, cell: float,
                   out: wp.array2d[float]):
    """Against a wall a few clinging grains already count as full, so there the bed only rises as sand could rest."""
    j, i = wp.tid()
    out[j, i] = found[j, i]
    if found[j, i] - base[j, i] <= bare or not by_wall(base, j, i):
        return
    total, weight = float(0.0), float(0.0)
    for dj in range(-4, 5):
        for di in range(-4, 5):
            jj, ii = wp.clamp(j + dj, 0, found.shape[0] - 1), wp.clamp(i + di, 0, found.shape[1] - 1)
            sand = found[jj, ii] - base[jj, ii] > bare and wp.abs(base[jj, ii] - base[j, i]) < WALL
            if sand and not by_wall(base, jj, ii):
                away = wp.sqrt(float(dj * dj + di * di))
                w = wp.exp(-0.125 * away * away)
                total += w * (found[jj, ii] + REPOSE * cell * away)
                weight += w
    if weight > 0.0:
        out[j, i] = wp.max(wp.min(found[j, i], total / weight), base[j, i])


@wp.kernel
def bucket_columns(raw: wp.array2d[float], load: wp.array2d[float], pose: wp.transform, half_width: float,
                   origin: float, cell: float, out: wp.array2d[float], plate: wp.array2d[int]):
    """Lowest carried sand in the columns the bucket takes up, 1e3 in all others; and which stand on a side plate."""
    j, i = wp.tid()
    low = float(1.0e3)
    for dj in range(-1, 2):
        for di in range(-1, 2):
            low = wp.min(low, load[wp.clamp(j + dj, 0, raw.shape[0] - 1), wp.clamp(i + di, 0, raw.shape[1] - 1)])
    out[j, i] = wp.where(load[j, i] < 1.0e3 or raw[j, i] < low, low, 1.0e3)
    height = wp.transform_get_translation(pose)[2]
    centre = wp.vec3(origin + (float(i) + 0.5) * cell, origin + (float(j) + 0.5) * cell, height)
    beside = wp.abs(wp.transform_point(wp.transform_inverse(pose), centre)[0]) > half_width
    plate[j, i] = wp.where(out[j, i] < 1.0e3 and (load[j, i] == 1.0e3 or beside), 1, 0)


@wp.kernel
def correct_surface(raw: wp.array2d[float], plate: wp.array2d[int], bucket: wp.array2d[float],
                    base: wp.array2d[float], empty: wp.array2d[float],
                    rest: wp.array2d[float], lattice: wp.array2d[float], bias: float, bare: float,
                    out: wp.array2d[float]):
    """Undisturbed sand keeps the exact shape it was filled with; ``bias`` stays where the bed has moved.

    The bed never blends into a bucket that stands in it: beside its plates the sand keeps its height.
    ``empty`` is what the support alone gives: its density is rounded off where a floor meets a wall, which is no sand.
    """
    j, i = wp.tid()
    total, weight = float(0.0), float(0.0)
    against, touching = float(0.0), float(0.0)
    for dj in range(-2, 3):
        for di in range(-2, 3):
            jj, ii = wp.clamp(j + dj, 0, raw.shape[0] - 1), wp.clamp(i + di, 0, raw.shape[1] - 1)
            if bucket[j, i] == 1.0e3 and bucket[jj, ii] < raw[j, i]:
                continue
            if plate[j, i] != 0 and bucket[jj, ii] == 1.0e3 and raw[jj, ii] > bucket[j, i]:
                against += raw[jj, ii]
                touching += 1.0
            # Never blend across a wall, but sand on its slanted foot goes on level with the sand beside it.
            level = (raw[jj, ii] - base[jj, ii] > bare and raw[j, i] - base[j, i] > bare
                     and wp.abs(raw[jj, ii] - raw[j, i]) < 0.02)
            if level or wp.abs(base[jj, ii] - base[j, i]) < 0.02:
                w = wp.exp(-0.5 * float(dj * dj + di * di))
                moved = (raw[jj, ii] - rest[jj, ii]) / FADE
                keep = wp.exp(-moved * moved)
                total += w * (raw[jj, ii] + keep * lattice[jj, ii] + (1.0 - keep) * bias)
                weight += w
    height = total / weight
    if touching > 0.0:  # a side plate's own column
        out[j, i] = against / touching + bias
        return
    # The bed thins out to nothing at its edge instead of ending in a step.
    full = wp.clamp((raw[j, i] - wp.max(base[j, i], empty[j, i])) / bare - 1.0, 0.0, 1.0)
    if full < 1.0:
        beside, sand, walls = float(0.0), float(0.0), int(0)
        for dj in range(-3, 4):
            for di in range(-3, 4):
                jj, ii = wp.clamp(j + dj, 0, raw.shape[0] - 1), wp.clamp(i + di, 0, raw.shape[1] - 1)
                if base[jj, ii] > base[j, i] + 0.02:
                    walls += 1
                    continue
                over = raw[jj, ii] - wp.max(base[jj, ii], empty[jj, ii])
                if base[jj, ii] > base[j, i] - 0.02 and over > bare:
                    w = wp.exp(-0.5 * float(dj * dj + di * di))
                    beside += w * raw[jj, ii]
                    sand += w
        rest_of_bed = base[j, i]
        # Particles keep up to a cell off a wall, but the sand they stand for lies against it. A bed has no pinholes.
        least = wp.where(walls > 0, 0.5, ENCLOSED)
        if sand > least:
            rest_of_bed += wp.min(sand - least, 1.0) * (beside / sand + bias - rest_of_bed)
        height = rest_of_bed + full * (height - rest_of_bed)
    out[j, i] = wp.max(height, base[j, i])


@wp.func
def inside_steel(x: wp.vec3, bucket: wp.transform, profile: wp.array[wp.vec2], half_width: float, radius: float):
    """Move a carried grain a radius clear of the bucket's inner faces, so it never shows through the thin steel."""
    local = wp.transform_point(wp.transform_inverse(bucket), x)
    p = wp.vec2(local[1], local[2])
    for _ in range(2):  # twice, for the corners
        nearest = float(1e9)
        foot = wp.vec2(p[0], p[1])  # not "= p": Warp would then change p along with foot
        inward = wp.vec2(0.0, 0.0)
        for k in range(profile.shape[0] - 1):
            start = wp.vec2(profile[k])
            along = wp.vec2(profile[k + 1]) - start
            point = start + wp.clamp(wp.dot(p - start, along) / wp.dot(along, along), 0.0, 1.0) * along
            if wp.length(p - point) < nearest:
                nearest = wp.length(p - point)
                foot = point
                inward = wp.normalize(wp.vec2(-along[1], along[0]))
        depth = wp.dot(p - foot, inward)
        if depth < radius and nearest < wp.max(4.0 * radius, 0.006):
            p = p + (radius - depth) * inward
    side = half_width - radius
    return wp.transform_point(bucket, wp.vec3(wp.clamp(local[0], -side, side), p[0], p[1]))


@wp.func
def in_bucket(p: wp.vec3, profile: wp.array[wp.vec2], half_width: float):
    """0 in the steel or outside, 1 in the cavity, 2 over the open mouth."""
    first, last = wp.vec2(profile[0]), wp.vec2(profile[profile.shape[0] - 1])
    mouth = last - first
    length = wp.length(mouth)
    offset = wp.vec2(p[1], p[2]) - first
    across = wp.dot(offset, mouth) / length
    # the inside is left of every segment, and the mouth closes the loop, so out is its left side
    out = (mouth[0] * offset[1] - mouth[1] * offset[0]) / length
    if wp.abs(p[0]) > half_width:
        return 0
    if out >= 0.0:
        return wp.where(out < HEAP and across > 0.0 and across < length, 2, 0)
    hit = int(0)
    n = profile.shape[0]
    for k in range(n):
        a, b = wp.vec2(profile[k]), wp.vec2(profile[(k + 1) % n])
        if (a[1] > p[2]) != (b[1] > p[2]) and p[1] < a[0] + (p[2] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            hit = 1 - hit
    return hit


@wp.func
def onto_load(p: wp.vec3, half_width: float):
    """Sand on the top edges of the side plates belongs to the load beside it."""
    if wp.abs(p[0]) > half_width + ON_STEEL:
        return p
    return wp.vec3(wp.clamp(p[0], -half_width, half_width), p[1], p[2])


@wp.kernel
def cavity_room(low: wp.vec3, width: float, profile: wp.array[wp.vec2], half_width: float, room: wp.array3d[float]):
    """The share of a particle's spread that has room for sand at each node; the rest is steel."""
    i, j, k = wp.tid()
    x = low + LOAD_CELL * wp.vec3(float(i), float(j), float(k))
    if in_bucket(x, profile, half_width) == 0:
        room[i, j, k] = 0.0
        return
    reach = int(wp.ceil(1.5 * width / LOAD_CELL))
    total, weight = float(0.0), float(0.0)
    for di in range(-reach, reach + 1):
        for dj in range(-reach, reach + 1):
            for dk in range(-reach, reach + 1):
                offset = LOAD_CELL * wp.vec3(float(di), float(dj), float(dk))
                w = spline(offset[0] / width) * spline(offset[1] / width) * spline(offset[2] / width)
                weight += w
                if in_bucket(x + offset, profile, half_width) != 0:
                    total += w
    room[i, j, k] = wp.max(total / weight, 0.2)


@wp.kernel
def fill_cavity(q: wp.array[wp.vec3], held: wp.array[int], bucket: wp.transform, low: wp.vec3, width: float,
                share: float, profile: wp.array[wp.vec2], half_width: float, fill: wp.array3d[float]):
    p = wp.tid()
    x = onto_load(wp.transform_point(wp.transform_inverse(bucket), q[p]), half_width)
    if held[p] == 0 and in_bucket(x, profile, half_width) != 2:
        return
    first = (x - low) / LOAD_CELL
    reach = 1.5 * width / LOAD_CELL
    i0, i1 = int(wp.ceil(first[0] - reach)), int(wp.floor(first[0] + reach))
    j0, j1 = int(wp.ceil(first[1] - reach)), int(wp.floor(first[1] + reach))
    k0, k1 = int(wp.ceil(first[2] - reach)), int(wp.floor(first[2] + reach))
    for i in range(wp.max(i0, 0), wp.min(i1 + 1, fill.shape[0])):
        wx = share * spline((float(i) - first[0]) * LOAD_CELL / width)
        for j in range(wp.max(j0, 0), wp.min(j1 + 1, fill.shape[1])):
            wxy = wx * spline((float(j) - first[1]) * LOAD_CELL / width)
            for k in range(wp.max(k0, 0), wp.min(k1 + 1, fill.shape[2])):
                wp.atomic_add(fill, i, j, k, wxy * spline((float(k) - first[2]) * LOAD_CELL / width))


@wp.kernel
def divide_by_room(room: wp.array3d[float], fill: wp.array3d[float]):
    i, j, k = wp.tid()
    fill[i, j, k] = wp.where(room[i, j, k] > 0.0, fill[i, j, k] / wp.max(room[i, j, k], 0.2), 0.0)


@wp.func
def load_density(p: wp.vec3, low: wp.vec3, room: wp.array3d[float], fill: wp.array3d[float]):
    """Interpolate between the nodes that have room for sand, so the surface does not sag beside the steel."""
    at = (p - low) / LOAD_CELL
    i, j, k = int(at[0]), int(at[1]), int(at[2])
    if at[0] < 0.0 or at[1] < 0.0 or at[2] < 0.0:
        return 0.0
    if i >= fill.shape[0] - 1 or j >= fill.shape[1] - 1 or k >= fill.shape[2] - 1:
        return 0.0
    u, v, w = at[0] - float(i), at[1] - float(j), at[2] - float(k)
    total, weight = float(0.0), float(0.0)
    for n in range(8):
        a, b, c = n % 2, (n / 2) % 2, n / 4
        if room[i + a, j + b, k + c] > 0.0:
            share = wp.where(a == 1, u, 1.0 - u) * wp.where(b == 1, v, 1.0 - v) * wp.where(c == 1, w, 1.0 - w)
            total += share * fill[i + a, j + b, k + c]
            weight += share
    return wp.where(weight > 1.0e-6, total / wp.max(weight, 1.0e-6), 0.0)


@wp.kernel
def load_sheet(room: wp.array3d[float], fill: wp.array3d[float], bucket: wp.transform, low: wp.vec3,
               profile: wp.array[wp.vec2], half_width: float, sheet: wp.array2d[wp.vec4]):
    """The load as seen through the mouth: look in from over each point of it, down to the sand or the steel.

    The last value tells sand (1) from steel (0). The outer ring repeats the edge at the mouth, as the side of a heap.
    """
    i, j = wp.tid()
    inset = 0.0005
    n, m = sheet.shape[0] - 2, sheet.shape[1] - 2
    first = wp.vec2(profile[0])
    mouth = wp.vec2(profile[profile.shape[0] - 1]) - first
    length = wp.length(mouth)
    along = mouth / length
    out = wp.vec2(-along[1], along[0])
    x = (2.0 * float(wp.clamp(i - 1, 0, n - 1)) / float(n - 1) - 1.0) * (half_width - inset)
    across = inset + float(wp.clamp(j - 1, 0, m - 1)) / float(m - 1) * (length - 2.0 * inset)
    step = 0.5 * LOAD_CELL
    height, above, sand = float(HEAP), float(0.0), float(0.0)
    while height > -0.2:
        at = first + across * along + height * out
        p = wp.vec3(x, at[0], at[1])
        if height < -inset and in_bucket(p, profile, half_width) == 0:
            height += step
            break
        density = load_density(p, low, room, fill)
        if density > LOAD_FULL:
            height += step * (density - LOAD_FULL) / wp.max(density - above, 1.0e-6)
            sand = 1.0
            break
        above = density
        height -= step
    if i == 0 or j == 0 or i == n + 1 or j == m + 1:
        height = wp.min(height, 0.0)
    at = first + across * along + height * out
    p = wp.transform_point(bucket, wp.vec3(x, at[0], at[1]))
    sheet[i, j] = wp.vec4(p[0], p[1], p[2], sand)


@wp.kernel
def list_loose(q: wp.array[wp.vec3], held: wp.array[int], surface: wp.array2d[float], origin: float, cell: float,
               spacing: float, lowest: float, count: wp.array[int], loose: wp.array[wp.vec3]):
    """The sand that is not part of the bed, one entry per particle, for whoever weighs or measures it."""
    p = wp.tid()
    x = q[p]
    i = wp.clamp(int((x[0] - origin) / cell), 0, surface.shape[1] - 1)
    j = wp.clamp(int((x[1] - origin) / cell), 0, surface.shape[0] - 1)
    if x[2] > lowest and (held[p] != 0 or x[2] > surface[j, i] + 0.8 * spacing):
        slot = wp.atomic_add(count, 0, 1)
        if slot < loose.shape[0]:
            loose[slot] = x


@wp.kernel
def count_falling(q: wp.array[wp.vec3], held: wp.array[int], surface: wp.array2d[float], origin: float, cell: float,
                  spacing: float, lowest: float, crowd: wp.array3d[int]):
    p = wp.tid()
    x = q[p]
    i = wp.clamp(int((x[0] - origin) / cell), 0, surface.shape[1] - 1)
    j = wp.clamp(int((x[1] - origin) / cell), 0, surface.shape[0] - 1)
    at = (x - wp.vec3(origin, origin, lowest)) / CROWD
    if held[p] != 0 or x[2] < surface[j, i] + 0.8 * spacing or at[0] < 0.0 or at[1] < 0.0 or at[2] < 0.0:
        return
    a, b, c = int(at[0]), int(at[1]), int(at[2])
    if a < crowd.shape[0] and b < crowd.shape[1] and c < crowd.shape[2]:
        wp.atomic_add(crowd, a, b, c, 1)


@wp.kernel
def scatter_grains(q: wp.array[wp.vec3], before: wp.array[wp.vec3], still: float, sinking: float, held: wp.array[int],
                   bucket: wp.transform, bucket_before: wp.transform, elapsed: float, profile: wp.array[wp.vec2],
                   half_width: float, lip: wp.vec2, radius: float, low: wp.vec3, fill: wp.array3d[float],
                   crowd: wp.array3d[int],
                   surface: wp.array2d[float], base: wp.array2d[float], origin: float, cell: float, spacing: float,
                   split: int, lowest: float, count: wp.array[int], slide: wp.array[wp.vec3],
                   grains: wp.array[wp.vec3]):
    p = wp.tid()
    x = q[p]
    if x[2] < lowest:
        return
    i = wp.clamp(int((x[0] - origin) / cell), 0, surface.shape[1] - 1)
    j = wp.clamp(int((x[1] - origin) / cell), 0, surface.shape[0] - 1)
    over = x[2] - surface[j, i]
    flying = is_flying(x - before[p], still, sinking)
    if held[p] == 0 and (over < 0.8 * spacing or (over < 6.0 * spacing and not flying)):
        return  # part of the bed
    local = onto_load(wp.transform_point(wp.transform_inverse(bucket), x), half_width)
    where = in_bucket(local, profile, half_width)
    earlier = onto_load(wp.transform_point(wp.transform_inverse(bucket_before), before[p]), half_width)
    if held[p] != 0:
        wp.atomic_add(slide, 0, wp.vec3(local[1] - earlier[1], local[2] - earlier[2], 1.0))
    if wp.length(local - earlier) < RIDING * elapsed or wp.length(x - before[p]) < RIDING * elapsed:
        return  # on the bucket's edges, or on a rim too narrow for a bed
    leaving = where != 0 and wp.length(wp.vec2(local[1], local[2]) - lip) < LIP
    node = (local - low) / LOAD_CELL + wp.vec3(0.5)
    a, b, c = int(wp.floor(node[0])), int(wp.floor(node[1])), int(wp.floor(node[2]))
    if a >= 0 and b >= 0 and c >= 0 and a < fill.shape[0] and b < fill.shape[1] and c < fill.shape[2]:
        if fill[a, b, c] > LOAD_FULL and not leaving:
            return  # under the load's own surface
    if where != 0 and not leaving:
        return  # a crumb on top of the load
    near = int(0)
    corner = (x - wp.vec3(origin, origin, lowest)) / CROWD - wp.vec3(0.5)
    ci, cj, ck = int(wp.floor(corner[0])), int(wp.floor(corner[1])), int(wp.floor(corner[2]))
    for n in range(8):
        u, v, w = ci + n % 2, cj + (n / 2) % 2, ck + n / 4
        if u >= 0 and v >= 0 and w >= 0 and u < crowd.shape[0] and v < crowd.shape[1] and w < crowd.shape[2]:
            near += crowd[u, v, w]
    share = wp.where(leaving, 1.0, wp.clamp(float(near) / STREAM, 0.12, 1.0))
    slot = wp.atomic_add(count, 0, 1)
    pieces = split * split * split
    if (slot + 1) * pieces > grains.shape[0]:
        return
    for piece in range(pieces):
        state = wp.rand_init(p, piece)  # the same offsets every frame, so grains ride with their particle
        grain = x + SPREAD * spacing * wp.sample_unit_sphere(state)
        if leaving:
            grain += EXPOSURE * wp.randf(state) * (x - before[p])  # where it is headed, over the edge
        else:
            grain -= EXPOSURE * wp.randf(state) * (x - before[p])
            if in_bucket(wp.transform_point(wp.transform_inverse(bucket), grain), profile, half_width) != 0:
                grain = x  # its scatter would cross the steel
        if float(piece) >= share * float(pieces):
            grain = wp.vec3(grains[slot * pieces])  # not needed; hidden in the first
        ground = base[j, i] + 0.2 * spacing
        grains[slot * pieces + piece] = wp.vec3(grain[0], grain[1], wp.max(grain[2], ground))


@wp.kernel
def furthest_move(q: wp.array[wp.vec3], before: wp.array[wp.vec3], out: wp.array[float]):
    p = wp.tid()
    wp.atomic_max(out, 0, wp.length(q[p] - before[p]))
    before[p] = q[p]


class Skin:
    """Turns particle positions into ``soil.height`` and the soil's grain pool."""

    def __init__(self, soil, spacing, particles):
        self.soil, self.spacing, device = soil, spacing, soil.device
        self.device = device
        self.z0 = float(soil.plain.min()) - 0.012
        self.layers = int(HEADROOM / LAYER)
        n = soil.n
        self.base = wp.array(soil.base, dtype=float, device=device)
        ridge = soil.base - grey_opening(soil.base, size=(5, 5)) > 0.02  # walls under 3 cm thick
        self.ridge = wp.array(ridge.astype(np.int32), dtype=int, device=device)
        self.solid = wp.empty((n, n, self.layers), dtype=float, device=device)
        self.density = wp.empty_like(self.solid)
        self.raw = wp.full((n, n), 1e3, dtype=float, device=device)  # no sand counts as falling before the first draw
        self.found = wp.empty_like(self.raw)
        self.load = wp.full_like(self.raw, 1e3)
        self.in_bucket = wp.full_like(self.raw, 1e3)
        self.plate = wp.zeros_like(self.ridge)
        across = int(np.ceil(n * soil.cfg.cell / CROWD))
        self.crowd = wp.zeros((across, across, int(0.6 / CROWD)), dtype=int, device=device)
        self.surface = wp.zeros((n, n), dtype=float, device=device)
        self.empty = wp.zeros_like(self.raw)
        self.rest = wp.zeros_like(self.raw)
        self.lattice = wp.zeros_like(self.raw)
        self.bias = 0.0
        # wound so that the left of every segment is the inside of the bucket
        along, inward = PROFILE[1] - PROFILE[0], PROFILE.mean(0) - PROFILE[0]
        profile = PROFILE if along[0] * inward[1] > along[1] * inward[0] else PROFILE[::-1]
        self.profile = wp.array(profile, dtype=wp.vec2, device=device)
        self.count = wp.zeros(1, dtype=int, device=device)
        self.move = wp.zeros(1, dtype=float, device=device)
        self.slide = wp.zeros(1, dtype=wp.vec3, device=device)  # summed motion of the load in the bucket, and its count
        self.slid = 0.0  # [m] how far the load has moved towards the mouth's far end
        self.before = wp.zeros(particles, dtype=wp.vec3, device=device)
        self.fresh = True
        self.pose = None
        self.grains = wp.zeros(DRAWN, dtype=wp.vec3, device=device)
        self.loose = wp.zeros(len(soil.active), dtype=wp.vec3, device=device)
        self.loose_count = wp.zeros(1, dtype=int, device=device)
        self.width = LOAD_BLUR * spacing
        pad = 2 * LOAD_CELL
        low = np.array((-HALF_WIDTH, *PROFILE.min(0))) - pad
        high = np.array((HALF_WIDTH, *(PROFILE.max(0) + HEAP))) + pad
        shape = tuple(int(v) for v in np.ceil((high - low) / LOAD_CELL).astype(int) + 1)
        self.low = wp.vec3(*map(float, low))
        self.room = wp.zeros(shape, dtype=float, device=device)
        self.fill = wp.zeros(shape, dtype=float, device=device)
        length = float(np.linalg.norm(profile[-1] - profile[0]))
        self.along = (profile[-1] - profile[0]) / length
        wide, long = (round(size / LOAD_CELL) + 1 for size in (2 * HALF_WIDTH, length))
        self.sheet = wp.zeros((wide + 2, long + 2), dtype=wp.vec4, device=device)
        x, across = np.meshgrid(np.linspace(-HALF_WIDTH, HALF_WIDTH, wide), np.linspace(0, length, long), indexing="ij")
        # Seen through the mouth: one flat projection, so the texture has no seams and rides with the bucket.
        self.sheet_uv = np.pad(np.dstack((x, across)), ((1, 1), (1, 1), (0, 0)), mode="edge").reshape(-1, 2)
        corner = np.arange((wide + 2) * (long + 2)).reshape(wide + 2, long + 2)
        a, b, c, d = corner[:-1, :-1], corner[1:, :-1], corner[1:, 1:], corner[:-1, 1:]
        self.sheet_faces = np.stack((a, b, c, a, c, d), -1).reshape(-1, 3)
        wp.launch(cavity_room, shape, inputs=[self.low, self.width, self.profile, float(HALF_WIDTH), self.room],
                  device=device)
        pinned = {"device": "cpu", "pinned": True}
        self.host_surface = wp.empty((n, n), dtype=float, **pinned)
        self.host_sheet = wp.empty(self.sheet.shape, dtype=wp.vec4, **pinned)
        self.host_grains = wp.empty(DRAWN, dtype=wp.vec3, **pinned)
        self.host_loose = wp.empty(len(soil.active), dtype=wp.vec3, **pinned)
        self.host_loose_count = wp.empty(1, dtype=int, **pinned)
        self.host_count = wp.empty(1, dtype=int, **pinned)
        self.host_move = wp.empty(1, dtype=float, **pinned)
        self.host_slide = wp.empty(1, dtype=wp.vec3, **pinned)
        wp.launch(support_density, self.solid.shape, inputs=[self.base, self.z0, soil.cfg.cell, spacing, self.solid],
                  device=device)
        wp.launch(find_surface, self.empty.shape, inputs=[self.solid, self.base, self.ridge, self.z0, self.empty],
                  device=device)

    def _find(self, q, held, elapsed, sinking):
        cell, origin = self.soil.cfg.cell, self.soil.origin
        if self.fresh:
            wp.copy(self.before, q)
            self.fresh = False
        wp.copy(self.density, self.solid)
        self.load.fill_(1e3)
        wp.launch(add_particles, len(q), inputs=[q, self.before, SLOW * elapsed, sinking, held, origin, self.z0, cell,
                  self.spacing, self.density, self.load], device=self.device)
        wp.launch(find_surface, self.raw.shape, inputs=[self.density, self.base, self.ridge, self.z0, self.found],
                  device=self.device)
        wp.launch(limit_at_walls, self.raw.shape, inputs=[self.found, self.base, 0.5 * self.spacing, cell, self.raw],
                  device=self.device)

    def calibrate(self, q, held, filled):
        """Take the settled bed as the look of the surface ``filled`` it was poured to."""
        self._find(q, held, 1 / 30, SINKING / 30)
        raw, base = self.raw.numpy(), self.soil.base
        sand = (filled - base > 2 * self.spacing) & (raw - base > self.spacing)
        offset = np.where(sand, filled - raw, 0)
        self.bias = float(np.median(offset[sand])) if sand.any() else 0.0
        # Sand that really slumped while settling is not lattice noise.
        slumped = np.abs(offset - self.bias) > 1.5 * self.spacing
        offset[slumped | ~sand] = self.bias
        self.rest.assign(raw)
        self.lattice.assign(offset.astype(np.float32))
        wp.copy(self.before, q)

    def draw(self, q, held, bucket, elapsed=1 / 30):
        """Update the soil's surface and grains; returns the furthest any particle moved since the last call [m].

        ``bucket`` is the bucket's pose (xyz + xyzw) and ``elapsed`` the simulated time since that call [s].
        """
        soil, cell, origin, spacing = self.soil, self.soil.cfg.cell, self.soil.origin, self.spacing
        pose = wp.transform(*(float(v) for v in bucket))
        middle = wp.vec3(0.0, *map(float, PROFILE.mean(0)))
        if self.pose is None:
            self.pose = pose
        down = float(wp.transform_point(self.pose, middle)[2] - wp.transform_point(pose, middle)[2])
        sinking = SINKING * elapsed + max(down, 0.0)  # a bucket cutting down drags the sand beside it along
        self._find(q, held, elapsed, sinking)
        wp.launch(bucket_columns, self.raw.shape, inputs=[self.raw, self.load, pose, float(HALF_WIDTH), origin,
                  cell, self.in_bucket, self.plate], device=self.device)
        wp.launch(correct_surface, self.raw.shape, inputs=[self.raw, self.plate, self.in_bucket, self.base, self.empty,
                  self.rest, self.lattice, self.bias, 0.5 * spacing, self.surface], device=self.device)
        self.fill.zero_()
        wp.launch(fill_cavity, len(q), inputs=[q, held, pose, self.low, self.width, (spacing / self.width) ** 3,
                  self.profile, float(HALF_WIDTH), self.fill], device=self.device)
        wp.launch(divide_by_room, self.fill.shape, inputs=[self.room, self.fill], device=self.device)
        wp.launch(load_sheet, self.sheet.shape, inputs=[self.room, self.fill, pose, self.low, self.profile,
                  float(HALF_WIDTH), self.sheet], device=self.device)
        for counter in (self.count, self.loose_count, self.move, self.slide):
            counter.zero_()
        lowest, half_width = self.z0 - 0.05, float(HALF_WIDTH)
        radius = GRAIN_RADIUS * spacing / SPLIT
        wp.launch(list_loose, len(q), inputs=[q, held, self.raw, origin, cell, spacing, lowest, self.loose_count,
                  self.loose], device=self.device)
        self.crowd.zero_()
        wp.launch(count_falling, len(q), inputs=[q, held, self.raw, origin, cell, spacing, lowest, self.crowd],
                  device=self.device)
        lip = wp.vec2(*map(float, PROFILE[-1]))
        wp.launch(scatter_grains, len(q), inputs=[q, self.before, SLOW * elapsed, sinking, held, pose, self.pose,
                  elapsed, self.profile, half_width, lip, radius, self.low, self.fill, self.crowd, self.raw, self.base,
                  origin, cell, spacing, SPLIT, lowest, self.count, self.slide, self.grains], device=self.device)
        wp.launch(furthest_move, len(q), inputs=[q, self.before, self.move], device=self.device)
        self.pose = pose
        for host, array in ((self.host_sheet, self.sheet), (self.host_surface, self.surface),
                            (self.host_grains, self.grains), (self.host_count, self.count),
                            (self.host_loose, self.loose),
                            (self.host_loose_count, self.loose_count), (self.host_move, self.move),
                            (self.host_slide, self.slide)):
            wp.copy(host, array)
        wp.synchronize_stream(self.device)
        soil.height[:] = self.host_surface.numpy()
        loose = min(int(self.host_loose_count.numpy()[0]), len(soil.active))
        soil.active[:] = 0
        soil.active[:loose] = 1
        soil.positions[:loose] = self.host_loose.numpy()[:loose]
        soil.radii[:loose] = 0.5 * spacing
        soil.volumes[:] = 0
        soil.volumes[:loose] = spacing**3
        pieces = SPLIT**3
        drawn = min(int(self.host_count.numpy()[0]), DRAWN // pieces) * pieces
        soil.drawn_grains = self.host_grains.numpy()[:drawn].copy(), np.full(drawn, radius, dtype=np.float32)
        slide = self.host_slide.numpy()[0]
        moved = float(slide[:2] @ self.along) / max(float(slide[2]), 1.0)
        if abs(moved) > RIDING * elapsed:
            self.slid += moved  # the texture goes along with sand that slides out
        soil.load_surface = self._load(self.host_sheet.numpy())
        soil.version += 1
        return float(self.host_move.numpy()[0])

    def _load(self, sheet):
        """The surface of the sand in the bucket: (points, normals, faces, uv in metres), or None without any."""
        points, sand = sheet.reshape(-1, 4)[:, :3], sheet.reshape(-1, 4)[:, 3] > 0
        faces = self.sheet_faces[sand[self.sheet_faces].any(axis=1)]
        if not len(faces):
            return None
        a, b, c = (points[faces[:, k]] for k in range(3))
        weighted, count = np.cross(b - a, c - a), len(points)
        normals = np.stack([np.bincount(faces.ravel(), np.repeat(weighted[:, k], 3), count) for k in range(3)], axis=1)
        used = np.unique(faces)
        normals = normals[used]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        renumber = np.empty(count, dtype=np.int32)
        renumber[used] = np.arange(len(used), dtype=np.int32)
        # The side of a heap takes texture by its height, or it would be stretched from the mouth's edge.
        uv = self.sheet_uv.reshape(*sheet.shape[:2], 2).copy()
        for ring, edge, axis, way in ((0, 1, 0, -1), (-1, -2, 0, 1)):
            uv[ring, :, axis] += way * np.linalg.norm(sheet[ring, :, :3] - sheet[edge, :, :3], axis=-1)
            uv[:, ring, 1] += way * np.linalg.norm(sheet[:, ring, :3] - sheet[:, edge, :3], axis=-1)
        uv[..., 1] -= self.slid
        return points[used], normals.astype(np.float32), renumber[faces], uv.reshape(-1, 2)[used].astype(np.float32)
