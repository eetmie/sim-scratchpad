"""Sand as Newton's implicit MPM continuum, behind the PBD ``Soil`` interface.

``MpmSoil`` keeps the PBD soil's height grid, mesh and grain pool for rendering and replaces only how the
sand moves: every particle is simulated, and each frame is drawn as the bed it forms plus loose grains.
The sand's push on the bucket feeds the same load gate as the PBD solver.
"""

import gc
import math

import numpy as np
import warp as wp
from scipy.ndimage import gaussian_filter

from mpm_skin import HEAP, Skin, inside_steel
from soil import HALF_WIDTH, PROFILE, Soil

VOXEL = 0.015  # 10 mm ran at 0.4x real time on an RTX 5070 laptop; 15 mm at 1.7x with a similar bucket force
SUBSTEP = 1 / 60  # one per control tick; a substep costs more in fixed work than 50 iterations do
PER_VOXEL = 2  # particles per voxel edge
# Rheology solver iterations per substep. The bucket force has not converged: it grows with this (22 N at 50, 34 N at
# 100, 53 N at 200 over the same dig), so scale it against measurements before trusting it.
ITERATIONS = 100
# Sparse grid budgets at 15 mm. Every reserved cell costs time, used or not: digging takes 2000 to 4000 cells and a
# whole flat pit 8500, so there is a solver for each and the sand takes the smallest that leaves room to grow.
MAX_CELLS = (6000, 12000)
ROOM = 1.35  # reserved cells per cell in use; what the sand may spread in one rendered frame
FULL = 0.92  # share of the budget at which a substep is skipped: Newton overruns its buffers past the budget
PLATE = 0.004  # bucket plate half thickness [m]
STILL_POSE = 1e-4  # bucket pose change [m, quaternion] below which the bucket counts as still
REST_SPEED = 0.01  # [m/s] the sand counts as resting when no particle moves faster
APART = 0.85  # particles closer than this share of their spacing are pushed apart
HELD_APART = 1.3  # the same in the bucket. Under load they end up nearer; 1.06 still let 900 ml into 500 ml of space
THIN = 0.008  # [m] a layer thinner than this is drawn with a smoothed outline
APART_PASSES = 2
# The grid's cells are thicker than the steel, so it lets a load sink into the back of the bucket, up to nine times too
# dense. These extra passes on the load alone hold it up, layer by layer from the steel.
HELD_PASSES = 16
PUSH_SPEED = 0.5  # [m/s] most speed those passes give a grain
CREEP = 0.004  # [m/s] sand slower than this stays where it is, as static friction would hold it
FALLING = 0.02  # [m] sand this far above the bed, and not in the bucket, falls freely
PARKED = np.array((0.0, 0.0, 2.0, 0, 0, 0, 1))  # bucket pose 2 m above the world origin, clear of the pit
# Only sand near the bucket or on the move is simulated, in columns one voxel wide; the rest of the pit waits, frozen.
REACH = 0.06  # [m] sand this close to the bucket is awake
AWAKE = 0.25  # [s] a column stays awake this long after its sand last moved
WAKE_SPEED = 0.01  # [m/s] sand faster than this keeps its column awake
LIVE = 2  # columns simulated around an awake one
WALL = 4  # columns around an awake one whose sand is there but cannot move


def bucket_plates(plate=PLATE):
    """Box per profile segment plus two side plates, in the bucket frame: (centre, quaternion xyzw, half extents).

    ``plate`` is the half thickness; the plates grow outward, so the inside of the bucket stays the traced shape.
    """
    from scipy.spatial.transform import Rotation

    plates = []
    for start, end in zip(PROFILE[:-1], PROFILE[1:]):
        along = end - start
        length = float(np.linalg.norm(along))
        angle = math.atan2(along[1], along[0])
        normal = np.array((-math.sin(angle), math.cos(angle)))
        outward = -normal if normal @ (PROFILE.mean(0) - start) > 0 else normal
        centre = (start + end) / 2 + plate * outward  # the inner face stays on the traced profile
        plates.append(((0.0, *centre), Rotation.from_euler("x", angle).as_quat(),
                       (HALF_WIDTH + 2 * plate, length / 2 + plate, plate)))
    low, high = PROFILE.min(0), PROFILE.max(0)
    for side in (-1, 1):
        # shortcut: a rectangle, so it also closes the corner above the mouth; use the traced polygon for real work.
        plates.append(((side * (HALF_WIDTH + plate), *(low + high) / 2), (0, 0, 0, 1), (plate, *(high - low) / 2)))
    return plates


def one_way_in_kernel():
    """Warp kernel that lets sand in and out of the bucket only over its open mouth.

    The steel is thinner than a grid cell, so the solver's own push-out sends a grain that got past the middle of a
    plate out the far side: over half of a scoop came up through the bucket's floor. Following each grain in the
    bucket's frame shows where it crossed, and one that went through steel returns to the face it came from.
    """
    corners = len(PROFILE)
    half_width = float(HALF_WIDTH)
    outer = 2.0 * PLATE + 0.001  # the plates grow outward by their whole thickness

    @wp.func
    def in_profile(profile: wp.array[wp.vec2], p: wp.vec2):
        hit = int(0)
        for k in range(corners):
            a = wp.vec2(profile[k])
            b = wp.vec2(profile[(k + 1) % corners])
            if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                hit = 1 - hit
        return hit

    @wp.func
    def over_mouth(profile: wp.array[wp.vec2], start: wp.vec3, end: wp.vec3):
        first = wp.vec2(profile[0])
        mouth = wp.vec2(profile[corners - 1]) - first
        a = wp.vec2(start[1], start[2]) - first
        step = wp.vec2(end[1], end[2]) - wp.vec2(start[1], start[2])
        turn = step[0] * mouth[1] - step[1] * mouth[0]
        if wp.abs(turn) < 1.0e-12:
            return False
        t = -(a[0] * mouth[1] - a[1] * mouth[0]) / turn
        u = -(a[0] * step[1] - a[1] * step[0]) / turn
        x = start[0] + t * (end[0] - start[0])
        return t >= 0.0 and t <= 1.0 and u >= 0.0 and u <= 1.0 and wp.abs(x) <= half_width

    @wp.kernel
    def one_way_in(profile: wp.array[wp.vec2], centre: wp.vec2, bucket: int, body_q: wp.array[wp.transform],
                   body_qd: wp.array[wp.spatial_vector], q: wp.array[wp.vec3], qd: wp.array[wp.vec3],
                   inside: wp.array[int], last: wp.array[wp.vec3]):
        i = wp.tid()
        pose = body_q[bucket]
        local = wp.transform_point(wp.transform_inverse(pose), q[i])
        now = int(0)
        if wp.abs(local[0]) <= half_width:
            now = in_profile(profile, wp.vec2(local[1], local[2]))
        if now != inside[i] and not over_mouth(profile, last[i], local):
            now = inside[i]
            x = local[0]
            p = wp.vec2(local[1], local[2])
            best = float(1.0e9)
            foot = wp.vec2(p[0], p[1])
            normal = wp.vec2(0.0, 0.0)  # into the bucket
            for k in range(corners - 1):
                start = wp.vec2(profile[k])
                along = wp.vec2(profile[k + 1]) - start
                point = start + wp.clamp(wp.dot(p - start, along) / wp.dot(along, along), 0.0, 1.0) * along
                if wp.length(p - point) < best:
                    best = wp.length(p - point)
                    foot = point
                    normal = wp.normalize(wp.vec2(-along[1], along[0]))
                    if wp.dot(centre - point, normal) < 0.0:
                        normal = -normal
            if now == 1:
                x = wp.clamp(x, -half_width + 0.001, half_width - 0.001)
                if in_profile(profile, p) == 0:
                    p = foot + 0.001 * wp.normalize(centre - foot)
            elif wp.abs(last[i][0]) > half_width or half_width - wp.abs(x) < best:
                x = wp.sign(x) * (half_width + outer)  # came through a side plate
            else:
                p = foot - outer * normal
            local = wp.vec3(x, p[0], p[1])
            q[i] = wp.transform_point(pose, local)
            twist = body_qd[bucket]
            arm = q[i] - wp.transform_get_translation(pose)
            qd[i] = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), arm)  # ride with the steel
        inside[i] = now
        last[i] = local

    return one_way_in, wp.array(PROFILE, dtype=wp.vec2), wp.vec2(*map(float, PROFILE.mean(0)))


@wp.kernel
def _set_bucket(target_q: wp.array[wp.transform], target_qd: wp.array[wp.spatial_vector], bucket: int,
                body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector]):
    body_q[bucket] = target_q[0]
    body_qd[bucket] = target_qd[0]


@wp.kernel
def _sum_bucket_impulse(impulses: wp.array[wp.vec3], points: wp.array[wp.vec3], colliders: wp.array[int],
                        bucket: int, total: wp.array[wp.vec3]):
    i = wp.tid()
    if colliders[i] == bucket:
        wp.atomic_add(total, 0, impulses[i])
        wp.atomic_add(total, 1, wp.cross(points[i], impulses[i]))  # about the fixed world origin, as the PBD soil


@wp.kernel
def _separate(grid: wp.uint64, q: wp.array[wp.vec3], spacing: float, held: wp.array[int], only_held: int,
              mass: wp.array[float],
              shift: wp.array[wp.vec3]):
    """Push overlapping particles apart, half the overlap each.

    The solver only stops the flow from compressing sand any further; nothing undoes overlaps, so a carried load slowly
    collapsed into a few clumps (347 ml in the space of 42 ml).
    """
    i = wp.hash_grid_point_id(grid, wp.tid())
    if mass[i] == 0.0 or (only_held == 1 and held[i] == 0):  # frozen, or not this pass's business
        shift[i] = wp.vec3(0.0)
        return
    x = q[i]
    total = wp.vec3(0.0)
    count = float(0.0)
    for j in wp.hash_grid_query(grid, x, HELD_APART * spacing):
        if j != i:
            # a load presses on the heap over the mouth too; the bucket's plates are thicker than this reach
            distance = spacing * wp.where(held[i] + held[j] > 0, HELD_APART, APART)
            away = x - q[j]
            gap = wp.length(away)
            if gap < distance:
                if gap < 1.0e-6:  # one on top of the other: any direction, opposite for the two
                    state = wp.rand_init(wp.min(i, j), wp.max(i, j))
                    away = wp.sample_unit_sphere_surface(state) * wp.where(i < j, 1.0, -1.0)
                else:
                    away = away / gap
                total += 0.5 * (distance - gap) * away
                count += 1.0
    shift[i] = total / wp.max(1.0, 0.5 * count)


@wp.kernel
def _shift(shift: wp.array[wp.vec3], q: wp.array[wp.vec3]):
    i = wp.tid()
    q[i] = q[i] + shift[i]


@wp.kernel
def _shift_load(shift: wp.array[wp.vec3], held: wp.array[int], bucket: int, body_q: wp.array[wp.transform],
                profile: wp.array[wp.vec2], q: wp.array[wp.vec3]):
    """Move the load, but not into the steel."""
    i = wp.tid()
    if held[i] != 0:
        q[i] = inside_steel(q[i] + shift[i], body_q[bucket], profile, float(HALF_WIDTH), 0.001)


@wp.kernel
def _load_speed(held: wp.array[int], before: wp.array[wp.vec3], q: wp.array[wp.vec3], dt: float,
                qd: wp.array[wp.vec3]):
    """What held the load up in position also stops its fall."""
    i = wp.tid()
    if held[i] != 0:
        push = (q[i] - before[i]) / dt
        qd[i] = qd[i] + push * wp.min(1.0, PUSH_SPEED / wp.max(wp.length(push), 1.0e-6))


@wp.kernel
def _wake_moving(q: wp.array[wp.vec3], start: wp.array[wp.vec3], held: wp.array[int], origin: float, column: float,
                 dt: float, awake: wp.array2d[float]):
    """Keep the columns under moving sand awake."""
    p = wp.tid()
    if held[p] == 0 and wp.length(q[p] - start[p]) > WAKE_SPEED * dt:
        i = wp.clamp(int((q[p][0] - origin) / column), 0, awake.shape[1] - 1)
        j = wp.clamp(int((q[p][1] - origin) / column), 0, awake.shape[0] - 1)
        wp.atomic_max(awake, j, i, AWAKE)


@wp.kernel
def _wake_near_bucket(surface: wp.array2d[float], cell: float, origin: float, column: float, dt: float, bucket: int,
                      body_q: wp.array[wp.transform], low: wp.vec3, high: wp.vec3, awake: wp.array2d[float]):
    j, i = wp.tid()
    x, y = origin + (float(i) + 0.5) * column, origin + (float(j) + 0.5) * column
    si = wp.clamp(int((x - origin) / cell), 0, surface.shape[1] - 1)
    sj = wp.clamp(int((y - origin) / cell), 0, surface.shape[0] - 1)
    local = wp.transform_point(wp.transform_inverse(body_q[bucket]), wp.vec3(x, y, surface[sj, si]))
    nearest = wp.vec3(wp.clamp(local[0], low[0], high[0]), wp.clamp(local[1], low[1], high[1]),
                      wp.clamp(local[2], low[2], high[2]))
    if wp.length(local - nearest) < REACH:
        awake[j, i] = AWAKE
    else:
        awake[j, i] = wp.max(awake[j, i] - dt, 0.0)


@wp.kernel
def _grow_region(awake: wp.array2d[float], region: wp.array2d[int]):
    """0 frozen, 1 wall, 2 simulated."""
    j, i = wp.tid()
    result = int(0)
    for dj in range(-WALL, WALL + 1):
        for di in range(-WALL, WALL + 1):
            jj, ii = j + dj, i + di
            if jj >= 0 and ii >= 0 and jj < awake.shape[0] and ii < awake.shape[1] and awake[jj, ii] > 0.0:
                result = wp.max(result, wp.where(wp.max(wp.abs(dj), wp.abs(di)) <= LIVE, 2, 1))
    region[j, i] = result


@wp.kernel
def _freeze_far(q: wp.array[wp.vec3], held: wp.array[int], region: wp.array2d[int], origin: float, column: float,
                lowest: float,
                density: wp.array[float], volume: float, qd: wp.array[wp.vec3], gradient: wp.array[wp.mat33],
                flags: wp.array[int], material_flags: wp.array[int], densities: wp.array[float],
                masses: wp.array[float]):
    """Sand of no density is a fixed wall to the solver; inactive sand does not reach its grid at all."""
    p = wp.tid()
    i = wp.clamp(int((q[p][0] - origin) / column), 0, region.shape[1] - 1)
    j = wp.clamp(int((q[p][1] - origin) / column), 0, region.shape[0] - 1)
    state = wp.where(held[p] != 0, 2, region[j, i])
    edge = origin + float(region.shape[0]) * column
    if wp.min(q[p][0], q[p][1]) < origin or wp.max(q[p][0], q[p][1]) > edge or q[p][2] < lowest:
        state = 0  # spilled past the ground mesh: it would fall forever and stretch the sparse grid with it
    if state < 2:
        qd[p] = wp.vec3(0.0)
        gradient[p] = wp.mat33(0.0)
    flags[p] = wp.where(state > 0, 1, 0)  # ParticleFlags.ACTIVE
    material_flags[p] = flags[p]
    densities[p] = wp.where(state == 2, density[0], 0.0)
    masses[p] = densities[p] * volume


@wp.kernel
def _count_cells(q: wp.array[wp.vec3], flags: wp.array[int], origin: wp.vec3, voxel: float,
                 occupied: wp.array3d[int], count: wp.array[int]):
    p = wp.tid()
    if flags[p] == 0:
        return
    at = (q[p] - origin) / voxel
    k = wp.clamp(int(at[2]), 0, occupied.shape[0] - 1)
    j = wp.clamp(int(at[1]), 0, occupied.shape[1] - 1)
    i = wp.clamp(int(at[0]), 0, occupied.shape[2] - 1)
    if wp.atomic_max(occupied, k, j, i, 1) == 0:
        wp.atomic_add(count, 0, 1)


@wp.kernel
def _hold_if_full(count: wp.array[int], limit: int, peak: wp.array[int], flags: wp.array[int],
                  material_flags: wp.array[int]):
    """Take the sand out of a substep it has no room for; the next frame runs on a larger grid."""
    p = wp.tid()
    if p == 0:
        peak[0] = wp.max(peak[0], count[0])
    if count[0] > limit and p >= 64:  # an empty grid is no grid
        flags[p] = 0
        material_flags[p] = 0


def free_sand_kernel():
    """Warp kernel for the sand the grid handles badly: let airborne sand fall, and keep resting sand still.

    Grid cells are thicker than the bucket's steel, so sand under the bucket was carried along by the load above the
    plate. And the solver leaves a bed creeping at under a millimetre per second, which slowly sank the whole pit.
    """
    half_width = float(HALF_WIDTH)

    @wp.kernel
    def free_sand(surface: wp.array2d[float], origin: float, cell: float, dt: float, bucket: int,
                  profile: wp.array[wp.vec2], body_q: wp.array[wp.transform], held: wp.array[int],
                  mass: wp.array[float], start_q: wp.array[wp.vec3], start_qd: wp.array[wp.vec3], q: wp.array[wp.vec3],
                  qd: wp.array[wp.vec3]):
        p = wp.tid()
        x = q[p]
        if wp.length(x - start_q[p]) < CREEP * dt:
            q[p] = start_q[p]
            qd[p] = wp.vec3(0.0)
            return
        if held[p] != 0 or mass[p] == 0.0:
            return
        i = wp.clamp(int((x[0] - origin) / cell), 0, surface.shape[1] - 1)
        j = wp.clamp(int((x[1] - origin) / cell), 0, surface.shape[0] - 1)
        if x[2] < surface[j, i] + FALLING:
            return
        local = wp.transform_point(wp.transform_inverse(body_q[bucket]), start_q[p])
        first, last = wp.vec2(profile[0]), wp.vec2(profile[profile.shape[0] - 1])
        along = wp.normalize(last - first)
        offset = wp.vec2(local[1], local[2]) - first
        out = wp.dot(offset, wp.vec2(-along[1], along[0]))
        across = wp.dot(offset, along)
        if wp.abs(local[0]) < half_width + 0.004 and out > -0.01 and out < HEAP and across > 0.0 and (
                across < wp.length(last - first)):
            return  # heaped over the mouth, resting on the load
        velocity = start_qd[p] + wp.vec3(0.0, 0.0, -9.81 * dt)
        qd[p] = velocity
        q[p] = start_q[p] + dt * velocity

    return free_sand


def record(device, step):
    """Record ``step`` as a CUDA graph without running it.

    Garbage collection waits until the end: freeing an older soil's arrays in the middle breaks the recording.
    """
    collecting = gc.isenabled()
    gc.disable()
    try:
        with wp.ScopedCapture(device=device) as capture:
            step()
    finally:
        if collecting:
            gc.enable()
    return capture.graph


class MpmSoil(Soil):
    """Newton implicit MPM sand in the pit, with the bucket as a kinematic collider and the floor below as a mesh."""

    def __init__(self, config=None, device="cuda:0"):
        if not wp.get_device(device).is_cuda:
            raise ValueError("The MPM soil needs a CUDA device")
        self.voxel = VOXEL
        self.spacing = VOXEL / PER_VOXEL
        self.solver = None
        self._live = False  # Soil.__init__ resets the default block; create_soil then resets the real pit
        super().__init__(config, device)
        self._live = True

    def enable_bucket_impulse(self, bulk_density):
        super().enable_bucket_impulse(bulk_density)
        if self.solver is not None:
            self.density.fill_(self.bulk_density)

    def reset(self, top=0.015, stamp=None):
        super().reset(top, stamp)
        if self._live:
            self._build()
            self.initial_volume = self.volume()
            filled = self.height.copy()
            self.skin = Skin(self, self.spacing, self.model.particle_count)
            self._settle()
            self.skin.calibrate(self.state.particle_q, self.was_inside, filled)
            self.skin.draw(self.state.particle_q, self.was_inside, PARKED)

    def _settle(self, seconds=4.0):
        """Let a fresh fill come to rest with the bucket parked high above it, as the PBD reset relaxes its bed."""
        for _ in range(int(seconds * 60)):
            self.step(PARKED, 1 / 60)
            self.draw()
            if self.resting:
                break
        self.awake.zero_()
        self.previous_pose = None
        self._still = 0
        self.resting = False
        self.bucket_impulse.zero_()

    def _fill_points(self):
        """Particle positions filling the sand below ``height``."""
        spacing, c = self.spacing, self.cfg
        rng = np.random.default_rng(0)
        # One lattice at the particle spacing over the sand, so each particle stands for exactly spacing³ of it.
        rows, cols = np.nonzero(self.height - self.base > 0)
        low = np.array((self.cx[rows, cols].min(), self.cy[rows, cols].min(), self.base[rows, cols].min())) - c.cell / 2
        high = np.array((self.cx[rows, cols].max(), self.cy[rows, cols].max(), self.height.max())) + c.cell / 2
        axes = [np.arange(lo + spacing / 2, hi, spacing) for lo, hi in zip(low, high)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        ix = np.clip(((points[:, 0] - self.origin) / c.cell).astype(int), 0, self.n - 1)
        iy = np.clip(((points[:, 1] - self.origin) / c.cell).astype(int), 0, self.n - 1)
        points = points[(self.base[iy, ix] < points[:, 2]) & (points[:, 2] < self.height[iy, ix])]
        return points + rng.uniform(-0.25, 0.25, points.shape) * spacing

    def _build(self):
        """Fill the sand below ``height`` with particles and record one substep as a CUDA graph."""
        import newton
        from newton.solvers import SolverImplicitMPM

        # shortcut: the model is rebuilt on every reset (about a second); keep it and move the particles
        # if resets get frequent.
        spacing, c = self.spacing, self.cfg
        points = self._fill_points()
        density = self.bulk_density or 1500.0

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_particles(pos=points.tolist(), vel=[(0.0, 0.0, 0.0)] * len(points),
                              mass=[density * spacing**3] * len(points), radius=[spacing / 2] * len(points))
        # The hard support everywhere: pit floor, wooden lip, carpet and the objects raised into it.
        vertices = np.column_stack((self.cx.ravel(), self.cy.ravel(), self.base.ravel()))
        ground = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6)
        builder.add_shape_mesh(body=-1, mesh=newton.Mesh(vertices, self.triangles.ravel()), cfg=ground)
        self.bucket_body = builder.add_body(is_kinematic=True, label="bucket")
        steel = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.4)
        for centre, quaternion, extent in bucket_plates():
            builder.add_shape_box(self.bucket_body, cfg=steel,
                                  xform=wp.transform(tuple(float(v) for v in centre), wp.quat(*map(float, quaternion))),
                                  hx=float(extent[0]), hy=float(extent[1]), hz=float(extent[2]))
        self.model = builder.finalize(device=self.device)
        self.model.mpm.friction.fill_(math.tan(math.radians(c.repose)))
        # shortcut: cohesion, settling and the PBD friction setting do not map onto this material; only the repose does.

        self.solvers = {}
        for cells in MAX_CELLS:
            config = SolverImplicitMPM.Config()
            config.voxel_size = self.voxel
            config.max_iterations = ITERATIONS
            config.tolerance = 1.0e-4
            # A fixed grid spans only the initial fill: sand lifted out of it lost its collisions and went to NaN.
            config.grid_type = "sparse"
            config.max_active_cell_count = cells
            config.max_lower_node_count = 64  # blocks of 1.9 m; the default allows for one or two and spill needs more
            # A solver allocates its grid around the active sand, and the whole pit would not fit the small ones.
            flags = np.ones(len(points), dtype=np.int32)
            flags[cells // 2:] = cells == max(MAX_CELLS)
            self.model.particle_flags.assign(flags)
            self.solvers[cells] = SolverImplicitMPM(self.model, config)
        self.model.particle_flags.fill_(1)
        for solver in self.solvers.values():  # inactive sand was given no volume
            solver._mpm_model.material_particle_volume.fill_(spacing**3)
        self.cells = max(self.solvers)
        self.solver = self.solvers[self.cells]
        self.state = self.model.state()
        self.bucket_collider = int(np.flatnonzero(self.solver.collider_body_index.numpy() == self.bucket_body)[0])
        self.target_q = wp.zeros(1, dtype=wp.transform, device=self.device)
        self.target_qd = wp.zeros(1, dtype=wp.spatial_vector, device=self.device)
        self.was_inside = wp.zeros(self.model.particle_count, dtype=int, device=self.device)
        self.in_bucket = wp.zeros(self.model.particle_count, dtype=wp.vec3, device=self.device)  # bucket frame
        self.shift = wp.zeros(self.model.particle_count, dtype=wp.vec3, device=self.device)
        self.apart = wp.HashGrid(128, 128, 64, device=self.device)
        self.apart.reserve(self.model.particle_count)
        self.before_push = wp.zeros_like(self.shift)
        self.start_q = wp.zeros_like(self.shift)
        self.start_qd = wp.zeros_like(self.shift)
        self.density = wp.full(1, density, dtype=float, device=self.device)
        columns = math.ceil(self.n * self.cfg.cell / self.voxel)
        self.awake = wp.full((columns, columns), AWAKE, dtype=float, device=self.device)  # a fresh fill settles first
        self.cell_peak = wp.zeros(1, dtype=int, device=self.device)
        self.occupied = wp.zeros((64, columns, columns), dtype=int, device=self.device)  # about a metre high
        self.cell_count = wp.zeros(1, dtype=int, device=self.device)
        self.region = wp.zeros((columns, columns), dtype=int, device=self.device)
        self._one_way_in = one_way_in_kernel()
        self._free_sand = free_sand_kernel()
        self._graphs = {}
        self._still = 0
        self._pending = 0.0  # simulated time since the last draw
        self._moved = False
        self.particle_volume = spacing**3

    def _choose_awake(self, dt):
        state, column, solver_model = self.state, self.voxel, self.solver._mpm_model
        low = wp.vec3(-HALF_WIDTH, *map(float, PROFILE.min(0)))
        high = wp.vec3(HALF_WIDTH, *map(float, PROFILE.max(0)))
        wp.launch(_wake_near_bucket, self.awake.shape, inputs=[self.skin.surface, self.cfg.cell, self.origin, column,
                  dt, self.bucket_body, state.body_q, low, high, self.awake], device=self.device)
        wp.launch(_wake_moving, self.model.particle_count, inputs=[state.particle_q, self.start_q, self.was_inside,
                  self.origin, column, dt, self.awake], device=self.device)
        wp.launch(_grow_region, self.region.shape, inputs=[self.awake, self.region], device=self.device)
        # Newton has no public way to change these between steps without reading them back to the host.
        wp.launch(_freeze_far, self.model.particle_count, inputs=[state.particle_q, self.was_inside, self.region,
                  self.origin, column, self.skin.z0 - 0.05, self.density, self.particle_volume, state.particle_qd,
                  state.mpm.particle_qd_grad, solver_model.particle_flags, solver_model.material_particle_flags,
                  solver_model.particle_density, self.model.particle_mass], device=self.device)
        self.occupied.zero_()
        self.cell_count.zero_()
        wp.launch(_count_cells, self.model.particle_count, inputs=[state.particle_q, solver_model.particle_flags,
                  wp.vec3(self.origin, self.origin, self.skin.z0), column, self.occupied, self.cell_count],
                  device=self.device)
        wp.launch(_hold_if_full, self.model.particle_count, inputs=[self.cell_count, int(FULL * self.cells),
                  self.cell_peak, solver_model.particle_flags, solver_model.material_particle_flags],
                  device=self.device)

    def _substep(self, dt):
        state = self.state
        wp.launch(_set_bucket, 1, inputs=[self.target_q, self.target_qd, self.bucket_body, state.body_q, state.body_qd],
                  device=self.device)
        self._choose_awake(dt)
        wp.copy(self.start_q, state.particle_q)
        wp.copy(self.start_qd, state.particle_qd)
        self.solver.step(state, state, None, None, dt)
        kernel, profile, centre = self._one_way_in
        wp.launch(self._free_sand, self.model.particle_count, inputs=[self.skin.raw, self.origin, self.cfg.cell, dt,
                  self.bucket_body, profile, state.body_q, self.was_inside, self.model.particle_mass, self.start_q,
                  self.start_qd, state.particle_q, state.particle_qd], device=self.device)
        self.solver.project_outside(state, state, dt)
        reach = max(APART, HELD_APART) * self.spacing
        for _ in range(APART_PASSES):
            self.apart.build(state.particle_q, reach)
            wp.launch(_separate, self.model.particle_count, inputs=[self.apart.id, state.particle_q,
                      self.spacing, self.was_inside, 0, self.model.particle_mass, self.shift], device=self.device)
            wp.launch(_shift, self.model.particle_count, inputs=[self.shift, state.particle_q], device=self.device)
        wp.copy(self.before_push, state.particle_q)
        for k in range(HELD_PASSES):
            if k % 4 == 0:
                self.apart.build(state.particle_q, reach)
            wp.launch(_separate, self.model.particle_count, inputs=[self.apart.id, state.particle_q,
                      self.spacing, self.was_inside, 1, self.model.particle_mass, self.shift], device=self.device)
            wp.launch(_shift_load, self.model.particle_count, inputs=[self.shift, self.was_inside, self.bucket_body,
                      state.body_q, self.skin.profile, state.particle_q], device=self.device)
        wp.launch(_load_speed, self.model.particle_count, inputs=[self.was_inside, self.before_push, state.particle_q,
                  dt, state.particle_qd], device=self.device)
        wp.launch(kernel, self.model.particle_count, inputs=[profile, centre, self.bucket_body, state.body_q,
                  state.body_qd, state.particle_q, state.particle_qd, self.was_inside, self.in_bucket],
                  device=self.device)
        impulses, points, colliders = self.solver.collect_collider_impulses(state)
        wp.launch(_sum_bucket_impulse, len(colliders), inputs=[impulses, points, colliders, self.bucket_collider,
                  self.bucket_impulse], device=self.device)

    def step(self, pose, dt):
        """Advance the sand to the bucket pose (xyz + xyzw) at the end of this interval."""
        if dt <= 0:
            return
        from scipy.spatial.transform import Rotation, Slerp

        pose = np.asarray(pose, dtype=np.float64)
        start = pose if self.previous_pose is None else self.previous_pose
        # the live pose jitters by float noise; a tenth of a millimetre (or 1e-4 in the quaternion) is not a move
        moved = bool(np.abs(pose - start).max() > STILL_POSE)
        if self.resting and not moved:
            return  # nothing pushes the sand, so it stays where it settled
        count = max(1, round(dt / SUBSTEP))
        h = dt / count
        key = self.cells, round(h, 9)
        graph = self._graphs.get(key)
        if graph is None:
            graph = self._graphs[key] = record(self.device, lambda: self._substep(h))
        rotations = Slerp((0.0, 1.0), Rotation.from_quat((start[3:], pose[3:])))(np.arange(count + 1) / count)
        positions = start[:3] + np.outer(np.arange(count + 1) / count, pose[:3] - start[:3])
        for k in range(count):
            linear = (positions[k + 1] - positions[k]) / h
            angular = (rotations[k + 1] * rotations[k].inv()).as_rotvec() / h
            self.target_q.assign(np.array([(*positions[k + 1], *rotations[k + 1].as_quat())], np.float32))
            self.target_qd.assign(np.array([(*linear, *angular)], np.float32))
            wp.capture_launch(graph)
        self.previous_pose = pose.copy()
        self._pending += dt
        self._moved |= moved

    def draw(self):
        """Copy the particles back once per rendered frame: draw them as bed and grains and decide whether they rest."""
        if not self._pending:
            return
        self.solver.check_sparse_grid_rebuild_status()  # raises if the sand outgrew MAX_CELLS
        # particle_qd keeps stale values on settled particles, so measure how far they actually moved
        self.speed = speed = self.skin.draw(self.state.particle_q, self.was_inside, self.previous_pose,
                               self._pending) / self._pending
        self._pick_solver()
        self._still = 0 if self._moved or speed > REST_SPEED else self._still + 1
        self.resting = self._still >= 3
        self._pending, self._moved = 0.0, False

    def _pick_solver(self):
        """Take the solver with the smallest grid that fits the sand now in motion."""
        self.cells_used = int(self.cell_peak.numpy()[0])
        self.cell_peak.zero_()
        if self.cells_used > FULL * max(self.solvers):
            raise RuntimeError(f"The moving sand fills {self.cells_used} grid cells; raise soil_mpm.MAX_CELLS")
        fits = [cells for cells in self.solvers if self.cells_used * ROOM < cells]
        cells = min(fits, default=max(self.solvers))
        if cells != self.cells:
            self.cells, self.solver = cells, self.solvers[cells]

    def render_height(self, height=None, *, window=None):
        """The skin has already smoothed the bed on the GPU, so skip the PBD soil's median filter.

        Only the edge of a thin layer needs work: it dips under the floor there, so that its outline is where the two
        meet and not the sawtooth of the grid.
        """
        window = np.s_[:, :] if window is None else window
        height = self.height if height is None else np.asarray(height, dtype=np.float32)
        height, base = height[window], self.base[window]
        thick = height - base
        edge = gaussian_filter(np.where(thick > 1e-6, np.minimum(thick, 2 * THIN), -0.5 * THIN), 1.0)
        return np.where(thick < THIN, base + np.minimum(edge, THIN), height).astype(np.float32)

    def volume(self):
        """Bulk volume of all particles [m^3]; it does not change, as no particle is ever created or removed."""
        return self.model.particle_count * self.particle_volume if self.solver is not None else super().volume()

    def volume_inside(self, low, high):
        """Bulk volume of the particles in an upright box [m^3]; the drawn bed lies a few millimetres above them."""
        points = self.state.particle_q.numpy()
        return float(np.all((points > low) & (points < high), axis=1).sum() * self.particle_volume)
