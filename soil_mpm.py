"""Sand as Newton's implicit MPM continuum, behind the PBD ``Soil`` interface.

``MpmSoil`` keeps the PBD soil's height grid, mesh and grain pool for rendering and replaces only how the
sand moves: every particle is simulated, and each frame is drawn as the bed it forms plus loose grains.
The sand's push on the bucket feeds the same load gate as the PBD solver.
"""

import math

import numpy as np
import warp as wp

from soil import HALF_WIDTH, PROFILE, Soil

VOXEL = 0.015  # 10 mm ran at 0.4x real time on an RTX 5070 laptop; 15 mm at 1.7x with a similar bucket force
SUBSTEP = 0.0075  # halving the substeps of a 30 ms frame halved the bucket force in the probe
PER_VOXEL = 2  # particles per voxel edge
ITERATIONS = 50  # rheology solver iterations per substep
MAX_CELLS = 20000  # sparse grid budget at 15 mm; every reserved cell costs time, and a flat pit fills about 8000
PLATE = 0.004  # bucket plate half thickness [m]
STILL_POSE = 1e-4  # bucket pose change [m, quaternion] below which the bucket counts as still
REST_SPEED = 0.01  # [m/s] the sand counts as resting when no particle moves faster
SKIN_COLUMN = 0.012  # [m] bed columns the particles are binned into for drawing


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


def keep_in_kernel():
    """Warp kernel that moves sand which was inside the bucket and slipped through its steel back to the inner face.

    The steel is thinner than a grid cell, so the solver's own push-out sends a grain that got past the middle of a
    plate out the far side. Remembering which side each grain was on is the usual cure.
    """
    corners = len(PROFILE)
    half_width = float(HALF_WIDTH)

    @wp.func
    def in_profile(profile: wp.array[wp.vec2], p: wp.vec2):
        hit = int(0)
        for k in range(corners):
            a = wp.vec2(profile[k])
            b = wp.vec2(profile[(k + 1) % corners])
            if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                hit = 1 - hit
        return hit

    @wp.kernel
    def keep_in(profile: wp.array[wp.vec2], centre: wp.vec2, bucket: int, body_q: wp.array[wp.transform],
                body_qd: wp.array[wp.spatial_vector], q: wp.array[wp.vec3], qd: wp.array[wp.vec3],
                inside: wp.array[int]):
        i = wp.tid()
        pose = body_q[bucket]
        twist = body_qd[bucket]
        local = wp.transform_point(wp.transform_inverse(pose), q[i])
        p = wp.vec2(local[1], local[2])
        now = int(0)
        if wp.abs(local[0]) <= half_width:
            now = in_profile(profile, p)
        if inside[i] == 1 and now == 0:
            first = wp.vec2(profile[0])
            last = wp.vec2(profile[corners - 1])
            mouth = wp.vec2(-(last[1] - first[1]), last[0] - first[0])
            # over the open mouth is a fair way out; anything else went through steel
            if wp.dot(p - first, mouth) * wp.dot(centre - first, mouth) > 0.0:
                x = wp.clamp(local[0], -half_width + 0.001, half_width - 0.001)
                if in_profile(profile, p) == 0:
                    best = float(1.0e9)
                    foot = p
                    for k in range(corners - 1):
                        start = wp.vec2(profile[k])
                        along = profile[k + 1] - start
                        point = start + wp.clamp(wp.dot(p - start, along) / wp.dot(along, along), 0.0, 1.0) * along
                        if wp.length(p - point) < best:
                            best = wp.length(p - point)
                            foot = point
                    p = foot + 0.001 * wp.normalize(centre - foot)
                q[i] = wp.transform_point(pose, wp.vec3(x, p[0], p[1]))
                arm = q[i] - wp.transform_get_translation(pose)
                qd[i] = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), arm)  # ride with the steel
                now = 1
        inside[i] = now

    return keep_in, wp.array(PROFILE, dtype=wp.vec2), wp.vec2(*map(float, PROFILE.mean(0)))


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


def skin(soil, points, spacing, column=SKIN_COLUMN):
    """Show MPM particles through the demo's sand surface: the bed as its height field, the rest as grains.

    A particle belongs to the bed if sand reaches it from the pit floor without a gap. The bucket's
    plates leave such a gap, so its load and anything falling are drawn as loose grains.
    Writes ``soil.height``, ``active``, ``positions``, ``radii`` and ``volumes`` and bumps ``version``.
    """
    from scipy.ndimage import map_coordinates

    from scene_sand import DEPTH, PIT_CENTER, PIT_SIZE, local_xy, rim_height

    pit = getattr(soil, "_pit_mask", None)
    if pit is None:
        pit = soil._pit_mask = (np.abs(local_xy(np.dstack((soil.cx, soil.cy)))) < PIT_SIZE / 2).all(axis=2)
    ys, xs = np.nonzero(pit)
    x0, y0 = soil.cx[ys.min(), xs.min()], soil.cy[ys.min(), xs.min()]
    floor = float(rim_height(PIT_CENTER)) - DEPTH
    shape = (int((soil.cy[ys.max(), 0] - y0) / column) + 3, int((soil.cx[0, xs.max()] - x0) / column) + 3)
    ix = np.floor((points[:, 0] - x0) / column + 0.5).astype(int)
    iy = np.floor((points[:, 1] - y0) / column + 0.5).astype(int)
    cx = np.clip(((points[:, 0] - soil.origin) / soil.cfg.cell).astype(int), 0, soil.n - 1)
    cy = np.clip(((points[:, 1] - soil.origin) / soil.cfg.cell).astype(int), 0, soil.n - 1)
    # layers count up from the floor under each particle: the pit floor follows the sloping rim
    iz = np.floor((points[:, 2] - soil.plain[cy, cx]) / (1.5 * spacing)).astype(int)  # thinner than a plate's gap
    iz = np.maximum(iz, 0)  # a particle pressed a little into the floor still rests on it
    inside = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0]) & (iz >= 0) & (iz < 64)
    occupied = np.zeros((*shape, 64), bool)
    occupied[iy[inside], ix[inside], iz[inside]] = True
    top = np.cumprod(occupied, axis=2).sum(axis=2)
    bed = inside.copy()
    bed[inside] = iz[inside] < top[iy[inside], ix[inside]]
    height = np.full(shape, floor + 0.005, np.float32)  # an emptied column shows the pit floor
    np.maximum.at(height, (iy[bed], ix[bed]), points[bed, 2] + spacing / 2)
    window = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    coordinates = np.array(((soil.cy[window] - y0) / column, (soil.cx[window] - x0) / column))
    surface = map_coordinates(height, coordinates, order=1, mode="nearest")
    soil.height[window] = np.where(pit[window], np.maximum(surface, soil.base[window] + 0.005), soil.height[window])
    soil.version += 1
    loose = np.flatnonzero(~bed & (points[:, 2] > floor))
    share = len(loose) // len(soil.active) + 1
    if share > 1:  # the grain pool is bounded; draw an even sample
        loose = loose[::share]
    soil.active[:] = 0
    soil.active[: len(loose)] = 1
    soil.positions[: len(loose)] = points[loose]
    soil.radii[: len(loose)] = 0.8 * spacing
    soil.volumes[:] = 0
    soil.volumes[: len(loose)] = share * spacing**3  # each drawn grain stands for the ones skipped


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
            self.model.particle_mass.fill_(self.bulk_density * self.spacing**3)

    def reset(self, top=0.015, stamp=None):
        super().reset(top, stamp)
        if self._live:
            self._build()
            self.initial_volume = self.volume()
            self._points = self.state.particle_q.numpy()
            skin(self, self._points, self.spacing)
            self._settle()

    def _settle(self, seconds=4.0):
        """Let a fresh fill come to rest with the bucket parked high above it, as the PBD reset relaxes its bed."""
        parked = np.array((0.0, 0.0, 2.0, 0, 0, 0, 1))  # 2 m above the world origin, clear of the pit
        for _ in range(int(seconds * 60)):
            self.step(parked, 1 / 60)
            self.draw()
            if self.resting:
                break
        self.previous_pose = None
        self._still = 0
        self.resting = False
        self.bucket_impulse.zero_()

    def _build(self):
        """Fill the sand below ``height`` with particles and record one substep as a CUDA graph."""
        import newton
        from newton.solvers import SolverImplicitMPM

        # shortcut: the model is rebuilt on every reset (about a second); keep it and move the particles
        # if resets get frequent.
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
        points += rng.uniform(-0.25, 0.25, points.shape) * spacing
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

        config = SolverImplicitMPM.Config()
        config.voxel_size = self.voxel
        config.max_iterations = ITERATIONS
        config.tolerance = 1.0e-4
        # A fixed grid spans only the initial fill: sand lifted out of it lost its collisions and went to NaN.
        config.grid_type = "sparse"
        config.max_active_cell_count = round(MAX_CELLS * (VOXEL / self.voxel) ** 3)
        self.solver = SolverImplicitMPM(self.model, config)
        self.state = self.model.state()
        self.bucket_collider = int(np.flatnonzero(self.solver.collider_body_index.numpy() == self.bucket_body)[0])
        self.target_q = wp.zeros(1, dtype=wp.transform, device=self.device)
        self.target_qd = wp.zeros(1, dtype=wp.spatial_vector, device=self.device)
        self.was_inside = wp.zeros(self.model.particle_count, dtype=int, device=self.device)
        self._keep_in = keep_in_kernel()
        self._graphs = {}
        self._still = 0
        self._pending = 0.0  # simulated time since the last draw
        self._moved = False
        self.particle_volume = spacing**3

    def _substep(self, dt):
        state = self.state
        wp.launch(_set_bucket, 1, inputs=[self.target_q, self.target_qd, self.bucket_body, state.body_q, state.body_qd],
                  device=self.device)
        self.solver.step(state, state, None, None, dt)
        self.solver.project_outside(state, state, dt)
        kernel, profile, centre = self._keep_in
        wp.launch(kernel, self.model.particle_count, inputs=[profile, centre, self.bucket_body, state.body_q,
                  state.body_qd, state.particle_q, state.particle_qd, self.was_inside], device=self.device)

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
        key = round(h, 9)
        graph = self._graphs.get(key)
        if graph is None:
            with wp.ScopedCapture(device=self.device) as capture:  # recording does not run the step
                self._substep(h)
            graph = self._graphs[key] = capture.graph
        rotations = Slerp((0.0, 1.0), Rotation.from_quat((start[3:], pose[3:])))(np.arange(count + 1) / count)
        positions = start[:3] + np.outer(np.arange(count + 1) / count, pose[:3] - start[:3])
        for k in range(count):
            linear = (positions[k + 1] - positions[k]) / h
            angular = (rotations[k + 1] * rotations[k].inv()).as_rotvec() / h
            self.target_q.assign(np.array([(*positions[k + 1], *rotations[k + 1].as_quat())], np.float32))
            self.target_qd.assign(np.array([(*linear, *angular)], np.float32))
            wp.capture_launch(graph)
            if self.bulk_density is not None:
                impulses, points, colliders = self.solver.collect_collider_impulses(self.state)
                wp.launch(_sum_bucket_impulse, len(colliders),
                          inputs=[impulses, points, colliders, self.bucket_collider, self.bucket_impulse],
                          device=self.device)
        self.previous_pose = pose.copy()
        self._pending += dt
        self._moved |= moved

    def draw(self):
        """Copy the particles back once per rendered frame: draw them as bed and grains and decide whether they rest."""
        if not self._pending:
            return
        before = self._points
        self.solver.check_sparse_grid_rebuild_status()  # raises if the sand outgrew MAX_CELLS
        self._points = self.state.particle_q.numpy()
        skin(self, self._points, self.spacing)
        # particle_qd keeps stale values on settled particles, so measure how far they actually moved
        speed = float(np.abs(self._points - before).max()) / self._pending
        self._still = 0 if self._moved or speed > REST_SPEED else self._still + 1
        self.resting = self._still >= 3
        self._pending, self._moved = 0.0, False

    def volume(self):
        """Bulk volume of all particles [m^3]; it does not change, as no particle is ever created or removed."""
        return self.model.particle_count * self.particle_volume if self.solver is not None else super().volume()
