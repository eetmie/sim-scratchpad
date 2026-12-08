"""Feasibility probe: replay a recorded bucket path through Newton's implicit MPM sand.

This is an experiment, not part of the demo. It answers three questions before any integration:
how fast the pit runs, what force the sand puts on the bucket, and what the dug surface looks like.

    uv run --no-sync python tools/mpm_probe.py DIG.npz --voxel 0.01 --out logs/mpm_probe

DIG.npz holds ``pose`` (N x 4 x 4 bucket world matrices, 30 ms apart) and ``q`` (joint angles).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FRAME = 0.03


def bucket_plates(PLATE):
    """Box per profile segment plus two side plates, in the bucket frame: (centre, quaternion xyzw, half extents).

    PLATE is the half thickness; the plates grow outward, so the inside of the bucket stays the traced shape.
    """
    from soil import HALF_WIDTH, PROFILE

    plates = []
    for start, end in zip(PROFILE[:-1], PROFILE[1:]):
        along = end - start
        length = float(np.linalg.norm(along))
        angle = math.atan2(along[1], along[0])
        normal = np.array((-math.sin(angle), math.cos(angle)))
        outward = -normal if normal @ (PROFILE.mean(0) - start) > 0 else normal
        centre = (start + end) / 2 + PLATE * outward  # the inner face stays on the traced profile
        plates.append(((0.0, *centre), Rotation.from_euler("x", angle).as_quat(),
                       (HALF_WIDTH + 2 * PLATE, length / 2 + PLATE, PLATE)))
    low, high = PROFILE.min(0), PROFILE.max(0)
    for side in (-1, 1):
        # shortcut: a rectangle, so it also closes the corner above the mouth; use the traced polygon for real work.
        plates.append(((side * (HALF_WIDTH + PLATE), *(low + high) / 2), (0, 0, 0, 1), (PLATE, *(high - low) / 2)))
    return plates


def keep_in_kernel():
    """Warp kernel that moves sand which was inside the bucket and slipped through its steel back to the inner face.

    The steel is thinner than a grid cell, so the solver's own push-out sends a grain that got past the middle of a
    plate out the far side. Remembering which side each grain was on is the usual cure.
    """
    import warp as wp

    from soil import HALF_WIDTH, PROFILE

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
                body_qd: wp.array[wp.spatial_vector], q: wp.array[wp.vec3], qd: wp.array[wp.vec3], inside: wp.array[int]):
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


def follow_kernel():
    """Warp kernel that puts the bucket on the next pose of its path, so a captured step needs nothing from the host."""
    import warp as wp

    @wp.kernel
    def follow(path_q: wp.array[wp.transform], path_qd: wp.array[wp.spatial_vector], tick: wp.array[int], bucket: int,
               body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector]):
        body_q[bucket] = path_q[tick[0]]
        body_qd[bucket] = path_qd[tick[0]]
        tick[0] = tick[0] + 1

    return follow


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dig", type=Path)
    parser.add_argument("--voxel", type=float, default=0.01)
    parser.add_argument("--per-voxel", type=float, default=2, help="Particles per voxel edge.")
    parser.add_argument("--substeps", type=int, default=4, help="MPM steps per 30 ms frame.")
    parser.add_argument("--friction", type=float, default=math.tan(math.radians(35)))
    parser.add_argument("--density", type=float, default=1500.0)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1.0e-4)
    parser.add_argument("--grid-type", default="sparse", choices=("sparse", "fixed", "dense"))
    parser.add_argument("--max-cells", type=int, default=-1, help="Active grid cell budget; needed for --graph.")
    parser.add_argument("--graph", action="store_true", help="Record one step as a CUDA graph and replay it.")
    parser.add_argument("--timers", action="store_true", help="Print the solver's own section timings.")
    parser.add_argument("--plate", type=float, default=0.004, help="Bucket plate half thickness [m].")
    parser.add_argument("--keep-in", action="store_true", help="Put sand that slips through the bucket steel back inside.")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay the path this many times faster.")
    parser.add_argument("--frames", type=int, help="Stop after this many recorded frames.")
    parser.add_argument("--save-frames", action="store_true", help="Keep particle positions for a video.")
    parser.add_argument("--out", type=Path, default=ROOT / "logs/mpm_probe")
    args = parser.parse_args()

    import newton
    import warp as wp
    from newton.solvers import SolverImplicitMPM

    from scene_sand import DEPTH, PIT_CENTER, PIT_SIZE, rim_height

    recording = np.load(args.dig)
    poses = recording["pose"][: args.frames]
    rim = float(rim_height(PIT_CENTER))
    floor = rim - DEPTH
    half = PIT_SIZE / 2

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    SolverImplicitMPM.register_custom_attributes(builder)
    spacing = args.voxel / args.per_voxel
    top = float(recording["h0"][recording["block"]].max()) - floor if "h0" in recording else DEPTH
    counts = np.floor(np.array((*PIT_SIZE, top)) / spacing).astype(int)
    lower = np.array((*(PIT_CENTER - counts[:2] * spacing / 2), floor)) + spacing / 2
    grid = np.stack(np.meshgrid(*(np.arange(n) * spacing for n in counts), indexing="ij"), -1).reshape(-1, 3) + lower
    grid += np.random.default_rng(0).uniform(-0.25, 0.25, grid.shape) * spacing
    if "h0" in recording:  # start from the recorded bed
        cell, origin, bed = float(recording["cell"]), recording["origin"], recording["h0"]
        ix, iy = (np.clip(((grid[:, i] - origin[i]) / cell).astype(int), 0, bed.shape[0] - 1) for i in (0, 1))
        grid = grid[grid[:, 2] < bed[iy, ix]]
    builder.add_particles(pos=grid.tolist(), vel=[(0.0, 0.0, 0.0)] * len(grid), mass=[args.density * spacing**3] * len(grid),
                          radius=[spacing / 2] * len(grid))
    wood = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6)
    wall = 0.02
    builder.add_shape_box(body=-1, cfg=wood, xform=wp.transform((*PIT_CENTER, floor - wall), wp.quat_identity()),
                          hx=half[0] + 2 * wall, hy=half[1] + 2 * wall, hz=wall)
    for axis in (0, 1):
        for side in (-1, 1):
            centre = np.array((*PIT_CENTER, floor + 0.06))
            centre[axis] += side * (half[axis] + wall)
            extent = [half[0] + 2 * wall, half[1] + 2 * wall, 0.06 + wall]
            extent[axis] = wall
            builder.add_shape_box(body=-1, cfg=wood, xform=wp.transform(tuple(centre), wp.quat_identity()),
                                  hx=extent[0], hy=extent[1], hz=extent[2])
    bucket = builder.add_body(is_kinematic=True, label="bucket")
    steel = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.4)
    for centre, quaternion, extent in bucket_plates(args.plate):
        builder.add_shape_box(bucket, cfg=steel, xform=wp.transform(tuple(float(v) for v in centre), wp.quat(*map(float, quaternion))),
                              hx=float(extent[0]), hy=float(extent[1]), hz=float(extent[2]))
    model = builder.finalize()
    model.mpm.friction.fill_(args.friction)

    config = SolverImplicitMPM.Config()
    config.voxel_size = args.voxel
    config.max_iterations = args.iterations
    config.tolerance = args.tolerance
    config.grid_type = args.grid_type
    config.max_active_cell_count = args.max_cells
    solver = SolverImplicitMPM(model, config, enable_timers=args.timers)
    state = model.state()

    # Bucket pose and twist for every substep, from the 30 ms recording.
    times = np.arange(len(poses)) * FRAME / args.speed
    dt = FRAME / args.speed / args.substeps
    ticks = np.arange(1, (len(poses) - 1) * args.substeps + 1) * dt
    slerp = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))
    position = np.column_stack([np.interp(ticks, times, poses[:, i, 3]) for i in range(3)])
    rotation = slerp(ticks)
    previous_position = np.vstack((poses[0, :3, 3], position[:-1]))
    previous_rotation = Rotation.concatenate([slerp(0.0), rotation[:-1]])
    linear = (position - previous_position) / dt
    angular = (rotation * previous_rotation.inv()).as_rotvec() / dt
    path_q = wp.array(np.hstack((position, rotation.as_quat())), dtype=wp.transform)
    path_qd = wp.array(np.hstack((linear, angular)), dtype=wp.spatial_vector)
    tick = wp.zeros(1, dtype=int)
    follow = follow_kernel()

    wp.launch(follow, dim=1, inputs=[path_q, path_qd, tick, bucket, state.body_q, state.body_qd])
    tick.zero_()
    solver.reset(state) if hasattr(solver, "reset") else None
    bucket_collider = int(np.flatnonzero(solver.collider_body_index.numpy() == bucket)[0])
    count = model.particle_count
    print(f"{count} particles, voxel {args.voxel * 1000:.0f} mm, dt {dt * 1000:.1f} ms", flush=True)

    wrench, step_ms, carried, frames = [], [], [], []
    was_inside = wp.zeros(count, dtype=int)
    kernel, profile, centre = keep_in_kernel()

    def step():
        wp.launch(follow, dim=1, inputs=[path_q, path_qd, tick, bucket, state.body_q, state.body_qd])
        solver.step(state, state, None, None, dt)
        solver.project_outside(state, state, dt)
        if args.keep_in:
            wp.launch(kernel, dim=count, inputs=[profile, centre, bucket, state.body_q, state.body_qd,
                                                 state.particle_q, state.particle_qd, was_inside])

    graph = None
    if args.graph:  # recording does not run the step, so nothing is skipped
        with wp.ScopedCapture() as capture:
            step()
        graph = capture.graph
    for index in range(len(ticks)):
        started = time.perf_counter()
        wp.capture_launch(graph) if graph else step()
        wp.synchronize()
        step_ms.append((time.perf_counter() - started) * 1000)
        if index % args.substeps == args.substeps - 1:
            impulses, points, colliders = (a.numpy() for a in solver.collect_collider_impulses(state))
            on_bucket = colliders == bucket_collider
            force = impulses[on_bucket] / dt  # the sand's push on the bucket
            wrench.append((force.sum(0), np.cross(points[on_bucket], force).sum(0)))
            height = state.particle_q.numpy()[:, 2]
            carried.append(float((height > rim + 0.05).sum() * spacing**3 * 1e6))
            if args.save_frames and (index // args.substeps) % 2:
                frames.append(state.particle_q.numpy().astype(np.float32))
    solver.check_sparse_grid_rebuild_status()  # raises if --max-cells was too small
    particles = state.particle_q.numpy()
    wrench = np.array(wrench)
    step_ms = np.array(step_ms[5:])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "mpm.npz", wrench=wrench, carried_ml=np.array(carried), particles=particles,
             step_ms=step_ms, rim=rim, floor=floor)
    if frames:  # every second recorded frame, for tools/mpm_video.py
        np.save(args.out / "frames.npy", np.array(frames))
        np.savez(args.out / "frames_meta.npz", q=recording["q"][2::2][: len(frames)], phase=recording["phase"][2::2][: len(frames)],
                 width=spacing)
    simulated = len(ticks) * dt
    report = {
        "particles": count, "voxel_m": args.voxel, "dt_s": dt, "simulated_s": simulated,
        "step_ms_median": float(np.median(step_ms)), "step_ms_p95": float(np.percentile(step_ms, 95)),
        "realtime_factor": simulated / (step_ms.sum() / 1000),
        "peak_force_n": float(np.linalg.norm(wrench[:, 0], axis=1).max()),
        "peak_carried_ml": max(carried), "finite": bool(np.isfinite(particles).all()),
        "below_floor": int((particles[:, 2] < floor - args.voxel).sum()),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
