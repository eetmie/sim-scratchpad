# Isaac Sim excavator · ROS 2 and RViz

Drive a 1:14 excavator through diggable sand in a Gaussian-splatted scan of the real room, or let a scripted expert
dig unattended and record ROS bags for imitation learning. The hydraulic arm and slew models were learned from the
physical machine. Isaac renders the cabin and boom RealSense D435i views and feeds their depth through the robot's
mapper; RViz shows the robot, both IR cameras, the front heightmap and the accumulated FastDEM terrain.

The scene is `demo_env.usd` (open it in Isaac Sim to inspect the room). The room cutout is a regular Git asset with
all 917,519 Gaussians at their surveyed positions and degree-zero spherical harmonics for view-independent color.

- [Run the demo on Linux](#run-the-demo-on-linux)
- [Automated data collection](#automated-data-collection)
- [Sand and hydraulics](#sand-and-hydraulics)
- [Real robot and Isaac Sim](#real-robot-and-isaac-sim)

## Run the demo on Linux

Use Isaac Lab with Isaac Sim 6.2 and its Python environment. Put the three checkouts side by side under `IsaacLab/scripts`. The robot repository supplies the mapper and the actuator repository supplies the learned valve models. These commands are for a fresh installation.

```bash
cd IsaacLab/scripts
git clone https://github.com/eetmie/sim-scratchpad.git
git clone https://github.com/eetmie/kaivuriprokkis.git
git -C kaivuriprokkis checkout 1412ea056dc282a472af3195162a7f30e2c196a0
git clone https://github.com/eetmie/Isaac-hydraulic-actuator.git
cd sim-scratchpad
uv run --no-sync python build_fastdem.py
```

From a clean simulator terminal in this checkout, start Isaac with its 512×512 viewport and ROS joystick input. The
camera menu has the locked mounts `cam_cabin` and `cam_boom`, the heightmap depth views `depth_cabin` and `depth_arm`,
and the IR views `preview_ir_cabin` and `preview_ir_arm`.

```bash
export ROS_DOMAIN_ID=42
bash ros2/run_latest.sh --mode gamepad --ros-teleop --ros-cameras
```

On the operator machine, build the RViz panel once from the checkout with system ROS sourced. The example uses ROS 2 Lyrical.

```bash
source /opt/ros/lyrical/setup.bash
mkdir -p .cache/rviz
(cd .cache/rviz && colcon build --base-paths ../../ros2/rviz_terrain_panel)
```

In each operator terminal, source ROS and the panel, then select the same DDS settings as the simulator.

```bash
source /opt/ros/lyrical/setup.bash
source .cache/rviz/install/local_setup.bash
export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA
```

Run `ros2 launch ./ros2/view_latest.launch.py` in one terminal and `ros2 launch ./ros2/teleop.launch.py` in another,
with the controller on the operator machine. Left stick X/Y controls slew/tilt and right stick Y/X controls lift/bucket.

- **Viewport only, no RViz:** skip `view_latest.launch.py`; the sim still publishes every topic. With a gamepad on the
  simulator machine, drop `--ros-teleop`. Run `ros2/robot_description.py` if something needs `/robot_description`.
- **Headless:** replace `--ros-teleop` with `--headless`.
- **Replay a recorded motion:** `bash ros2/run_latest.sh --headless --mode replay --ros-cameras`.

For Windows setup, ROS topics, recording and RViz controls, see the [operator guide](ros2/LATEST.md).

## Automated data collection

`dig_expert.py` is a scripted operator. Each episode it digs the fullest reachable swath, carries the load to the
container and pours it, a few times over, so the height map changes as the pit empties. Over a heap it comes in above
the top and peels it from there. Every planned move clears the world's colliders and stays 3 cm from the pit
walls and rim; touching the pit floor is allowed. Between episodes it draws a new scene: sand and soil parameters
(`config/sand.json`), the machine 10 cm further or 2.5 cm closer, ±7 cm sideways and ±6° in yaw (always with
the container in reach), small container shifts, light placement, intensity and colour, command delay (0–40 ms)
and valve noise. The working speed stays fixed, so a policy learns one tempo: valves open at most 70 %, except full
stick for boom up and arm in. An episode is kept when every cycle had a clear plan, no phase timed
out and sand reached the container.

```bash
D=logs/datasets/demo
uv run --no-sync python collect_batched.py --envs 4 --bags $D/bags --depth-out $D/depth --ir-width 640 --expert 2 --episodes 5
uv run --no-sync python tools/review_video.py $D/bags/env_* --out $D/review            # one MP4 per episode, to watch
uv run --script bag_to_lerobot.py $D/bags/env_* --root $D/lerobot --repo-id local/demo  # LeRobot v3
```

`collect_batched.py` runs several rooms in one Isaac Sim. Each room writes one ROS 2 bag (MCAP) per episode straight to
disk, with the robot's topics and units but without running ROS, so nothing is dropped and no node has to keep up. A
killed run loses under a second. `launch_3dgs.py --bags DIR` does the same for a single room. The bags' messages need
these packages once, in Isaac Lab's environment:

```bash
uv pip install rosbags==0.11.11 mcap==1.7.0 zstandard==0.25.0
```

Infrared is stored as AV1 at the real robot's quality and depth in whole millimetres; rounding it changes the height
maps a third as much as the cameras' own noise does. The maps are rebuilt from the depth when converting. Foxglove opens
the bags as they are; `bag_to_rviz.py` makes a copy with plain images and maps for RViz. The clock runs at a fixed 30 Hz
however slowly the sim renders, so datasets have a steady frame rate.
On an RTX 5080 and a six-core i5-8600K at 640x480, four rooms with the splat record at about 1.5x real time and
twelve rooms with `--no-splat` at over 3x. With `--soil-backend mpm-explicit`, four rooms with the splat ran at 1.3x
(PBD 1.4x the same day). With the splat a shared renderer adds faint, steady dark patches that grow
with the number of rooms: 8 % of the image is off by more than 4 grey levels at four rooms, 29 % at twelve.

`tools/collect_night.py` repeats this in sessions with new seeds until there are enough hours of successful episodes:

```bash
systemd-inhibit --what=sleep:idle uv run --no-sync python tools/collect_night.py /data/datasets/night-01 --hours 10
```

### Real recordings, and mixing them with simulated ones

`robot_to_bag.py` turns the robot's native recordings into the same bags, and the same converter makes the dataset:

```bash
uv run --no-sync python robot_to_bag.py /data/datasets/human-driving-demo001 --out logs/bags/demo001 \
  --maps /data/datasets/human-driving-demo001-maps/cabin-arm-fused/heightmaps
uv run --script bag_to_lerobot.py $D/bags/env_* logs/bags/demo001 --root logs/datasets/mixed --repo-id local/mixed
```

`--maps` is for takes recorded without their own height maps; a dataset needs maps in all of its episodes or in none.
`--noise` and `training/noisy_frames.py` take simulated recordings only.

Topics are in radians and in the signs of `/excavator/command` on both machines. Datasets follow the robot's own
exporter (`robot_dataset.py`): `observation.state` in degrees as the controller has them, `action` in the controller's
signs, and the images `cam1` (arm), `cam2` (cabin), `heightmap_front` and `heightmap_surround`. Datasets and policies
from before 2026-12-23 used radians, `/excavator/command` signs and other image names; `training/policy_server.py` still
runs those policies, but do not mix the datasets.

To watch the expert without ROS, render an overview at 10x:

```bash
uv run --no-sync python tools/auto_dig.py --video logs/expert.mp4 --expert-minutes 5 --seed 1
```

## Sand and hydraulics

A Warp position-based dynamics solver (6 mm cells, CUDA) moves grains around the bucket and settles them back into
the bed. Its contact feeds the hydraulic load gate. The slew, boom, arm and bucket stall torques
(`STALL_NM` in `hydraulic_motion.py`, one per direction) are rounded estimates from pull-scale readings on the real
machine. The sand never slows a joint below half its free
speed (`min_soil_speed`), so the machine cannot get stuck. Override them with `--soil-stall-nm`, or turn the load off
with `--no-soil-load`.

`--soil-backend mpm` is experimental: the whole pit as a Newton implicit MPM continuum (15 mm voxels, about 60,000
particles, CUDA only) behind the same textured surface and load gate. PBD stays the default.

- **Speed:** on an RTX 5080, one 30 Hz dig frame takes 21 ms (median; 26 ms at the 95th percentile) against 8 ms for
  PBD, and on average 37 against 29 ms with Isaac Sim rendering at 800x600. Only the sand near the bucket or on the
  move is simulated; the rest is frozen in place.
- **Load:** a full bucket carries 550 to 700 ml where 500 ml fits level with the rim, and its top is flatter than a
  real heap. Extra passes (`HELD_PASSES`) keep it from packing into the steel.
- **Forces:** its forces are several times the PBD loads (about 38 against 6 N·m peak boom torque), so the arm runs at
  the half-speed floor through most of the cut. They also grow with `ITERATIONS` in `soil_mpm.py` (22 N on the bucket
  at 50, 34 N at 100, 53 N at 200), so they have not converged and need scaling against a measurement.

`--soil-backend mpm-explicit` (`soil_explicit.py`) is also experimental: explicit MPM with Mohr-Coulomb friction, 12 mm
cells and about 93,000 particles. Slopes settle within 6 degrees of `repose`, not counting its slight cohesion (37 Pa,
fitted to the load's shape), which holds a slope of 25 degrees at about 30. Replaying two recorded digs of the real pit,
it takes 11 ms per frame of sand (`mpm` 18, RTX 5080). The bucket holds 583 and 649 ml (real 603 and 663, `mpm` 535 and
586), and a pour lasts as long as the real one. The hole's shape is about 6 mm RMS off, and its steepest walls are too
steep: 38 to 42 degrees at the 90th percentile, real 30. Its forces have been checked against a carried load's weight and against 33
dig strokes of the real machine: with the real valve commands the arm gets as far through the sand as the real one
(1.00 of its travel, 1.4 degrees median error) at `load_arm` 2.5, which `config/sand.json` sets for this backend alone.
Stiffer sand is no way around that gain: at `load_arm` 1 and 300 Pa of cohesion the arm is nearly right too (1.12, 1.3
degrees), but the hole's walls then stand at 57 to 61 degrees and the bucket holds 793 and 855 ml.

`tools/sand_lab.py` compares sand versions on the same bucket path: `sim NAME=mpm` times one and saves it at four
moments, `shots pbd NAME` renders them side by side (MPM sand with the current `mpm_skin.py`), and `film mpm` records a
live run and times it with rendering. `film mpm --drive 4 3 60 --views arm --beside` instead starts from the real sand
heap in the depth maps, replays the operator's driving (take 4, from 3 s, for 60 s) through the robot's own camera and
puts the real footage next to it.

Two ceiling lights in `demo_env.usd` light and shadow the sand: the wide `kattovalo_simple` and the small
`kattovalo_key`. `SAND_DIFFUSE_GAIN` in `sand_texture.py` matches level sand to the scan; refit it if you change a light.

`config/sand.json` holds every sand setting; `sand_random.py` documents the fields.

- **`soil`:** friction, cohesion, angle of repose (35° default, measured on dry sand), settling, bulk density and a
  load gain per arm joint (2 feels like half that joint's stall torque). `cut_resistance` scales the push on the
  buried cutting edge, which grows with depth squared. A carried load weighs its full mass on the arm; both were
  checked against an MPM replay of the same dig. The soil steps at a fixed 60 Hz (120 Hz without the hydraulic model),
  so the load does not depend on the frame rate.
- **`terrain`:** the starting surface as a level, a tilt, roughness and a list of hills and holes. They are
  straight-sided cones that slide to the angle of repose.
- **`randomize`:** a `[low, high]` range for each soil and terrain setting. Half the episodes get one heap, 8–16 cm
  tall, which rises well above the 7.3 cm deep pit and has to be dug from the top down.

Pass `--sand-config FILE` with only the parts you change, as in `config/sand_shapes_example.json`. `--sand-seed N`
draws new terrain and soil on every reset and logs each draw in the same format, so an episode can be repeated.

```bash
bash ros2/run_latest.sh --mode gamepad --ros-teleop --ros-cameras --sand-config config/sand_shapes_example.json
bash ros2/run_latest.sh --mode gamepad --ros-teleop --ros-cameras --sand-seed 7
uv run --no-sync python tools/sand_view.py --seed 7 --dig --out logs/sand_view
uv run --no-sync python tools/auto_dig.py --seed 7 --video logs/auto_dig/seed7.mp4
uv run --no-sync python tools/auto_dig.py --trials 200 --out logs/auto_dig/trials.jsonl
```

`sand_view.py` renders the sand headless, optionally after one scripted scoop, and writes viewport and IR images plus
the height grid. `auto_dig.py` drives one scoop through the valves along the teeth path of a real teleoperated dig
and reports depth, sand carried, time and any phase the sand stalled; `--trials` runs it over seeds without Isaac Sim.

The hidden scope `/Environment/collisions` holds the truck, robot platform, slide and floor shapes (show it to edit
them against the scan). The arm and bucket stop at them, and spilled sand settles on them. The container at
`/World/container` collides through six hidden boxes, `/World/container/collision`, and holds the sand poured into it;
if its visible mesh changes, fit the boxes to it again.

The saved scene's `/World/excavator_bucket/lower_carriage/FixedJoint` keeps the base fixed. Disable it for a floating
base: the tracks can then tip when the bucket presses on the pit, and FastDEM maps in a gravity-level frame.

The room was scanned with an iPhone 15 and Spirula Studio. The excavator USD and URDF derive from Isaac-hydraulic-actuator. [Robot asset source](https://github.com/eetmie/Isaac-hydraulic-actuator/tree/4775a97) · [Apache 2.0 license](assets/excavator_bucket.LICENSE)

## Real robot and Isaac Sim

[![Real and simulated cabin IR, boom IR, front heightmap and surround heightmap during the same excavator movement](media/excavator-sensor-preview.webp)](media/excavator-sensor-replay.mp4?raw=true)

[Watch the 22-second comparison (MP4)](media/excavator-sensor-replay.mp4?raw=true).
The top row shows episode 002 from the real excavator. The bottom row replays its measured poses
in the scanned room. For this video, both IR views are 640×480 and each simulated camera uses its
own recorded exposure time. The front and surround maps update on the recording’s depth timestamps.
Both rows use the same height scale, with gray at ground level and black for unknown cells.
Across the 110 visible map updates, the median absolute height difference was **5 mm**
on cells observed by both systems in each map. Known-cell overlap (intersection over
union) was 88% for the front and 89% for the surround.

The comparison video was recorded with the original full-resolution scan. [Camera calibration](camera_calibration/README.md) · [Heightmap profile](config/heightmaps/README.md) · [Real sensor and valve noise](REAL_NOISE.md)

## Tests

```bash
uv run --no-sync python -m pytest -q
SOIL_TEST_DEVICE=cuda:0 uv run --no-sync python -m pytest -q tests/test_soil.py
```

## FastDEM attribution

The accumulated surrounding terrain map uses FastDEM, copyright © 2024 Ikhyeon Cho,
under the BSD 3-Clause License. The demo builds the excavator fork at `45d8aadb`, based
on upstream revision `5cd3e25`. [Fork source](https://github.com/eetmie/FastDEM/tree/45d8aadbbaab91669bde92771ba1e831d6294518) · [Original license and disclaimer](licenses/FastDEM.txt) · [Upstream citation](https://github.com/Ikhyeon-Cho/FastDEM/tree/5cd3e2552dba62be14cd8fe83d5c81261eafd12e#citation)

Ikhyeon Cho and Woojin Chung (2024). “Learning Self-Supervised Traversability With
Navigation Experiences of Mobile Robots: A Risk-Aware Self-Training Approach.”
*IEEE Robotics and Automation Letters*, 9(5), 4122–4129. [DOI 10.1109/LRA.2024.3376148](https://doi.org/10.1109/LRA.2024.3376148)
