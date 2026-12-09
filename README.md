# Isaac Sim excavator · ROS 2 and RViz

Drive a 1:14 excavator through a textured sand bed in a Gaussian-splatted scan of the real room. The hydraulic arm and slew models were learned from the physical machine. Isaac renders the cabin and boom RealSense D435i views and feeds their depth through the robot’s mapper. RViz displays the robot, both IR cameras, the front heightmap and the accumulated FastDEM terrain.

The scene is `demo_env.usd`. Open it directly in Isaac Sim to inspect the room, or use the launcher below to dig. The checkout includes the room cutout as a regular Git asset. It contains all 917,519 Gaussians at their surveyed positions, with degree-zero spherical harmonics for view-independent color. The sand bed and moving grains use the original matched sand material.

## Run the demo on Linux

Use Isaac Lab with Isaac Sim 6.2 and its Python environment. Put the three checkouts side by side under `IsaacLab/scripts`. The robot repository supplies the mapper and the actuator repository supplies the load-aware models. These commands are for a fresh installation.

```bash
cd IsaacLab/scripts
git clone https://github.com/eetmie/sim-scratchpad.git
git clone https://github.com/eetmie/kaivuriprokkis.git
git -C kaivuriprokkis checkout 1412ea056dc282a472af3195162a7f30e2c196a0
git clone --branch load-gate https://github.com/eetmie/Isaac-hydraulic-actuator.git
cd sim-scratchpad
uv run --no-sync python build_fastdem.py
```

From a clean simulator terminal in this checkout, start Isaac with its 512×512 scene viewport and ROS joystick input. The free Perspective view opens at the saved room overview. The scene stores the two locked mounts, `cam_cabin` and `cam_boom`. With both sensor streams enabled, the camera menu also shows four locked runtime views. `depth_cabin` and `depth_arm` supply depth to the heightmaps. `preview_ir_cabin` and `preview_ir_arm` supply the grayscale RViz images.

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

Run `ros2 launch ./ros2/view_latest.launch.py` in one terminal and `ros2 launch ./ros2/teleop.launch.py` in another. Connect the controller to the operator machine. Left stick X/Y controls slew/tilt and right stick Y/X controls lift/bucket.

For headless teleop, replace `--ros-teleop` with `--headless`. To replay a recorded motion, run `bash ros2/run_latest.sh --headless --mode replay --ros-cameras`. For Windows setup, ROS topics, recording and RViz controls, see the [operator guide](ros2/LATEST.md).

## Sand and hydraulics

The Warp position-based dynamics solver activates moving grains around the bucket and settles resting material back into the bed. The default uses 6 mm cells and parallel grain contact searches on CUDA. Solver contact feeds the hydraulic load gate. Its boom, arm and bucket stall torques default to 12, 8 and 3 N·m. These are placeholders set by feel, not measurements; `STALL_NM` in `hydraulic_motion.py` holds them for the demo and `tools/auto_dig.py`. The sand never slows a joint below half its free speed (`min_soil_speed` in `config/sand.json`), so the machine cannot get stuck. Use `--soil-stall-nm` to override them for one run or `--no-soil-load` for free-motion comparison.

`--soil-backend mpm` is an experimental alternative: the whole pit as a Newton implicit MPM continuum (15 mm voxels, about 59,000 particles, CUDA only), drawn through the same bed surface and loose grains and feeding the same load gate. It rests at no cost and uses most of an RTX 5070 laptop GPU while digging. Its forces are physical and several times the PBD loads (about 38 against 6 N·m peak boom torque on the `auto_dig.py` scoop), so the arm runs at the half-speed floor through most of the cut. `tools/auto_dig.py --soil-backend mpm` runs the same comparison headless.

The sand is a lit material, so slopes shade and the arm, bucket and piles cast shadows on it. Two ceiling lights in `demo_env.usd` light it: the wide `kattovalo_simple` fills the pit evenly and the small `kattovalo_key` gives shadows a direction. `SAND_DIFFUSE_GAIN` in `sand_texture.py` keeps level sand as bright as the scan; refit it if you change either light.

`config/sand.json` holds every sand setting. `soil` sets friction, cohesion, angle of repose, settling, bulk density and a load gain per arm joint (2 feels like half that joint's stall torque). `cut_resistance` scales the speed-independent push on the buried cutting edge (passive earth pressure, growing with depth squared). A carried load weighs its full mass on the arm; both were checked against an MPM replay of the same dig. The default 35° angle of repose was measured from depth recordings of dry sand. The soil advances at a fixed rate (60 Hz with the hydraulic model, otherwise 120 Hz), so the sand load does not depend on the frame rate. `terrain` describes the starting surface as a level, a tilt, roughness and a list of hills and holes; `sand_random.py` documents the fields. Hills and holes are straight-sided cones that slide to the angle of repose. `randomize` gives a `[low, high]` range for each. Pass `--sand-config FILE` with only the parts you change, as in `config/sand_shapes_example.json`. Add `--sand-seed N` to draw new terrain and soil parameters from the ranges on every reset; each draw is logged in the same format, so an episode can be repeated from its log line.

```bash
bash ros2/run_latest.sh --mode gamepad --ros-teleop --ros-cameras --sand-config config/sand_shapes_example.json
bash ros2/run_latest.sh --mode gamepad --ros-teleop --ros-cameras --sand-seed 7
uv run --no-sync python tools/sand_view.py --seed 7 --dig --out logs/sand_view
uv run --no-sync python tools/auto_dig.py --seed 7 --video logs/auto_dig/seed7.mp4
uv run --no-sync python tools/auto_dig.py --trials 200 --out logs/auto_dig/trials.jsonl
```

`sand_view.py` renders the sand headless, optionally after one scripted scoop, and writes viewport and IR images plus the height grid. Use it to check a terrain or a look without ROS or a gamepad. `auto_dig.py` drives one scoop through the valves along the teeth path of a real teleoperated dig (about 6 cm below the local sand surface, then curl, lift, swing and dump, one joint at a time) and reports depth below the sand surface, sand carried, time and any phase the sand stalled; `--trials` repeats it over seeds without starting Isaac Sim.

The hidden USD scope `/Environment/collisions` contains the truck, robot platform, slide and floor. Toggle the scope’s visibility in Isaac to edit the shapes against the scan. The demo reads their world transforms at startup. The booms, tool body and bucket stop at their surfaces during teleop. Spilled sand settles on the upper surface at each 6 mm grid cell, including the slope of the slide. The truck proxy is a solid box.

The saved scene enables `/World/excavator_bucket/lower_carriage/FixedJoint` for fixed-base teleop. To try a floating base, disable that joint in the scene and relaunch. In floating-base mode the hydraulic model supplies joint-drive targets and PhysX lets the tracks tip under gravity when the bucket presses against the pit. RViz follows the moving links, and FastDEM accumulates terrain in a gravity-level frame anchored at startup.

The room was scanned with an iPhone 15 and Spirula Studio. The excavator USD and URDF derive from Isaac-hydraulic-actuator. [Robot asset source](https://github.com/eetmie/Isaac-hydraulic-actuator/tree/4775a97) · [Apache 2.0 license](assets/excavator_bucket.LICENSE)

## Automated data collection

`dig_expert.py` is a scripted operator. It digs the fullest reachable swath in the pit, carries the load to the
container and pours it, a few times per episode, so the height map changes as the pit empties. Between episodes it
draws a new scene:

- uneven sand and its soil parameters (`config/sand.json`);
- small shifts of the machine and the container;
- light placement, intensity and colour;
- the operator's pace, command delay (0 to 40 ms) and valve noise.

The draw goes on each episode's start event. An episode is kept when no phase timed out and sand reached the
container.

```bash
ros2/collect.sh ~/GitHub/ros-excavator/bags/sand-001 --episodes 20       # recorder + headless sim; --expert N for N cycles (default 10)
cd ~/GitHub/ros-excavator && uv run bag_to_lerobot.py profiles/kaivuri_ir.json bags/sand-001 --root datasets/sand_v1
```

The sim runs on a fixed 30 Hz clock, however slowly it renders, so the dataset has a steady frame rate. The bag
records anything published on `/excavator/command` as the action. Stop teleop nodes first, or give the run its
own `ROS_DOMAIN_ID`. To watch
the expert without ROS, render an overview at 10x:

```bash
uv run --no-sync python tools/auto_dig.py --video logs/expert.mp4 --expert-minutes 5 --seed 1
```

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

The comparison video was recorded with the original full-resolution scan. [Camera calibration](camera_calibration/README.md) · [Heightmap profile](config/heightmaps/README.md)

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
