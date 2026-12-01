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

The Warp position-based dynamics solver activates moving grains around the bucket and settles resting material back into the bed. The default uses 6 mm cells and parallel grain contact searches on CUDA. Solver contact feeds the hydraulic load gate. Its experimental boom, arm and bucket stall torques default to 12, 8 and 3 N·m. Use `--soil-stall-nm` to change them or `--no-soil-load` for free-motion comparison.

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
