# Latest calibrated viewer on ROS 2

`launch_3dgs.py --ros` publishes the current two-camera robot mapper and FastDEM results.
Depth rendering, robot masks, cabin-first fusion and FastDEM stay on the simulator machine.
Raw depth and grayscale cameras are opt-in; remote RViz needs only maps and TF.

The transport uses `rclpy`, `tf2_ros` and standard ROS messages. `viewer_bridge.py` has no
Isaac/USD imports; `viewer_scene.py` reads USD and optional calibrated grayscale buffers;
`map_contract.py` contains ROS-free array/time conversions. Isaac's bridge supplies its
ROS runtime. The operator's RViz terrain button is a small panel built on the RViz machine.

## Windows sandbox setup

The tested machine uses Isaac Lab at `C:\IsaacLab`, its Isaac Sim 6.2 Python
environment, the robot checkout at `%USERPROFILE%\Documents\kaivuriprokkis`,
and the actuator checkout at `%USERPROFILE%\Documents\Isaac-hydraulic-actuator`.
The cutout USDZ is included in the checkout. Build the pinned Windows FastDEM adapter
if it is missing. In the scratchpad root, run `run_isaac_ros.bat` from CMD.
The batch file discovers the robot checkout by name or `KAIVURI_REPO` and launches through Isaac Lab's
`uv` environment. Run the build command once when the adapter is missing.

```cmd
uv run --no-sync --with cmake --with ninja python build_fastdem.py --llvm-mingw
run_isaac_ros.bat
```

The launcher selects Isaac's bundled Jazzy DLLs and Python modules before Kit
starts. It prepends the Jazzy library directory to `PATH` and uses Fast DDS,
domain 42, `SUBNET` discovery, and the `LARGE_DATA` transport. This avoids
Kit falling back to Humble with unresolved ROS DLLs. Start the simulator from
a regular CMD and use a separate Pixi Jazzy shell for ROS tools.

In that Pixi shell, use the same settings for headless gamepad input or ROS
diagnostics. The RoboStack Jazzy desktop environment on the test machine
already supplies `joy/game_controller_node`.

```cmd
set "ROS_DOMAIN_ID=42"
set "ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET"
set "ROS_LOCALHOST_ONLY="
set "RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
set "FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA"
cd /d "%USERPROFILE%\eetunversio\sim-scratchpad"
ros2 launch ./ros2/teleop.launch.py
```

For direct Kit gamepad input in a window, use the launcher command from
`run_isaac_ros.bat` in a CMD with its environment settings and omit
`--headless`. Kit reads the controller locally in windowed gamepad mode.
ROS can still report `/joint_states` and `/tf` while `/excavator/command`
has zero publishers.

## Ubuntu setup and launch

Use this checkout with Isaac Lab's existing Python 3.12 / Isaac Sim 6.2
environment. Clone the matching `kaivuriprokkis` checkout as well. Camera/filter
settings and the small motion demo are included; no dataset copy is required.

The simulator discovers a checkout named `kaivuriprokkis` or uses `KAIVURI_REPO`. If the
checkout lacks a native Linux adapter, build one in the scratchpad.

```bash
# kaivuriprokkis and FastDEM can live beside this checkout or in ~/GitHub.
# Set KAIVURI_REPO or FASTDEM_REPO for custom locations.
python build_fastdem.py
```

In a **clean simulator terminal**, without `/opt/ros/*` sourced:

```bash
export ROS_DOMAIN_ID=42
bash ros2/run_latest.sh --headless --mode replay --ros-cameras --ir-width 224
```

For a live demo add `--ros-time wall`. The bundled profile targets both IR
images at 30 Hz and both FastDEM maps at 5 Hz. To use an attached gamepad in
Kit while RViz displays the topics, run
`bash ros2/run_latest.sh --mode gamepad --ros-cameras --ir-width 224`.
The bundled replay contains 5 Hz poses. To see motion at camera cadence, use
the recorded-plan command below with `--stride 1 --timestamps ir`.

For a paired replay benchmark add `--uncapped` to capture as fast as the renderer
and mapper allow. In source-time replay the bundled profile otherwise paces
paired captures at 5 Hz. Replay headers keep the
original exposure times. Add `--frames 280 --depth-out logs/ros-rviz/pre-soil`
to save stage timings and complete a repeatable benchmark.

`run_latest.sh` selects Isaac's bundled Jazzy and Fast DDS using the existing `ros_env.sh`.
`--ros` implies `--depth-maps` and requires the robot backend. The launcher checks
the scratchpad builds and then `$KAIVURI_REPO/native_stack/tools/heightmap_bench/fastdem_replay`.
Use `--fastdem PATH` to select another executable.
The launcher enables `isaacsim.ros2.bridge` before importing `rclpy`.

`--mode replay` loops the bundled pose sequence using its relative timestamps; omit it
for the stationary scene. Both use `config/heightmaps/` by default. `--config PATH`
selects another profile. To use recorded dataset calibration and a saved plan, add
`--dataset PATH` and
`--replay logs/depth_replay/episode-002/replay.json`. Plans live in ignored `logs/`,
so copy yours to Ubuntu or generate a new one from the dataset:

```bash
mkdir -p logs/ros-replay
export KAIVURI_DATASET="$HOME/Desktop/heightmap_tests_complete"
uv run --no-sync python -m camera_calibration.recorded_poses "$KAIVURI_DATASET" \
  --episode 2 --start 12 --stop 672 --stride 6 --timestamps depth --out logs/ros-replay/episode-002.json
bash ros2/run_latest.sh --dataset "$KAIVURI_DATASET" --robot-repo "$KAIVURI_REPO" \
  --replay logs/ros-replay/episode-002.json --ros-cameras
```

On the RViz machine, keep another checkout including `assets/urdf/meshes`. Build the
terrain panel once from the scratchpad checkout with system ROS sourced:

```bash
source /opt/ros/lyrical/setup.bash  # use your system ROS distribution here
mkdir -p .cache/rviz
(cd .cache/rviz && colcon build --base-paths ../../ros2/rviz_terrain_panel)
```

In the RViz terminal, source the panel overlay along with the system ROS environment:

```bash
source /opt/ros/lyrical/setup.bash  # use your system ROS distribution here
source .cache/rviz/install/local_setup.bash
export ROS_DOMAIN_ID=42
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA
ros2 launch ./ros2/view_latest.launch.py
```

For a same-machine session, you can set `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` in both terminals.
Install your distro's `rviz2`, `tf2_ros`, ROS Python messages, and Python NumPy packages if
missing. Network discovery, firewall and matching DDS settings must be checked on Ubuntu.
The description publisher runs beside RViz so mesh URIs refer to that machine's checkout.

### Clear and redraw terrain in RViz

Click **Terrain → Clear terrain**. Isaac drops the remembered FastDEM cells before
integrating the next camera pair. The green cloud and surround image redraw at 5 Hz.
Currently visible ground reappears on the first update. Sweep the arm to fill in
other areas. The robot keeps its pose and the ROS clock keeps advancing.

If you use a personal RViz layout, add the panel under **Panels → Add New Panel →
excavator_rviz → Terrain** and save the layout. Pass `rviz_config:=/path/to/your.rviz`
to `view_latest.launch.py` to open it. Other ROS clients can request the same reset with
`ros2 service call /fastdem/reset_map std_srvs/srv/Trigger '{}'`.

The simulator publishes the TF tree and the maps. Start the joystick mapper separately for teleop.

## Headless gamepad teleop

For simultaneous Isaac viewport and RViz inspection, use the same operator
launches and run the simulator with `--ros-teleop` in place of `--headless`.
The joystick continues to drive the simulated machine when RViz has focus.

Run these commands from the scratchpad checkout. Use the ROS domain and Fast DDS
settings above on both machines. For two machines, enable discovery across the network.

1. On the simulator, in a clean terminal, run `bash ros2/run_latest.sh --headless --mode gamepad --ros-cameras`.
2. On the operator machine, plug in the controller and run `ros2 launch ./ros2/teleop.launch.py`
   from a terminal with system ROS sourced. The ROS `joy` package provides the SDL game controller driver.
   On Windows, a ROS Pixi environment without `joy` uses its SDL2 runtime to publish the same stick layout.
3. In another operator terminal with the same ROS environment, run `ros2 launch ./ros2/view_latest.launch.py`.

Left stick X controls slew, left Y controls tilt, right Y controls lift and right X controls scoop.
Raw depth stays on the simulator. The operator can also run all three processes on one laptop.

| Topic | Type | Contract |
| --- | --- | --- |
| `/joy` | `sensor_msgs/msg/Joy` | Standard driver output. SDL stick order is left X, left Y, right X, right Y. The launcher sets autorepeat to 20 Hz. |
| `/excavator/command` | `std_msgs/msg/Float32MultiArray` | Shared excavator interface. Four finite valve demands in [−1, 1], ordered slew, lift, tilt, scoop. The mapper publishes at 50 Hz. |
| `/joint_states` | `sensor_msgs/msg/JointState` | Feedback from the applied simulated pose, with joint names and positions in radians. |

An operator with another joystick driver can publish `Joy` in the SDL layout. A policy or
custom controller can publish the four valve demands directly with the joystick mapper stopped.
The simulator's command subscriber uses volatile, best-effort QoS with keep-last depth 1 and
accepts reliable publishers too. An incoming valid command refreshes a 150 ms monotonic
timeout. The 100 Hz hydraulic worker checks it even when rendering stalls. Malformed
commands do not refresh it. If joystick messages stop but the mapper is still running,
the mapper starts sending neutral commands after 500 ms.

For example, to use `/demo/valves`, add
`--ros-args -r /excavator/command:=/demo/valves` at the end of the simulator command
and `command_topic:=/demo/valves` to the teleop launch. The operator launch also accepts
`joy_topic:=/demo/joy`. Inspect the endpoints with `ros2 topic info -v /excavator/command`.
[ROS 2 joy driver and SDL axis layout](https://github.com/ros-drivers/joystick_drivers/tree/ros2/joy)

## Topics and numeric conventions

**Real-robot matching checklist:** keep these names and contracts identical on both sources:

* Observations: `/excavator/heightmap` + `/image`, `/fastdem/mapping/{height,image,age}`,
  `/excavator/maps/metadata`, and optionally `/excavator/cameras/{cabin,arm}/{image_raw,camera_info}`.
* Robot/RViz: `/joint_states`, `/tf` (plus `/tf_static` when used), and `/fastdem/mapping/cloud`.
* Headless gamepad control subscribes to `/excavator/command` and publishes `/joint_states` with
  `/excavator/applied_command`: what the valves were told, in the same order and signs.
  The real robot also exposes `/excavator/joint_angles` (normalized slew, lift, tilt, scoop)
  and `/excavator/feedback_healthy` (`Bool`). These two feedback topics are pending in the viewer.

Match message types, optical/map frames, ground-relative heights, image encodings, QoS and
acquisition-time stamps too. Then `ROS_DOMAIN_ID` can select the source. Consumers use
`use_sim_time:=true` for the simulator and `false` for the real robot's system-time stamps
(`view_latest.launch.py use_sim_time:=false`); this clock setting must switch as well.

| Topic | Standard message / meaning |
| --- | --- |
| `/clock` | `rosgraph_msgs/Clock`, one authoritative data timeline |
| `/tf` | Actual USD body poses, optical frames and ground-relative map frames |
| `/joint_states` | `sensor_msgs/JointState`, URDF angles from current USD poses |
| `/excavator/applied_command` | `std_msgs/Float32MultiArray` [slew, lift, tilt, scoop] the valves were told |
| `/excavator/heightmap` | `sensor_msgs/Image`, 64x64 `32FC1` metres, current front observation |
| `/excavator/heightmap/image` | `Image`, `mono8` front preview |
| `/fastdem/mapping/height` | `Image`, 160x160 `32FC1` metres, accumulated FastDEM surround |
| `/fastdem/mapping/image` | `Image`, `mono8` surrounding preview |
| `/fastdem/mapping/age` | `Image`, `16UC1`, accepted paired updates; 65535 unknown |
| `/fastdem/mapping/cloud` | `sensor_msgs/PointCloud2`, known surround cell centres, XYZ metres |
| `/excavator/maps/metadata` | Transient-local `std_msgs/String` JSON: bounds, resolution, frames, units, clock mode |
| `/excavator/time/host_capture` | `sensor_msgs/TimeReference`: data stamp to host Unix UTC acquisition time |
| `/excavator/time/host_monotonic` | `TimeReference`: data stamp to host steady acquisition time |
| `/excavator/time/source_capture` | Replay only: original selected exposure's host-monotonic time |
| `/excavator/episode` | Transient-local `std_msgs/String` JSON start/end; one episode per replay loop |

Episode bags (`--bags`, `robot_to_bag.py`) hold these topics too, and some of their own. They never hold
`/excavator/command`: playing one cannot move a machine that listens.

| Topic in episode bags | Message / meaning |
| --- | --- |
| `/excavator/cameras/<name>/video` | `foxglove_msgs/CompressedVideo`, AV1, one infrared image per message |
| `/excavator/cameras/<name>/depth/z16` | `Image`, `16UC1` in the camera's own unit, 0.1 mm |
| `/excavator/maps/input` | JSON: the machine pose of a depth pair, from which the converter rebuilds the maps |
| `/excavator/recording` | JSON: how the recording was made: settings, calibration, clock |
| `/excavator/driver` | JSON: who drives from here on, and the part of the dig cycle |
| `/excavator/native_sample` | JSON, real recordings only: the recorder's rows as they were |

Float heights use NaN for unknown cells. Rows decrease X, columns decrease Y. Geometry
comes from the dataset and is published in metadata. Ground is zero height; previews use
ground=128, -120 mm=16, +120 mm=240, unknown=0 (or the configured colour limit).
`excavator_front_map` is level at the ground reference with cabin yaw;
`excavator_surround_map` is level with base yaw. Floating-base teleop anchors the grid to the initial base position and heading, so tipping or slipping does not clear its history. Each depth exposure uses the current camera pose. TF places both maps into stage `world`.
These differ from the older `upper_carriage`-relative height convention.

Sensor/map publishers use reliable, keep-last depth 1. Metadata and events are
transient-local. RViz requests best effort and depth 1, compatible with these publishers.

**Green terrain boxes.** RViz draws one XYZ point per known cell in the fused surround
heightmap. The cloud uses the same acquisition stamp as the map and updates on each
completed map (5 Hz in the live profile). Both raw camera depth streams are optional.

Uncheck **Displays → FastDEM accumulated terrain** on a remote RViz to stop its cloud
subscription. Other viewers can keep theirs. When the last subscriber disconnects,
Isaac skips building and publishing the cloud. To mute it for *all* subscribers at
runtime, use the following command. Set the parameter to `true` to resume on the next map.

```bash
ros2 param set /isaac_terrain publish_map_cloud false
```

For a launch that never offers this topic, pass `--ros-cloud-hz 0`. An explicit positive
cap samples completed maps in data time. Omit `--ros-depth` to keep raw camera depth
local. When enabled, each raw depth image is converted and sent only while its own
topic has a subscriber. Numeric height and age images plus metadata expose the grid
through standard ROS messages.

## Multiple time references, one ROS clock

`--ros-time auto` is the default:

* With `--replay PLAN`, visit **every saved cabin replay pose in order**, without wall-time
  frame skipping. Headers preserve original exposure intervals. Slow rendering therefore
  does not slow recorded motion in a converted dataset. Both synthetic cameras observe
  the same applied pose; the source reference identifies that selected replay exposure,
  not two independently replayed real camera exposures.
* Gamepad mode uses wall time so hydraulic motion and camera exposures follow the host clock.
* For a stationary scene, advance by `1 / map_hz` per captured observation. For live manual scene
  movement choose `--ros-time wall` to retain actual elapsed host acquisition intervals.

`--ros-time fixed` explicitly selects fixed/replay stepping. `wall` retains wall-paced
replay, which can skip saved poses when rendering is slow. Headers, TF and `/clock` use
one timeline starting at 1 second. Replay loops clear FastDEM and begin new episodes,
while ROS time continues increasing. UTC, host steady time and original source time
remain separate TimeReference values. Never alternate them on `/clock`.

Two source frames 0.2 seconds apart remain 0.2 seconds apart in their headers even if
they take 0.6 seconds each to render. For LeRobot v3 conversion, group by episode,
subtract its first data stamp, align modalities by acquisition headers and resample to
the chosen FPS. Do not assign 5 Hz frames consecutive 30 FPS indices: that speeds motion
up sixfold. Preserve source/host references as extra features or a sidecar when needed.
Video timing and tabular timestamps must agree with the dataset FPS; 30 Hz resampling
does not create additional independent camera observations.

See the [LeRobot v3 format](https://huggingface.co/docs/lerobot/main/lerobot-dataset-v3)
and [dataset API](https://huggingface.co/docs/lerobot/en/api/datasets).

Start recording before the simulator. Discovery gets a 3-second grace period, adjustable
with `--ros-start-delay SECONDS`:

```bash
ros2 bag record --use-sim-time -o logs/rosbags/latest \
  /clock /tf /joint_states /excavator/episode /excavator/maps/metadata \
  /excavator/time/host_capture /excavator/time/host_monotonic /excavator/time/source_capture \
  /excavator/heightmap /excavator/heightmap/image \
  /fastdem/mapping/height /fastdem/mapping/image /fastdem/mapping/age
```

### Teleop episodes for LeRobot

In gamepad mode one reset is one episode. On the teleop pad, A keeps the take (its end event says
`"success": true`) and B discards it; either resets the scene and starts the next episode. B/R in the Isaac
window counts as a keep. Each start event carries `--task` and, from the sand config, the episode's soil
parameters (load gains and `min_soil_speed` included) and terrain draw; pass `--sand-seed` to redraw them on every
reset. Record these sessions with system ROS sourced:

```bash
ros2/record.py ros2/kaivuri_ir.json logs/bags/session-001 --sim
```

Use matching domain/middleware settings. Headers remain the acquisition-time authority
even if bag receipt times differ due to scheduling. During playback stop the simulator
and use one clock owner. If `ros2 bag play --clock` generates `/clock`, exclude recorded
`/clock` from the selected playback topics.

## Optional sensor streams

`--ros-cameras` publishes `/excavator/cameras/<name>/{image_raw,camera_info}`. Images are
calibrated `mono8`. Wall-clock demos use the IR cadence. Fixed/source-time exports pair every IR capture with a map. ROS replay defaults to 640×480 IR and gamepad mode defaults to 224×168. Use
`--ir-width 224` to match the 224×168 demo and its scaled camera intrinsics.
The bundled calibration supports 640×480, 320×240 or 160×120 depth with
`--depth-divisor 1`, `2` or `4`. Requested raw depth defaults to native resolution.
Depth and its CameraInfo use the actual map exposure stamp and intrinsics. The arm retains
recorder orientation and fitted appearance; its optical TF, principal point and
tangential coefficients match that rotation. IR2 and depth have separate frames,
preserving the arm stereo baseline. Add camera topics explicitly when recording them.

`--ros-depth` publishes `/excavator/cameras/<name>/depth/{image_raw,camera_info}`.
Depth is converted from recorder 0.1 mm Z16 into ROS `16UC1` millimetres. The arm's pixels stay turned by 180°, as its
infrared images and as on the robot, and so do its `arm_camera` frame and principal point. Zero is invalid. Ideal rendered
depth has no empirical real-camera correction. RViz enables both IR displays and
shows frames when the simulator publishes them.

## Validation

CPU contract tests require no ROS installation or Kit renderer:

```bash
uv run --no-sync python -m pytest -q --noconftest tests/test_ros_viewer.py tests/test_depth_mapping.py
```

On Ubuntu, verify bridge startup and then:

```bash
ros2 topic info /fastdem/mapping/cloud --verbose
ros2 topic echo /excavator/maps/metadata --once --qos-durability transient_local
ros2 run tf2_ros tf2_echo world excavator_surround_map --ros-args -p use_sim_time:=true
ros2 bag info logs/rosbags/latest
```

Compare numeric height/age grids with `latest.npz` at the same sample; verify world
registration in RViz and increasing acquisition stamps across replay loops. Measure
wall throughput separately from simulation-time topic rates. Depth rendering and
local mapping still consume GPU/CPU time.

The adapter reads the paused USD poses authored by replay or Kit gamepad control. Playing the physics timeline
is rejected because live PhysX/Fabric pose synchronization has not been integrated.
ROS valve commands drive gamepad mode.
On Ubuntu 26.04, the bundled Jazzy bridge and the system Lyrical RViz were
verified together with both IR images, calibration, maps, and TF at matching capture stamps.
