# Noise on the real machine

What the real excavator's sensors and commands look like when nothing should be changing, and how to imitate it here.
Nothing in this note is implemented yet, except the valve noise and command delay in `dig_expert.py`.

"Measured" numbers come from recordings. "Suggested" ones are starting points for training and are not measured.

## Short version

| Signal | Measured on the real machine | Suggested nominal model (scale 1) |
| --- | --- | --- |
| Depth, one pixel over time | 0.2 mm at 0.35 m, 0.4 at 0.45, 1.0 at 0.65, 1.4 at 0.75, 2.8 at 0.85 | σ = max(0.2, 2.9 · z^2.5) mm, z in metres, new every frame, blurred over the image (below) |
| Map height, same sand from another slew angle | offset SD 0.8 mm, up to 2.4 mm between two poses | a fixed camera mount error per episode |
| Front map, cells that come and go | 2–4 % of cells while still | dropout in depth, mostly at edges |
| Joint angle, machine still | SD 0.0015° slew, 0.003–0.004° boom, arm, bucket | negligible; model bias and drift instead |
| Gyro, machine still | SD 0.05–0.07 °/s per axis | only if a policy reads the gyro |
| Accelerometer, machine still | SD 1–3 mg per axis | only if a policy reads it |
| Infrared, 640×480 raw | variance = 0.05 + 0.0047 · grey (SD 0.35 dark, 1.0 bright) | the same, before any resize |
| Command, stick to valve | no noise: applied equals requested, one 10 ms step later | none on the recorded action |
| Valve response to a command | not separable from load and dynamics | gain, delay and slow drift per episode |

Random noise is small. The errors that do not average out (mount, joint offset, valve response) are larger or unknown,
so randomize those first.

## Where the numbers come from

| Recording | Used for |
| --- | --- |
| `heightmap_tests_complete`, 7 episodes, 9 min, 2026-11-25 | depth, maps, IMU, joints, commands |
| `soil_shadow_data`, 4 still stretches of 15–48 frames, 2026-12-08 | infrared (uncompressed there) |

"Still" means zero command on all four joints for at least 1 s, after a 0.3 s settling time (none at an episode start).
Samples are at 100 Hz, depth at 30 Hz. The pump ran throughout, so its vibration is included and a pump-off floor is
unknown. It is one machine on two days.

## Depth and height maps

- Noise grows with range a little faster than z². The formula fits to 0.8 m and reads low beyond it (1.9 against a
  measured 2.8 mm at 0.85 m). It is independent from frame to frame (lag-1 correlation −0.02).
- It is **not** independent between pixels. Cabin camera correlation along a row is 0.90 at 1 px, 0.84 at 2, 0.72 at 4,
  0.45 at 8, 0.11 at 16. White noise blurred with a Gaussian of about 4.5 px for 92 % of the variance, plus 8 %
  unblurred, is close; rescale the sum to the wanted SD. Independent pixel noise averages away inside a map
  cell and is far too kind.
- Both cameras agree up to 0.5 m. Beyond that the arm camera was worse (1.6 mm at 0.65 m), from few samples.
- The front map changes by a median 0.43 mm SD per cell while still (90 % of cells under 0.6–1.6 mm). It is stored in
  whole millimetres, so most of that is rounding; take noise from depth, not from the maps.
- Cells at edges can jump by 30 mm or more when they switch between surfaces.
- On undisturbed sand in episode 2, map height shifted with the slew angle: −1.7 to +0.9 mm against the first pose over
  50° of slew. After removing that offset, two views still differ by 0.2–0.7 mm (robust SD). Likely causes are camera
  mount and cabin tilt errors. The true sand height was not measured, so absolute map error is unknown.

## Joint angles and IMU

- Angles come from the IMU board's fusion filter. Their small error is slow, not white: lag-1 correlation is about 0.96
  at 100 Hz. White noise on joint angles would be the wrong shape.
- While still, boom, arm and bucket creep at a median 0.02–0.03 °/s. That can be real hydraulic creep.
- Slew has no absolute reference. It drifted at a median 0.003 °/s while still, about 0.2° per minute.
- After a move the arm rings at 7–10 Hz, with 0.3–1 °/s on the gyros for a second or more. That is real motion, not
  sensor noise. The sim has no such ringing to match unless the hydraulic model produces it.
- During motion, gyro content above 20 Hz is about 2–11 times the still level. Vibration and sensor noise cannot be
  separated there.
- Constant joint offsets cannot be seen in this data. They need an outside reference such as a plumb line or touch test.

## Commands and valves

- The stick reads exactly zero at rest and the applied command matches the request to rounding. Variation in a
  recorded command is the operator.
- The controller adds a 33 Hz, ±25 µs sine to the boom, arm and bucket pulses while their valve is open. It is
  deliberate dither, not noise, and slew has none.
- A linear model of the last 0.4 s of commands explains 94 % of slew, 84 % of arm, 77 % of boom and 76 % of bucket
  speed variance on held-out data. The rest is load, pump sharing, nonlinearity and noise together. **Do not use it as a
  noise level**; repeated identical commands without load would be needed for that.

## Adding it to the sim

1. **Depth: in `recorded_depth` (`depth_mapping.py`), before rounding to Z16.** Both the live and the batched
   path go through it. Leave zero pixels at zero.
2. **Better for datasets: in `OfflineMapper.update` (`offline_maps.py`), on the `z16` images.** `collect_batched.py`
   already stores clean depth and rebuilds the maps later, so one recording can be converted at several noise levels.
   Keep the raw log clean.
3. **Mount error:** perturb the camera poses given to the mapper, not the rendered camera. Fixed per episode.
4. **Joints:** add bias and slew drift to the state the mapper and the policy see, never to `motion.position`. Use the
   same error for both, because on the robot both come from the same IMUs.
5. **Valves:** `SteppedWorker` draws new noise every frame, which the valves partly average out. Add a per-episode gain
   per joint as well.
6. **Infrared:** add it at 640×480 before the resize to 224×168, which removes part of it.

Suggested ranges, drawn once per episode:

| Error | Low | Nominal | High |
| --- | --- | --- | --- |
| Noise scale on depth and infrared | 0.5 | 1 | 3 |
| Extra depth dropout | 0 % | 3 % | 10 % |
| Camera mount rotation, SD per axis | 0° | 0.15° | 0.5° |
| Camera mount shift, SD per axis | 0 mm | 1 mm | 3 mm |
| Joint offset, SD per joint | 0° | 0.2° | 0.7° |
| Slew drift | 0 °/s | 0.003 °/s | 0.02 °/s |
| Valve gain, SD per joint | 0 % | 5 % | 15 % |
| Valve noise, already in `RANGES` | 0 | 0.015 | 0.03 |
| Command delay, already in `RANGES` | 0 ms | 20 ms | 40 ms |

Draw the scale log-uniformly, so there is as much training below the real level as above it. Keep 10–20 % of
episodes free of noise, and evaluate separately at scale 0, 1 and 3. Log every draw with the episode, as `dig_expert.py`
does, and keep the recorded action free of noise.

To check an implementation, hold the sim still and repeat the depth measurement: SD against range and the pixel
correlation should match the figures above at scale 1.

## Still to measure

- Pump off against pump on, 60 s each, machine still.
- Joint offsets against a plumb line or touch points, and map height against a known flat board.
- The same command step repeated 20 times per joint without load, for valve repeatability.
