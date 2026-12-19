# Sim vs real audit scripts (2026-12-17, human drive `/data/datasets/human-driving-demo001`)

Rough analysis scripts, run with `../.venv/bin/python` (plots: `/home/joel/IsaacLab/.venv/bin/python`).
- `load.py`: real takes (30 Hz frame rows) and the sim dataset, both in the sim's joint convention.
  Real `requested_action` is the native valve command = the sim valve; times [1,-1,-1,1] gives the sim action.
- `crosstalk.py`: real commands through the sim's valve model, 1 s windows after 0.5 s warm-up, split by the
  other valves active. `simgate.py`: the same for the expert's sim runs (how much the sim's sand slows the arm).
- `slewcheck.py`, `scoop.py`: slew and free-stroke checks. `bandwidth.py`: valve model response vs frequency.
- `style.py`, `endstops*.py`: command style and end-stop pressing, human vs expert vs models.
- `sheet.py`: real frames beside the sim frame with the nearest joint angles. `slowed.py`, `stuck.py`: take 5.
Never use the slew angle (gyro-integrated, drifts). Take 1 had a stuck slew.
- `replay_policies.py`: the trained models on the real drive, no machine involved; `replay_dumps.py`, `replay_video.py` read its result.
- `air_dynamics.py`: the real arm against the sim hydraulics at 100 Hz, bucket in the air: reaction time, coasting, drift over 0.5-4 s.
