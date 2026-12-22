# The expert / takeover loop

A research loop with Claude Code as the researcher: run the tests, measure, diagnose one failure, change one thing,
queue the next runs. The deterministic part (runs, metrics) is code; the diagnosis and the choice are the agent's.

- `PROMPT.md` the procedure every iteration follows; `OBJECTIVE.md` the goal and keep rules (the person's);
  `NOTES.md` the person's channel (a STOP line ends it); `LEDGER.md` every decision with its numbers.
- `eval.py SUITE NAME` runs a suite from `suites.json` (refuses if `check_locked.py` fails, held-out suites only with
  `--final`, never collects on a test seed, never overwrites results or mixes code under one NAME; `--repeat` runs the
  suite's other scenes; `SUITE.version.json` says which code ran) and `report.py` summarizes it (sand, worst tenth, stalls, time on the pit
  floor, takeovers, style statistics; `--against` gives paired per-scene differences).
- `preflight.py` says whether the computer is ready: disk, memory, a free GPU. `eval.py` asks it before every suite,
  runs one suite at a time, and with `--wait HOURS` (12 for queued suites) waits for memory and the GPU.
- The valve models come from the worktree `../Isaac-hydraulic-actuator-load-gate` (`actuator_repo.py`), apart from the
  checkout new models are trained in, and are locked like the sim. If it is missing:
  `git -C ../Isaac-hydraulic-actuator worktree add ../Isaac-hydraulic-actuator-load-gate load-gate`.
- `enqueue.py` is the only way work gets queued (`logs/loop/queue.txt`, worked through by `training/run_queue.sh`).
- `iterate.sh` starts one fresh headless iteration (`claude -p`, `--permission-mode dontAsk`, a short list of
  allowed tools); unattended only when OBJECTIVE.md is approved, at most 16 a day.
- Takeovers: `training/dig_test.py --takeover [loop/takeover.json]` (HG-DAgger with the scripted expert), then
  `bag_to_lerobot.py --expert-segments` keeps only the expert's frames as training episodes.

Start the queue: `training/run_queue.sh logs/loop/queue.txt` (background), then `python3 loop/enqueue.py iterate`.
Stop: a line `STOP` in NOTES.md, or `END` as the queue's next line. Started again, the queue goes on after the last job
it began (`queue.txt.done`).

Limits of the guard: the tool list and the locked hashes catch mistakes and drift, not a determined agent. A helper
script in `loop/tools/` runs as ordinary Python, so the real protection is that every change is committed, judged
by locked code on hashed files, and reviewed in the ledger. For stronger isolation run iterations in a sandbox.
