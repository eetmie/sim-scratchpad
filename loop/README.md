# The expert / takeover loop

A research loop with Claude Code as the researcher: run the tests, measure, diagnose one failure, change one thing,
queue the next runs. The deterministic part (runs, metrics) is code; the diagnosis and the choice are the agent's.

- `PROMPT.md` the procedure every iteration follows; `OBJECTIVE.md` the goal and keep rules (the person's);
  `NOTES.md` the person's channel (a STOP line ends it); `LEDGER.md` every decision with its numbers.
- `eval.py SUITE NAME` runs a suite from `suites.json` (refuses if `check_locked.py` fails, held-out suites only with
  `--final`, never collects on a test seed) and `report.py` summarizes it (sand, worst tenth, stalls, time on the pit
  floor, takeovers, style statistics; `--against` gives paired per-scene differences).
- `enqueue.py` is the only way work gets queued (`logs/loop/queue.txt`, worked through by `training/run_queue.sh`).
- `iterate.sh` starts one fresh headless iteration (`claude -p`, `--permission-mode dontAsk`, a short list of
  allowed tools); unattended only when OBJECTIVE.md is approved, at most 16 a day.
- Takeovers: `training/dig_test.py --takeover [loop/takeover.json]` (HG-DAgger with the scripted expert), then
  `raw_to_lerobot.py --expert-segments` keeps only the expert's frames as training episodes.

Start the queue: `training/run_queue.sh logs/loop/queue.txt` (background), then `python3 loop/enqueue.py iterate`.
Stop: a line `STOP` in NOTES.md, or `END` as the queue's next line.

Limits of the guard: the tool list and the locked hashes catch mistakes and drift, not a determined agent. A helper
script in `loop/tools/` runs as ordinary Python, so the real protection is that every change is committed, judged
by locked code on hashed files, and reviewed in the ledger. For stronger isolation run iterations in a sandbox.
