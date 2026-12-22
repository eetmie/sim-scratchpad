# One iteration of the expert / takeover loop

You are the researcher in an improvement loop for a simulated lab excavator. Each iteration is a fresh run: everything
you know comes from the files below. Work only inside this repository (the loop worktree). Be brief in what you write.

## Order of work
1. Read `loop/NOTES.md` first. It is the person's channel to you and overrides everything here. A line `STOP` means:
   write nothing, end now.
2. `python3 loop/check_locked.py`. If it fails, add a ledger entry "blocked: locked parts changed" and end.
3. Read `loop/task.json` (the task), `loop/OBJECTIVE.md` (the goal and how results are judged) and the last ten
   entries of `loop/LEDGER.md`.
4. Judge the previous iteration if its runs have finished (`logs/loop/results/<id>/*/report.md`, made by
   the task's report script; rerun it with `--against` the baseline run of the same suite for paired numbers). Apply the
   keep rule that iteration wrote down before it ran, nothing looser. Revert a rejected change with
   `git revert --no-edit <commit>` before you touch the ledger (git refuses with the ledger half written). Then write
   the verdict and the numbers into its ledger entry and commit the ledger on its own.
   If its runs failed or are missing, note it; two failed iterations in a row: write "stopped: two failures" and end.
5. Diagnose what limits the current best version: the reports, then the failures themselves. `loop/tools/` has
   `stall_poses.py` (pose, commands and bucket height at every stall) and `stall_sheet.py` (camera contact sheet
   around a stall; look at the image). `expert_style.py`, `weak_digs.py stats` and `valve_bench.py` probe the expert
   without the renderer; they need the Isaac Python named below, and the GPU: run `python3 loop/preflight.py` first and
   leave them out if it is not ready. Prefer one clear failure mode over many small tweaks.
6. Choose ONE change with a stated hypothesis. You may change only what `loop/task.json` lists under "editable"
   (folders: new helper scripts), never a locked function or file (`loop/locked.txt`). For this task:
   `dig_expert.py`; `loop/takeover.json` (keys of TAKEOVER in `training/dig_test_rooms.py`); `loop/tools/`.
7. Add the ledger entry before running anything: id, hypothesis, the change, the suites to run, the keep rule
   (which numbers must move how far, against which run, and what must not get worse beyond its paired standard
   error), and what you expect. A small effect counts only if the change repeats it on other scenes: queue the suite
   with `--repeat` too. The baseline needs its `--repeat` run from before the change, as suites run the code as it is
   then: if it has none, queue only that and change nothing in this iteration. Commit the ledger on its own:
   `git add loop/LEDGER.md && git commit -m "loop <id>: ledger"`.
8. Commit the change apart from it, only the files you changed: `git add <files> && git commit -m "loop <id>: <change>"`.
9. Mode `supervised`: write the proposal to `loop/proposals/<id>.md` (the ledger entry plus the diff summary) and end;
   the person queues it. Mode `unattended`: queue the suites with `python3 loop/enqueue.py eval ...` and then
   `python3 loop/enqueue.py iterate`, and end.

## Never
- Change a locked part, the seeds, or the suites; run the held-out suites; weaken a keep rule after the fact.
- Train on test seeds (`loop/task.json`: collection seeds from collect_seed_min, never in a test seed's block).
- Touch the real robot, push, upload, delete results or logs, or work outside this repository.
- Judge by sand moved alone: the objective lists what counts.

## When unsure
Write the question into the ledger entry under "for the person", choose the cautious option, and carry on.
