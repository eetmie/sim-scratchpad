# Ledger

One entry per iteration, newest last. Written before the runs (hypothesis, change, suites, keep rule), completed after
(numbers, verdict). Baselines are iteration it000.

## it000 baseline (2026-12-18)
- What: the expert and cabin_arm as of the loop baseline commit; no change.
- Runs: expert_clean, expert_long, policy_long (cabin_arm), collect_takeover smoke test.
- Known from before the loop (logs/dig_long): cabin_arm on the pit floor 14.9 % of 4-minute runs, 4 stalls over 6 s
  in 8 scenes; expert 0.5 %, none.
- Video: logs/loop/videos/expert_it000_10x.mp4 (tools/auto_dig.py, seed 1, 10 min, 2 cycles per episode, the demo's
  camera). 11 episodes, 540-1645 ml, no stalls; episode 3 discarded: carry and dump timed out with the bucket held at
  the container's far rim, still holding sand (video 18-20 s).

## smoke tests of the takeover mode (2026-12-18, by the person's session, not loop iterations)
On the 4-minute test scenes (seed 910000, episode 0 of rooms 0-3), so their takeover data is never trained on.
- smoke_takeover (cabin_arm, defaults: floor and stall hand back after "raise"): 30 takeovers, all floor, all
  handed back; sand 3899 ml vs 3344 without takeovers (+555 ± 230 paired, 4 scenes); bucket on the floor 13.8 % vs
  27.5 %. But the policy goes straight back down: room 2 needed a takeover every 5.5 s from 133 s to 223 s and rooms
  1 and 2 hit the 12 per scene cap. Load at takeover is small (27-195 ml), so a rescue need not protect a load.
  Converter: 30 episodes of 45-62 frames (1634 frames).
- smoke_takeover_curl (floor and stall hand back after "curl": the expert raises, reaches a site with sand and
  scoops, then hands back as the load lifts): 13 takeovers (vs 30), all floor; sand 4281 ml, worst scene 2924
  (vs 3899 / 1962 raise-only, 3344 / 1742 none); on the floor 4.5 %, longest 3 s (vs 13.8 %, 48 s); no stall over
  6 s; contact 3.9 s (vs 20.2). Hand-back loads 124-710 ml: the policy carries them to the container itself.
  Converter: 13 episodes, 4688 frames. Only 4 scenes and one run (sand +382 ± 300 paired), but the counts are clear.
  Decision: floor_after defaults to "curl". stall_after stays "raise" until a stall takeover has been seen (a stalled
  bucket may be loaded).

## it001 (2026-12-18, supervised; the person asked for both changes after watching the it000 video)
- Person's notes: "ep3 does indeed hit the container edge. setup dump to be bit higher. Also, try to avoid joint
  extremes (sometimes they are needed), e.g. ep5 the expert avoid touching the sand pile by driving the links to their
  end stops. no need to do that there. I do understand that the reaching needs full arm extension!"
- Hypotheses: (1) the carry and pour sit 0.10 m over the container top, and the real path sags below the planned one
  (joints arrive at different times), so with the container shifted or turned the bucket meets the far rim; 4 cm more
  height clears it. (2) Over a tall pile the transit height comes from the highest sand anywhere in the pit, and the
  boom-only raise with the arm still out from the pour asks for more than the joints have, so they go to their stops.
- Measured on it000 (seed 1, 10 min): bucket on its curl stop for 58-72 % of lift, swing and carry; in episode 5's reach
  the boom sits at its top stop 3.4 s and the arm at full extension 3.8 s. That dig site is the pile itself, so the
  hover (pile top + 7 cm = 0.28 m over the rim) is what asks for full extension, not sand elsewhere in the pit:
  hypothesis 2 was wrong about the pit-wide maximum, right about the boom-only raise.
- Change (dig_expert.py, one commit, three edits the person's notes ask for): POUR_ABOVE 0.10 -> 0.14 m; transit poses
  keep 6 deg from the stops, lowering the hover to no less than 2 cm over the sand along the cut, and the boom-only
  raise stops 6 deg short; the curl stops 4 deg short of the bucket's stop (the human sits a few degrees off it).
- Looked at before the runs: seed 1 up to episode 6 with the change (episode 3 kept, no timeouts). So the seed-1
  session is not independent evidence; the two suites are. The curl edit alone moves the "within 3 deg" count, so
  read the end-stop numbers per joint.
- The first it000 runs were cut off by a session restart (32 of 40 scenes, results/it000_interrupted); both rerun.
- Suites: expert_clean, expert_long (against it000 of the same suites), joint_extremes seed 1 (10 min) against
  it000, and a 10x video of seed 1 for the person.
- Keep rule, all of:
  - carry and dump phase timeouts fewer than it000 in expert_clean + expert_long + the seed-1 session together;
  - time near an end stop outside the reaching phases (reach, approach, penetrate, scoop) at most half of it000's,
    in expert_clean and expert_long;
  - sand mean and worst tenth not lower than it000 by more than the paired standard error, in both suites;
  - cycles per minute not lower by more than 0.1; reversals per minute stay within 30-45; no new stall over 6 s;
    contact and end-stop-pressing seconds not higher by more than their paired standard error.
- Expected: carry and dump timeouts go to zero; transit and pour time near the stops falls sharply; sand about the same.
- Results (it000 -> it001; paired difference ± standard error):
  - carry and dump timeouts, suites + seed-1 session: 4 -> 0. Met.
  - near an end stop outside reaching: clean 12.27 -> 1.05 s/min, long 11.02 -> 0.90. Met. Most of it is the curl edit
    (scoop high 11.4 -> 0.9), which by design parks the bucket just outside the 3 deg count; independent of that, the
    boom near its top stop fell 1.43 -> 0.12 s/min (clean) and pressing an end stop fell 0.6 -> 0.0 s and 2.1 -> 0.1 s.
  - sand: clean 955 -> 988 ml (+33 ± 27), worst tenth 605 -> 648; long 4067 -> 4105 (+38 ± 130), worst 3277 -> 3228. Met.
  - cycles/min: clean -0.050, long -0.094 (limit -0.1). Met, barely. Reversals 42.1 and 41.1; stalls over 6 s 2 -> 0.
  - contact: clean -0.57 ± 0.41 s; long +0.026 ± 0.025 s. NOT met to the letter, by 0.0014 s (one scene, 0.2 s in 4 min).
- Verdict: one criterion missed by a hair, so the rule as written does not say keep; for the person to decide.
- Unexplained: the seed-1 end-stop session's episode 4 poured 251 ml (it000: 889; the same episode in the video: 946).
  Runs of one seed are not identical, so single episodes do not compare.
- Video: logs/loop/videos/expert_it001_10x.mp4, 12 episodes, all kept, no timeouts.
- Decision (the person, 2026-12-18, after watching the video: "Current status looks good!"): KEEP, with the contact miss
  known. it001 is the baseline expert from here on.

## it002 (2026-12-18, supervised; the person asked for the empty-bucket fix and to see the weak episode)
- Person's notes: "1. Yes this needs to be fixed. Also we dont esnt to train in the empty scoop, so the empty fix data
  should come from 'already scooped' state. 2. Yes, longer episoder will help. You can even start the env from some
  pseudo-random pose (not inside collisions)". Point 4 was to show the weak 251 ml episode.
- Measured on it001 (loop/tools/weak_digs.py): the weak episode was caught on the third repeat of seed 1 episode 4
  (125 and 73 ml in the bucket against 575 and 379 in a good run of the same scene; video
  logs/loop/weak/film/good_vs_weak_3x.mp4). Cause: the sand holds the bucket for half a second, the boom relief raises
  the boom 2-4 deg, and it stays raised, so the rest of the cut skims. In new scenes (seed 520000) nearly all loads
  under 150 ml came with a relief.
- Change: (1) the boom goes back down to the planned cut at 2 deg/s once the bucket moves again; (2) a bucket with under
  150 ml after the lift digs again instead of carrying it, at most 3 times a cycle. One commit, two edits: the first
  makes weak scoops rare, the second catches the rest.
- For collection only, off in every suite (DigExpert.vary): drawn start poses, loads that vanish on the way, and
  segment marks so that failed scoops stay out of training. Checked by a smoke collection (seed 530000), not by a suite.
- Keep rule, all of:
  - loads under 150 ml at most half of it001's share in the seed-520000 session (40 model minutes);
  - sand mean and worst tenth not lower than it001 by more than the paired standard error, expert_clean and expert_long;
  - the empty bucket carried to the container in at most 2 of 20 scenes of expert_empty (18 of 20 before it001);
  - cycles per minute not lower by more than 0.1; no new stall over 6 s; carry and dump timeouts not more.
- The sand itself changes in it003, so it002 is measured in the old sand, against it001.
- Results (it001 -> it002; paired difference ± standard error):
  - loads under 150 ml, seed-520000 session, 100 scoops each: 7 -> 0; under 300 ml 10 -> 6. Met. Scoops with a boom
    relief: 37-323 ml (9 scoops) -> 283-647 ml (11 scoops). The re-dig was never needed, the boom's return was enough.
  - empty bucket carried: 0 of 20 scenes (18 of 20 before it001), dug again in all 20. Met.
  - sand: clean 988 -> 1009 ml (+21 ± 13), worst tenth 648 -> 674; long 4105 -> 4374 (+270 ± 180), worst 3228 -> 3200. Met.
  - cycles/min 2.05 -> 2.00 and 2.31 -> 2.28; stalls over 6 s none; phase timeouts none. Met.
- Verdict: KEEP, every criterion met. The person approved the two fixes before the runs.

## it003 (2026-12-18, supervised; a change to the sim's sand, not to the expert)
- Person's note: "3. You can mimic the real demo commands, as they work irl?"
- Measured (loop/tools/real_strokes.py, 33 dig strokes of the real drive, the real height map laid into the pit): in
  sand the real tilt makes 0.64 of the free valve model's travel against 1.03 in matched air moves (same direction), at
  every cut depth (0.47-0.62 from 0-2 to 6-12 cm); the sim's made 0.92. Scoop agrees (real 0.91, sim 0.92). Lift has too
  few windows in the sand to say. An extra cutting force linear in depth did not fit better than a larger arm load gain.
- With the real commands played freely from the start of each stroke (2 s), sim tilt travel / real: 1.46 at load_arm 1,
  1.08 at 5, 0.99 at 8; correlation 0.97 -> 0.99. Fitted and checked on the same 33 strokes of one drive.
- Change (config/sand.json only): load_arm 1.0 -> 6.5, randomized 4-9 instead of 0.4-2.0.
- All suites change with it: it003 is the new baseline, and it000-it002 numbers do not compare with later ones.
- Keep rule, all of: the expert in the new sand has no stall over 6 s, at most 2 phase timeouts in expert_clean +
  expert_long, and a worst-tenth load per scene of at least 80 % of it002's in both suites.
- Tried before the runs: seed 521000, 14 minutes: 34 scoops of 308-819 ml, no stalls, 2 reliefs.
- Results (it002 in the old sand -> it003; paired difference ± standard error):
  - no stall over 6 s, no phase timeout in either suite. Met.
  - worst tenth: clean 674 -> 654 ml (97 %), long 3200 -> 3122 (98 %). Met (limit 80 %).
  - for the record: sand clean 1009 -> 996 (-13 ± 9), long 4374 -> 4130 (-244 ± 110); cycles/min 2.00 -> 2.00 and
    2.28 -> 2.19; pit floor 0.3 and 0.6 % of the time.
- Verdict: KEEP, every criterion met. New baseline for all later runs.

## it004 (2026-12-18, supervised; a deeper cut)
- Person's note, after the weak-scoop video: "Doesnt look bad at all, though could go little deeper".
- Measured: the expert plans a 6 cm cut and reaches 5.5 cm (median of the deepest point per scoop); the human's strokes
  reach 8.1 cm (10th-90th percentile 5.1-10.1, 33 strokes).
- Tried in the it003 sand, seed 521000, 20 model minutes each (loop/tools/weak_digs.py stats --depth):
    planned   load ml mean (p10)   deepest median   reliefs   teeth under 1 cm from the pit floor   s/scoop
    6.0 cm    520 (373)            5.5 cm            4 of 48   3                                     16.1
    7.5 cm    643 (482)            6.5 cm           12 of 48   4                                     16.7
    9.0 cm    766 (585)            6.7 cm           21 of 46   9                                     17.3
  No stalls, timeouts or loads under 150 ml in any of them.
- Change: AutoDig depth 0.06 -> 0.075 m. Not 9 cm: nearly half its scoops need a boom relief, and it comes near the
  pit floor twice as often, where the policies get stuck. "A little deeper" is what was asked.
- Keep rule, all of, against it003 (same sand): sand mean higher by more than the paired standard error in expert_clean
  and expert_long; no new stall over 6 s; phase timeouts at most 2 more; bucket on the pit floor at most 1.0 % of the
  time; cycles per minute not lower by more than 0.15.
- Results (it003 -> it004, same sand; paired difference ± standard error):
  - sand: clean 996 -> 1146 ml (+150 ± 17), worst tenth 654 -> 771; long 4130 -> 4674 (+543 ± 90), worst 3122 -> 3186. Met.
  - stalls over 6 s none, phase timeouts none. Met.
  - pit floor: clean 0.3 -> 0.4 %, long 0.6 -> 0.8 % of the time, longest 3 s. Met (limit 1.0 %).
  - cycles/min 2.00 -> 2.00 and 2.19 -> 2.16. Met.
- Verdict: KEEP, every criterion met. Video for the person: logs/loop/videos/expert_it004_10x.mp4 (seed 2, 4-scoop
  episodes, drawn starts, vanishing loads; 5 whole episodes kept, no timeouts). Collection waits for the person's yes.

## Model v2_cabin_arm (2026-12-19, supervised; first model on sand_splat_02)
- Data: 10.4 h of the it004 expert plus 86 takeovers (18 min) of cabin_arm and cabin_arm_noisy_changed. Same recipe as
  cabin_arm_noisy_changed except brightness 0.5-3.5x. No keep rule was written before this run: it is a new baseline.
- Results against old_noisy_changed (same sand, same scenes; paired difference ± standard error):
  - sand: clean 976 -> 1093 (+118 ± 44), messy 990 -> 1122 (+132 ± 50), long 3692 -> 4541 (+849 ± 220).
  - worst tenth: clean 567 -> 303, messy 456 -> 179, long 2255 -> 2889.
  - empty bucket dug again: 1 of 20 -> 19 of 19 (one scene never got a first load).
  - stalls over 6 s (clean, messy, long, empty): 1, 2, 0, 3 -> 4, 4, 1, 3. Pit floor time, clean: 1.5 -> 3.9 %.
- Diagnosis (stall_poses.py, stall_sheet.py): 11 of 12 stalls are a loaded bucket with the teeth on the pit floor, lift
  about -12 deg, tilt commanded in, boom not raised. About 5 separate layouts; clean, messy and empty share theirs.
- Next: takeovers of this model. Check first what it holds when it gets stuck: the floor takeover shows a fresh scoop
  elsewhere, which is wrong for a full bucket.

## Takeover change: finish a loaded scoop (2026-12-19, supervised; changes locked training/dig_test_rooms.py)
- Measured first (takeovers only after 5 s stuck, 40 clean test scenes, for diagnosis only, never for training): all 5
  long stalls of v2_cabin_arm had 292-950 ml in the bucket. The floor rescue opened it and dug elsewhere (14 s).
- Change: a bucket stuck in the sand with 150 ml or more eases its boom up by at least 1.5 cm and curls shut
  (dig_expert.FinishScoop), handed back as the load lifts. Under 150 ml it digs a fresh scoop as before. Tests without
  takeovers run the same code as before.
- Tried on 20 of the same scenes: 4 of 4 loaded rescues done in 1.2-1.5 s with 91-98 % of the load kept; the fifth
  takeover held 130 ml and dug a fresh scoop.
- Next: 64 four-minute scenes of v2_cabin_arm with takeovers (seed 563000), then a retrained model, v3_cabin_arm.
- Keep rule for v3_cabin_arm, written before its data exists, all of, against v2_cabin_arm in the same scenes:
  - stalls over 6 s in clean + messy + long + empty at most 6 (v2: 12);
  - worst tenth at least the old model's in clean and messy (567 and 456 ml);
  - sand mean in clean, messy and long not lower by more than the paired standard error;
  - an empty bucket dug again in at least 18 of the 20 scenes.

## v3_cabin_arm: data and recipe (2026-12-19, written before the training started)
- Takeovers of v2_cabin_arm: 64 four-minute scenes, 39 takeovers (9 an hour). 24 were loaded buckets on the pit floor:
  24 of 24 freed in 1.1-2.1 s with 83 % of the load or more kept (median 96 %). 15 others, 13 of them nearly empty on the floor.
- Training data: v2's plus these 39. The loaded rescues are about 1.5 s long, so each is shown 40 times an epoch
  (train.py --repeat). 11 of the 86 old takeovers opened a bucket with 150 ml or more to dig elsewhere: left out.
  Everything else as v2: recipe, steps, the 64 held-out episodes.
- Also seen, not addressed: 6 pauses of 6-24 s in the air (0.5 % of the time) with all valves in the dead zone, mostly
  just over the sand or at the start. No takeover trigger covers them (the stall trigger needs a command past the dead
  zone).
- Results (2026-12-20; v2_cabin_arm -> v3_cabin_arm, same scenes; paired difference ± standard error). Training 1 h 52 min,
  held-out loss 0.1355 -> 0.1293.
  - stalls over 6 s (clean, messy, long, empty): 4, 4, 1, 3 -> 3, 5, 0, 3, so 12 -> 11. NOT met (limit 6).
  - worst tenth: clean 303 -> 607, messy 179 -> 504. Met (567 and 456).
  - sand: clean 1093 -> 1153 (+60 ± 44), messy 1122 -> 1130 (+8 ± 33), long 4541 -> 4667 (+126 ± 130). Met.
  - empty bucket dug again: 19 of 20 -> 20 of 20. Met.
  - for the record: time in the stalls on the pit floor 342 -> 162 s (11 -> 9 stalls), but per scene the change in the
    longest stop is only 1-1.5 standard errors. The other two stalls are pauses in the air (7 and 8 s).
    Against old_noisy_changed: clean +178 ± 35, messy +140 ± 41, long +975 ± 140 ml; stalls 6 -> 11.
- Verdict: NOT KEPT by the rule, one criterion of four failed. The goal of the round, fewer stalls, was not reached.
- Why (loop/tools/rescue_probe.py, no simulator):
  - on the 24 rescues it trained on, v3 does what the expert does: stops pulling the arm in and curls shut in 100 % of
    the frames (v2: 3 %);
  - on the frames of v2's long stalls in the test scenes, which it never saw, it mostly keeps
    pulling in like v2: curls shut in 0 % of the frames in 8 of 11 stuck runs, 6, 8 and 38 % in the other three.
  - So it mostly memorized the 24 rescues, with a first sign of carry-over in one scene. More repeats are unlikely to
    help; more different rescues might.
  - The sand settings do not explain who gets stuck: none of the 12 differs clearly between the 22 takeover-round
    scenes with a takeover and the 42 without (rank test, smallest p 0.11).
- Proposed next, waiting for the person: staged rescues. The expert presses a loaded bucket onto the pit floor in many
  scenes and only the way out is recorded. Some are held out, so rescue_probe.py can tell before any sim test whether
  the model generalizes.
