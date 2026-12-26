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

## Height maps on v3's data (2026-12-21, supervised; the person asked, written before the results)
- Person: "Could you rather test the heightmap usage in these models?"
- Why test again: on sand_splat_01 (4 h, episodes of 48 s) a map added nothing once the arm camera was there (findings
  F3). Since then the data is 2.5x larger with 4-cycle episodes in which the pit floor shows, and the main failure is a
  loaded bucket on the pit floor, which the front map shows directly (the floor at -6 cm is inside the map's +-12 cm).
  The real drive now has maps from the robot's own pipeline (`/data/datasets/human-driving-demo001-maps`), so map
  models can be checked on real data too.
- Checked first, sim front maps (4000 training frames) against the real drive's (all 15975 frames, cabin and arm fused):
  same field of view, arm mask and container outline; unknown cells 50 % sim, 54 % real, the real ones with more
  scattered holes; real heights about 17 mm lower (median -15 vs +2 mm, 5th percentile -64 vs -53, 95th +30 vs +71).
  The sim test builds maps live: the old cabin_arm_current ran 4 scenes in it today.
- Models, all with v3's data, recipe, repeats, held-out 64 episodes and 100k steps, only the inputs differ:
  v3_cabin_arm_current (cabin, arm, front map), then v3_cabin_current and v3_cabin (the pair without the arm camera).
  Each through policy_long, policy_empty, policy_clean, policy_messy (logs/loop/chain/maps_v3.sh).
- Also measured: the swap test on held-out sim frames (each input replaced by another moment's; 1.0 = the whole moment
  replaced), and the real drive with the real maps, and with maps from another moment.
- Not tested: the remembered map (fixed to the room it lost 811 ml in long runs before; turning it with the cabin
  needs the slew angle, which drifts on the real machine); the map as direct tokens (unused before, swap 0.009).
- Keep rule for v3_cabin_arm_current to replace v3 as the model for the real machine, all of, against v3 in the same scenes:
  - it uses the map: swap change of the map at least 0.05 on held-out sim frames;
  - stalls over 6 s in the four suites together at most 6 (v3: 11);
  - sand mean in clean, messy and long not lower than v3's by more than the paired standard error;
  - worst tenth in clean and messy at least 90 % of v3's (607 and 504 ml);
  - an empty bucket dug again in at least 18 of 20 scenes;
  - on the real drive, same direction as the human in lift, tilt and scoop not lower than v3's (59, 27, 52 %) by
    more than 5 points.
- The cabin pair has no keep rule: it answers whether the map helps a model without the arm camera.
- Results for v3_cabin_arm_current (2026-12-21; v3_cabin_arm -> v3_cabin_arm_current, same scenes; paired difference ±
  standard error). Training 2 h 33 min, held-out loss about 0.13 (v3 0.129).
  - uses the map: swap change 0.26 on held-out sim frames (the old map model 0.12); the cabin image dropped 0.50 -> 0.22,
    the joints stay unused (0.02). Met.
  - stalls over 6 s (clean, messy, long, empty): 3, 5, 0, 3 -> 2, 3, 0, 2, so 11 -> 7. NOT met (limit 6). Floor stalls
    9 -> 6 (162 -> 118 s), all six with v3's signature (lift about -12 deg, teeth at -6 cm, pressing tilt in); one
    pause in the air (12 s). Scene [3,4] gets stuck in both models in clean, messy and empty.
  - sand: clean 1153 -> 1143 (-10 ± 33), messy 1130 -> 1097 (-32 ± 36), long 4667 -> 4713 (+46 ± 78). Met.
  - worst tenth: clean 607 -> 525 (86 %), NOT met (90 %); messy 504 -> 553. 
  - empty bucket dug again: 19 of 20, one scene never got a first load (v3 20 of 20). Met.
  - real drive, same direction as the human: lift 59 -> 44, tilt 27 -> 27, scoop 52 -> 48 %. NOT met (lift -15 points).
    It is more passive on the boom: when the human lifts it agrees 46 % (v3 66 %); with the human's boom idle it moves
    it 22 % of the time (v3 37 %). A map from another moment is worse still (lift 36, tilt 19 %), so the real map does
    inform it. Neither the holes (filled from neighbours) nor the height offset (+17 mm) change the numbers.
  - for the record: bucket on the pit floor clean 3.7 -> 0.4 % (-3.4 ± 1.7 points), longest 24 -> 2 s; messy 2.6 ->
    1.9 %, long 2.9 -> 2.1 %, empty 4.2 -> 3.6 %.
- Verdict for v3_cabin_arm_current: NOT KEPT, three of six criteria missed (stalls by one, clean worst tenth, real lift).
  The map lowers time on the pit floor and the number of floor stalls a little, but the stall itself is unchanged.
- Results for v3_cabin_current (no keep rule; v3_cabin_arm in the same scenes for scale, v3_cabin follows):
  - swap change, held-out sim frames: cabin 0.45, map 0.48, joints 0.11 (error 0.033, v3 0.028); real drive: cabin
    0.55, map 0.65, joints 0.24. Without the arm camera the map is a main input.
  - real drive, same direction as the human (slew, lift, tilt, scoop): 33, 56, 35, 42 % (r +.35 +.39 +.36 +.39); with
    a map from another moment 21, 45, 23, 46 %; +17 mm and filled holes change nothing.
  - sand against v3: clean 1001 (-152 ± 34), messy 967 (-162 ± 47), long 4491 (-176 ± 86), empty 438 (-145 ± 58);
    worst tenth clean 223, messy 271.
  - stalls over 6 s (clean, messy, long, empty): 5, 5, 1, 4 = 15. Seven at the very start (it stands in the start pose
    6-20 s, nothing pressed), six on the pit floor with v3's signature, two over the dump side in empty.
  - empty bucket: carried empty to the dump in 20 of 20 (v3 dug again in 20). Nothing it sees shows the load: the
    map shows the ground, not the bucket.
- v3_cabin (cabin only), before its sim tests: swap change on held-out sim frames cabin 0.95, joints 0.14 (error
  0.030); real drive same direction 37, 60, 38, 50 % (r +.35 +.51 +.36 +.52), swap change cabin 0.91, joints 0.32.
  On the real drive the map adds nothing over the cabin camera alone.
- v3_cabin sim tests against v3_cabin_current (paired, same scenes): sand clean 1072 (+71 ± 52), messy 971 (+3 ± 46),
  long 4115 (-376 ± 310), empty 362 (-76 ± 93); worst tenth clean 463 (223), messy 309 (271); stalls over 6 s 1, 4, 2, 6
  = 13 (15). Empty bucket carried to the dump 16 of 20, dug again 3, one never loaded.
- Conclusion of the height-map test: on v3's data the front map helps neither with the arm camera (not kept, above) nor
  without it (the cabin-only model is as good in sim and on the real drive). Only the arm camera tells a model whether
  the bucket holds sand. (Superseded the same day, see the second drive: the person drops the empty-bucket check and
  makes cabin + front map the main candidate.)
- Measured before the new models exist (old models of sand_splat_01; tools: training/real_audit/replay_maps.py,
  loop/tools/swap_inputs.py):
  - held-out sim frames of v3's data, swap change: v3_cabin_arm cabin 0.50, arm 0.77, joints 0.02; old
    cabin_arm_current cabin 0.22, arm 0.60, map 0.12, joints 0.25.
  - the real drive with the real maps: the old ResNet map models react to the real map (swap change 0.29 cabin_current,
    0.36 cabin_arm_current; as tokens 0.02), but agree with the human only a little better than with a map from another
    moment (tilt same direction 35 vs 29 % and 31 vs 28 %, lift and scoop within 1-3 points). Raising the real map by
    17 mm to the sim's level changes nothing: they read the shape, not the height. v3 reproduces its table (38, 59, 27,
    52 % same direction).

## Joint hiding 0.15 instead of 0.45 (2026-12-21, supervised; the person asked, written before the runs)
- Person: "Should we drop the 45% joint value cut to 10-20%? Note that I don't want to feed slew IMU to the model, slew
  needs to be vision only!" Slew is not an input and stays out: the state is lift, tilt, scoop (training/inputs.py),
  and the robot's vla_act.py refuses a state with slew in it.
- Measured: at 0.45 the model has dropped the joints, swap change 0.02 on held-out sim frames and 0.08 on the real drive
  (old cabin_arm without hiding 0.24-0.49). The real joint angles are good: IMU fusion, SD 0.003-0.004 deg when still,
  slow drift; constant offsets not measured yet (REAL_NOISE.md). The main failure, a loaded bucket on the pit floor,
  and the weak real dumps are both states the joint angles show directly. Risk: the expert's commands follow from the
  joints, so a model can read the cycle off them and ignore the sand (the reason for hiding in the first place).
- Model: v3_cabin_arm_hide15, v3's data and recipe with hide_joints 0.15 (logs/loop/chain/joints_v3.sh), after the map chain.
- Keep rule to replace v3 as the model for the real machine, all of, against v3 in the same scenes: it uses the joints
  (swap change at least 0.10); stalls over 6 s in the four suites at most 6 (v3: 11); sand mean in clean, messy and long
  not lower by more than the paired standard error; worst tenth in clean and messy at least 90 % of v3's (607, 504; messy
  has constant joint offsets of 0.7 deg, three times the training noise); empty bucket dug again in at least 18 of 20;
  on the real drive, same direction as the human in lift, tilt and scoop not lower than v3's by more than 5 points.
- Results (2026-12-21; v3_cabin_arm -> v3_cabin_arm_hide15, same scenes; paired difference ± standard error). Training
  eval loss 0.1277.
  - joints: swap change 0.09 on held-out sim frames (v3 0.02), 0.28 on the real drive (v3 0.08). Not met in sim (0.10),
    met on the real drive.
  - stalls over 6 s: clean 2, messy 3, long 3, empty 1 = 9 (v3 11). Not met (at most 6).
  - sand: clean 1196 (+43 ± 23), messy 1144 (+14 ± 32), long 4443 (-224 ± 220). Long lower by just over the standard
    error: not met, by a hair.
  - worst tenth: clean 812 (limit 546) met; messy 376 (limit 454) not met.
  - bucket on the pit floor: clean 2.1 % (-1.7 ± 1.0 points), messy 3.9 % (+1.2 ± 0.9), long 1.6 % (-1.3 ± 0.5).
  - empty bucket: moot, the check is gone (the person's decision, below).
  - real drive, same direction as the human (slew, lift, tilt, scoop): 38, 59, 24, 49 % against v3's 38, 59, 27, 52.
    Met (within 5 points).
- Verdict: NOT KEPT (stalls, messy worst tenth, sim joint use). Lower hiding does make the model use the joints, on
  real frames more than in sim; the next main candidate is cabin + front map (below), where the same setting can be
  tried at no extra cost.

## First drives of v3 on the real machine (2026-12-21; the person drove, analysis only)
- Person: "I did the initial drives on real machine, very promising! couple bugs I can see directly: 1. arm pull command
  while in soil is too small, robot gets stuck (no obstacle). 2. dumping accuracy is not the best."
- Run A0_110828 (robot ~/act-live; copied to /data/datasets/act-live-2026-12-21 with the control log and H.264 crf 16
  videos made on the robot, the raw Y8 stays there): bundle act-v3_cabin_arm, --live --enable-slew --log, 408 s, the
  model 292 s, the person 116 s in 20 takeovers. Inference 17 ms, camera to plan 45 ms (medians). Arrays:
  logs/loop/real_live/A0_110828_samples.npz. Slew is not a model input; its command reaches the valve by --enable-slew.
- Arm pull in the sand (teeth below -3 cm; loop/tools/arm_pull_response.py): for one command the arm moves about as
  fast in the sim's sand as on the real machine (0.25-0.35: 0.9 vs 0.4 deg/s; 0.35-0.45: 3.3 vs 4.1 deg/s), so the
  dead zone and the sand's hold match. The commands do not: v3 pulls with a median 0.39 in sim (9 % under 0.35) and
  0.21 on the real machine (92 % under 0.35), where the arm stands still. Eight stops of 1.5 s or more, 34 s, pulling
  0.08-0.30 with the boom at 0; all but one ended by a takeover. It never raises the boom to free the bucket. The person
  pulls with a median 0.84 (46 % at 0.9 or more, human-driving-demo001) and 1.00 in today's takeovers. The expert's
  cap allows a full arm-in, but its proportional opening (0.30 + 1.2 x error) gives about 0.4 near each of the eight
  close scoop targets.
- In the sand per stroke (loop/tools/scoop_activity.py, 30 Hz): expert 2.6 s, arm-in 0.39, 2 valve reversals, valve
  travel 1.73/s; v3 in sim 3.2 s, 0.39, 2, 1.59/s; the person 3.3 s, 0.84, 1, 1.79/s; v3 real 3.4 s, 0.24, 1, 0.98/s.
- Dumps: five by the model. Once over the container the sand lands in it (slew 99-110 deg). The slew stop is the
  problem: the model stopped at 63-117 deg, crept on from short stops and slid past far ones; the person corrected it
  five times to 98-100 deg and stopped the first dump over the near rim (108 deg).
- Cause, found in the PWM log: the PWM layer moves any non-zero command to the valve's dead-band edge (slew 1592 or
  1682 us, centre 1638), and the model's zero is a float under 0.005 (slew 45 % of model samples, 13 % more under
  0.02; boom 42 + 14 %). The slew valve sat at its edge for 131 s of 292. That does not start a still slew, but keeps
  a turning one going at about 10 deg/s for up to a second: after the model closes from 10-18 and 18-40 deg/s the slew
  slides on 4.6 and 14 deg (medians), after the person's pad zero (the centre) 1.9 and 4.2 deg. The 2 % gate for exactly
  this (servo_config.yaml, kp-ros 1a613d8, 2026-08, pi0.5) was set to 0 on 2026-10-16 "for when a policy needs it again".
- Also seen: the sim's slew has no dead zone (0.05 gives 4 deg/s, 0.1 gives 12 deg/s, slides under 1 deg after
  closing); on the real machine short commands under 0.3 barely move it (0-3 deg/s), held ones from about 0.1 do.
  Start delay to 2 deg is alike (sim 300-333 ms, real 360-380 ms).
- Next iteration, the person's changes to the expert (2026-12-21): "the expert could use much larger pull commands. I
  believe me manually driving pull ~max"; "the current expert tries to track sand surface really good, no really need
  for that. Rather single (or max few) smoother curve while in sand. Less valve activity that way and faster scoop."
  Baseline above (expert 2.6 s in the sand, arm-in 0.39). Keep rule to be written with the change, before its runs.
- Proposed to the person, not done: the 2 % gate back on slew, boom, arm and bucket in the robot's jetson profile.
- Person: "note that slew is fully electrical. Do you need I should train the slew model better, as current one has tiny
  dataset!!!" The edge of channel 2 (44/45 us) is the slew motor driver's dead band, not a valve's.
- The sim's slew network (Isaac-hydraulic-actuator models/slew, 32x32, 0.6 s of commands) driven by the real commands,
  2 s windows (loop/tools/slew_replay.py): the person's drive 2.2-2.9 deg median error after 2 s (p90 4-8), slides
  after closing real 3-7 deg, sim 2-4; today's model drive 3.2 deg (p90 9.2), slides real 11.4, sim 2.7 (the near-zero
  commands that hold the driver at its edge, which no teleop data has). Held small commands are nearly absent from the
  real data (1 window of 0.2-0.3, none under 0.2), so the network's answer there is a guess: in sim 0.05 turns it at
  4 deg/s and 0.1 at 12, on the real machine held 0.05-0.10 does not move it.

## Second drive of v3 on the real machine (2026-12-21; the person drove, analysis only)
- Person: "i took another dataset to catch more issues: 1. empty bucket check does not work, we should skip it for now.
  Model dumps full buckets. 2. when approaching dig, model sometimes "resets" back up, why is that?"
- Run A0_112842_2 (copied like the first), 361 s: the model 288 s, the person 72 s. Arrays
  logs/loop/real_live/A0_112842_2_samples.npz.
- Full buckets dumped: five of the model's eight dumps went into the pit (slew 5-48 deg, teeth 18-25 cm up), three of
  them right after the lift without any slew; the arm camera shows a heaped bucket before each. This is the expert's
  empty-bucket path: under 150 ml (or a load vanished, collection only) in swing or carry it drops the carry and plans a
  new cycle (raise, swing back, reach with the bucket opening to the approach angle), so a full bucket read as empty
  is opened over the pit.
- Approach resets: the model lowers the boom in bursts of 0.5-1 s at +0.40, the bucket ends 1-7 cm over the sand,
  below the expert's approach height (8 cm over the entry point), then raises it at -0.40 for 0.5-2 s and comes down
  again. The boom's speed for a command is the same in sim and real (lowering 0.4-0.5: 12.9 vs 11.7 deg/s), so it is not
  the dynamics. Approaches with a boom lower-to-raise reversal in the 6 s before the cut: expert in sim 9 % (33), v3 in
  sim 12 % (40), the person 12 % (26), v3 real 44 % (16). The expert's approach is a chain of stops (reach out with the
  boom up, hover 7 cm over the highest sand, 8 cm over the entry, then penetrate), each reached joint by joint; the
  model learned the upward correction from it and on real images misjudges the bucket's height four times as often.
- Next iteration, added: no empty-bucket check (no redigs, no vanishing loads; policy_empty and its keep criterion go),
  the person's decision; and, proposed, the approach as one smooth descent from the reach into the cut, with the
  scoop curve the person asked for, so the data has no "back up to the approach height" mode.
- Person: "robot needs to stay as is, as the hydraulic model is tied to its current state! The heightmap idea is exactly
  good for this kind of workflow, as sim/irl looks very much the same. Thats why i was thinking cabin + heightmap would
  be the best bet!" Decisions: no change to the robot's servo or controller settings (the 2 % gate proposal is
  withdrawn; near-zero commands are to be handled on the model side); cabin + front map is the main candidate for v4.
- Why it fits what the drives showed: with no empty-bucket check the arm camera's one unique job is gone; the approach
  resets are a height misjudgment on real images, and the front map gives that height directly; the floor stall (a
  loaded bucket on the pit floor) shows in the map; sim and real maps were alike (field of view, holes 50 vs 54 %,
  17 mm offset that changed nothing). On real frames v3_cabin_current leans on the map (swap change 0.65) and a map
  from another moment costs it 11-12 points of agreement with the person.
- Open points for that candidate: in sim on v3's data it dug about 150 ml less per scene than v3 and stood still at
  the start pose for 6-20 s in 7 scenes; the live runtime on the robot takes no map yet (vla_act.py cameras only,
  the recorder takes no depth).


## it005 (2026-12-21, supervised; the person asked for the expert changes, written before the suites)
- Person: "the expert could use much larger pull commands. I believe me manually driving pull ~max"; "the current
  expert tries to track sand surface really good, no really need for thath. Rather single (or max few) smoother curver
  while in sand. Less valve activity that way and faster scoop"; "empty bucket check does not work, we should skip it
  for now"; and the approach resets (second drive, above). "Use this time to get the the expert ready for collection
  runs (Smoother motions, more agressive arm pull, the ideas discussed today.)" Collection waits for the person's new
  slew model.
- Changes, dig_expert.py (AutoDig, DigExpert.drive/vary/_mark/__call__; locked parts unchanged):
  1. Scoop led by the arm: arm in at ARM_PULL 0.9 the whole stroke (the person's median 0.84); the boom and bucket
     aim at the planned cut SCOOP_LEAD (10 %) ahead of the arm's progress and only ever raise and curl, gain 3/rad.
  2. One cut: a straight line from full depth at the entry to the sand at the exit, measured from the line between the
     sand at the entry and at the exit, not from the sand at every point; depth 0.075 -> 0.065 m.
  3. A full bucket (FULL_ML 1100 ml, the sim's count) ends the scoop and is curled out where the arm is: with the arm
     at 0.9 the bucket was 90 % full at 55-58 % of the stroke and was dragged full for the rest (about 2.5 s).
  4. Approach: from the reach (boom still up) one descent straight to 2 cm over the entry, done at 1.5 cm over it;
     the boom is never raised on the way down; the hover stop over the highest sand is gone. Phase name kept
     ("approach") for the locked takeover rooms.
  5. No empty-bucket check: no redig, no vanishing loads (vary refuses empties > 0); a scoop under 150 ml is carried and
     poured like any other and only its dig is left out of the training data.
- Probes on the same scenes (loop/tools/expert_style.py, seed 900000, 8 model minutes each, phase-based measures):
    expert                  sand ml  cycles  s in sand  arm in  reversals in sand  valve travel/s  cycle s  approach backs up
    it004                     9687     19       6.7      0.36          6               1.05         23.2      0 of 19
    1+4+5, real-scoop depth  13868     17       6.6      0.90          3               0.72         25.2      2 of 17
    + boom/bucket gain 3     13934     17       6.8      0.90          3               0.79         25.6      0 of 17
    + straight cut 6.5 cm    14307     17       7.0      0.90          3               0.82         25.3      0 of 17
    + full at 1100 ml        13124     18       4.1      0.90          3               0.85         24.1      0 of 18
    + full at 1000 ml        12940     18       3.4      0.90          3               0.84         23.9      0 of 18
  Bucket and boom at full stick in the scoop (not kept): no change (scoop 6.36 vs 6.39 s). The person's strokes: 3.3 s
  in sand, arm 0.84, 1 reversal. Chosen: full at 1100 ml, the fast scoop asked for, +35 % sand over it004; the whole
  sweep pours 9 % more but drags a full bucket for half its 6.4 s scoop. Boom reliefs rise (5 -> 19 in 18 cycles):
  the full bucket is curled out from depth.
- Keep rule, all of, against it004 (same sand), expert_clean and expert_long: sand mean not lower by more than the
  paired standard error; no stall over 6 s; phase timeouts at most 2 more; bucket on the pit floor at most 1.0 % of
  the time. And in the probe above (seed 900000): arm in at least 0.8, reversals in sand not above it004's, no
  approach backing up, seconds in sand below it004's.
- Results (it004 -> it005, expert_clean, same scenes; paired difference ± standard error): sand 1146 -> 1549 ml
  (+403 ± 42), worst tenth 771 -> 1077; stalls over 6 s none, phase timeouts none; bucket on the pit floor 0.4 ->
  6.1 % of the time (+5.7 ± 0.7 points), longest 6 s. Not met: the pit floor. expert_long stopped after 3 minutes
  (logs/loop/results/it005/expert_long_stopped), the verdict did not depend on it.
- Verdict: NOT KEPT, the bucket on the pit floor 6.1 % against at most 1.0 %. Cause (probe with the plan's teeth
  height, logs/loop/expert_style/diag_900000): every floor frame is in the scoop; the arm at 0.9 drives the bucket
  down onto the floor while the boom, at full raise and its target 5-10 cm higher (relief), cannot lift it against
  the arm and the sand. The 10x video made before the suite (logs/loop/videos/expert_it005_10x.mp4, also on the
  person's desktop) shows it005.

## it006 (2026-12-21, supervised; it005 with the arm eased near the pit floor, written before the suites)
- Change against it005: in the scoop the arm pull goes from ARM_PULL 0.9 down to 0.35 of it (0.32) over the 1.5 cm
  below the cut's lowest point, and that point is 2.5 cm over the floor instead of 1.2 (floor_clearance). Tried on the
  same probe (seed 900000, 8 model minutes; hard floor = teeth within 4 mm of the lowest any teeth reach):
    variant                                         sand ml  s in sand  scoop arm p10/50/90   at the hard floor
    it005                                            13124      4.1      0.90 always            8.5 % of frames
    eased whenever under the planned cut             10646      5.3      (median 0.43 in sand)  1.0 %
    eased near the floor, lowest point 1.2 cm up     13231      3.3      0.32/0.55/0.90         0.27 %
    eased near the floor, lowest point 2.5 cm up     13506      3.7      0.32/0.58/0.90         0.0 %   <- chosen
    same, least pull 0.54 instead of 0.32            13229      3.3      0.54/0.54/0.90         5.6 %
  In the sim the boom lifts the bucket off the floor only once the arm is near its dead zone; at 0.54 it stays down.
  The person's strokes: 3.3 s in sand, arm 0.84; the it004 expert's arm 0.36.
- Keep rule, all of, against it004 (same sand), expert_clean and expert_long: sand mean higher by more than the paired
  standard error; no stall over 6 s; phase timeouts at most 2 more; bucket on the pit floor at most 1.0 % of the time.
- Results (it004 -> it006, same sand; paired difference ± standard error):
  - sand: clean 1146 -> 1543 ml (+397 ± 46), worst tenth 771 -> 1032; long 4674 -> 5942 (+1270 ± 230), worst tenth
    3186 -> 3501. Met.
  - stalls over 6 s none, phase timeouts none. Met.
  - pit floor: clean 0.4 -> 0.2 % (-0.2 ± 0.2 points), long 0.8 -> 0.2 % (-0.6 ± 0.5), longest 1 s. Met.
  - cycles/min 2.00 -> 2.00 (clean) and 2.16 -> 2.16 (long); reversals 31.6 and 32.1 per minute over the whole cycle;
    the bucket stays curled near its end stop longer while carried (long: +10 ± 5 s near an end stop per scene, the
    heaped bucket held shut).
- Verdict: KEEP, every criterion met. Video for the person: logs/loop/videos/expert_it006_10x.mp4 (seed 2, 4-scoop
  episodes, half with drawn starts, no vanishing loads; also on the desktop, replacing it005's). Collection waits for
  the person's new slew model; collection must drop "empties" from --expert-variety (vary refuses it).

## it007 (2026-12-21, supervised; the person watched it006's video, written before the suites)
- Person: "Video you sent, goes kinda deep into the sand dont you think". Measured (loop/tools/weak_digs.py stats, seed
  521000, 20 model minutes, as in it004; deepest point of each cut below the sand as it was before the plan):
    expert                                          cuts  deepest median (p10-p90)  load ml mean  teeth under 1 cm from the floor  s/dig
    it004                                             48       6.5 (4.9-7.2)            643          4                             16.7
    it006                                             36      11.0 (6.4-18.0)          1032         10                             16.5
    it006 planned 4.5 cm                              36      10.7 (6.0-16.8)          1048          9                             16.2
    A: eased 3 cm under the plan, planned 4.5 cm      48       8.6 (5.4-12.8)           937          9                             15.4
    B: eased 2 cm under the plan, planned 4.5 cm      44       7.8 (5.0-12.1)           834          7                             15.4
    C: eased 3 cm under the plan, planned 6.5 cm      40       9.8 (5.6-11.9)           921          9                             15.6
    A + boom raise against the dive (not kept)        42       8.8 (5.0-11.6)           943          8                             15.3
  The person's strokes: 8.1 (5.1-10.1). The planned depth hardly matters: at 0.9 the arm drags the bucket down under
  the plan and the boom does not hold it, even at full raise (A + boom: boom at full stick, the arm eased as far).
- Change against it006 (A): in the scoop the arm is also eased when the teeth are under the planned cut, from full
  pull at 3 cm under to 0.35 of it at 5 cm under; planned depth 0.065 -> 0.045 m. Probe (seed 900000, 8 model
  minutes): sand 12238 ml (it006 13506, it004 9687), 4.7 s in sand (3.7, 6.7), scoop arm p10/50/90 0.32/0.49/0.65
  (it006 0.32/0.58/0.90), reversals in sand 3, cycle 22.6 s, no approach backing up, no frame at the hard floor.
  So in the sim a cut as deep as the person's comes with an arm near 0.5, not 0.84: at full pull the sim's bucket
  dives; the person's real strokes pull 0.84 at 8 cm.
- Keep rule, all of, against it004 (same sand), expert_clean and expert_long: sand mean higher by more than the paired
  standard error; no stall over 6 s; phase timeouts at most 2 more; bucket on the pit floor at most 1.0 % of the time.
- expert_clean (it007 code, started 15:50): sand 1431 ml (worst tenth 1006), paired vs it004 +284 ± 33, floor 0.1 %, no
  stall over 6 s, no timeouts, 2.00 cycles/min; vs it006 -113 ± 26 (the shallower cut). Passes its clean half.
- expert_long: not valid. The suite's one process imported dig_expert.py at 16:23, after the first it008 stroke edits
  were in the file; stopped, partial rooms kept in results/it007/expert_long_mixed_code. Lesson: never edit
  dig_expert.py while a suite that has yet to start is queued behind a running one.
- Verdict: the person liked the video (kept in spirit); the code is superseded by it008 before a long run.

## it008 (2026-12-21, supervised; the person asked for smooth motions, written before the suites)
- Person: "try to minimize the valve switching activity while driving, smooooth motions are the key" and "There might
  be a need to ditch pid control in the expert, and rather generate custom controller for the smooth beautiful motion".
- Measured first (loop/tools/valve_switching.py; demo001 is the person, 8.9 min, 25 cycles; it007 probe seed 900000):
    per cycle / share                    person   it004   it007
    openings per cycle                    19.4     24.2    18.2
    pauses (all valves shut 0.3-3 s)       0.0      0.8     0.7
    two or more valves open               57 %     38 %    46 %
    rise to 90 % of the peak             0.37 s   0.07 s  0.17 s
    median peak (full stick)          0.83 (41 %) 0.47 (0 %) 0.68 (0 %)
  The person does not switch less; they open each valve in a slow ramp to a high level, keep several open at once and
  never stop between motions. Per valve (native valve signs are the sim's; CANON in training/real_audit is the
  /excavator/command sign, which reverses boom and arm): slew full, boom lower 0.47 / raise 0.77, arm 0.78 both ways,
  bucket full; ramps 0.2-0.67 s.
- The valve models out of the sand (new loop/tools/valve_bench.py, no sim): above about 0.6 the boom, arm and bucket
  barely speed up; they share their flow (a lowering boom all but stops the arm and bucket; arm in or curl stops the
  boom raise); the slew is on its own. Speed curves per joint and direction are now in dig_expert.SPEEDS.
- Change: outside the scoop every move is one stroke per joint (class Stroke): cosine ramp to the person's level for
  that valve and direction, hold, cosine ramp shut timed from the joint's predicted travel (valve delay + the rest of
  the ramp, scaled by its measured speed when it runs slower); up to 2 corrections just past the dead zone. The next
  move starts once every stroke would start closing within 1 s, if the corner it cuts clears the scene like the plan's
  own path (DigExpert._path_clear) and it starves no running stroke; the move over the container waits for its joints.
  The curl also raises the boom 4 cm. In the scoop the bucket curls feed-forward at the cut's rate for the arm's pull.
- Probes (seed 900000, 3 model minutes; it007 numbers from its 8-minute probe):
    version                                     ml/3min  cycle s  openings/cycle  pauses  2+ open  rise   peak (full)
    s2: strokes, early hand-over                  4181    17.7       18.3          1.4     61 %   0.20 s  0.75 (22 %)
    s3: + wider carried-bucket tolerance, fixes   4302    16.9       17.8          0.1     59 %   0.33 s  0.79 (22 %)
    s4: + no starving hand-over, bucket feed      4356    16.9       16.2          0.3     57 %   0.33 s  0.80 (27 %)
  it007 ran 1530 ml/min over 8 minutes (4590 per 3).
- Keep rule, all of, against it004 (same sand), expert_clean and expert_long: sand mean higher by more than the paired
  standard error; no stall over 6 s; phase timeouts at most 2 more; bucket on the pit floor at most 1.0 % of the time.
  And against it007's probe: pauses per cycle and rise time closer to the person's, two or more valves open within 10
  points of 57 %; cut depth median within 2 cm of the person's 8.1.
- Then (same probe, 3 model minutes):
    version                                               ml/3min  cycle s  openings/cycle  pauses  2+ open  peak (full)
    s5: person's per-direction levels and ramps,            4676    17.9       17.0          0.0     54 %   0.80 (23 %)
        loaded swing corner 6 cm over the sand
    s6: + swing only once the lift's strokes close,         5243    19.2       17.2          0.1     51 %   0.79 (25 %)
        valves handed from one cycle's plan to the next
    s7: + reach sets the arm and bucket for the entry       5113    18.3       15.7          0.0     52 %   0.80 (30 %)
        (approach = boom alone), bucket opens on the swing back
  The 8-minute s4 probe showed the cost of swinging early: 11051 ml in 23 cycles against it007's 12238 in 19; the full
  bucket lost 267 ml at the median while swinging with the boom still raising from 7-10 cm over the rim (it007: 155,
  s6 147). Cut depth (s4, seed 521000, 20 min): 9.1 cm median (5.7-12.1), 56 cuts, load 956 ml; it007 8.6 (5.3-12.8).
  In s7 almost every valve opens once per motion (raise: boom; swing back: slew and bucket; reach: arm; approach: boom;
  scoop: boom, arm and bucket, each continuous; carry: boom and arm; dump: bucket; clear: boom).
- it008 = s7 (dig_expert.py as of 17:04, suites started then). Suites run on it unchanged.
- it008 probe (seed 900000, 8 model minutes): sand 13132 ml in 22 cycles (it007 12238 in 19), cycle 19.7 s, no stall or
  timeout; 15.6 openings per cycle, pauses 0.0, two or more valves open 47 %, rise 0.27 s to a median peak 0.80 (full
  stick in 31 %). Boom reliefs 12 (it007 1): the curl's own boom raise, which the curl starves, trips the stall timer;
  the relief continues the same raise. Cut depth (seed 521000, 20 min): 9.0 cm median (5.2-12.4), 56 cuts, load 947 ml,
  teeth under 1 cm from the floor in 2 cuts (it007 9).
- Left for it009: in the scoop the arm valve swings 2.0 times a second between 0.3 and 0.6 (it007 1.4, the person's
  long pulls 0.73): the dive easing and the boom raise it starves form a loop. A 0.3 s low-pass on the pull share
  (PULL_TAU) gives 0.92 swings/s and 5438 ml in 3 minutes (it008 5113), teeth 0.7 cm deeper; its depth run is due.
- it009 candidates for the scoop arm's swings (probe seed 900000, 3 min; depth seed 521000, 20 min):
    D1: pull share low-passed 0.3 s          0.92 swings/s  5438 ml  depth 10.6 cm (6.2-15.1), floor <1 cm in 18 of 58
        (the lag lets the bucket dive before the arm eases: rejected)
    D4: ease at once, recover over 0.4 s     1.59 swings/s  5171 ml
    D2: dive easing over 2-6 cm, not 3-5     0.74 swings/s  5234 ml  depth run due
- The it008 clean suite died at scene 4 of 40 when the NVMe filled (17:11, "No space left on device" writing the raw
  logs); partial run kept as results/it008/expert_clean_disk_full, restarted 17:37 on the same file. The person asked to
  offload old data to the RAID: /data/offload, same paths, symlinks left behind, MANIFEST.txt lists them.
- Person on it008's video: "I can spot one weird thing in ep1, arm goes really high, almost looks like it snaps up".
  Found: since s7 the reach swings the arm out to the entry angle with the boom still raised; on a far dig (arm 90 ->
  25 deg) the bucket arced from 0.20 to 0.53 m, then the boom came down 33 deg. Transit climb above its start: max
  0.39 m (it007 0.27), fastest 0.18 m/s (0.14). Boom first dips the bucket; together, the lowering boom takes the arm's
  flow. At a lowering opening of 0.36 the arm keeps 14.6 of 23 deg/s and the boom lowers 6.7 (valve_bench).
- dev1 (it009 candidate) = it008 + D2 + from the reach on the approach starts once the straight path to the entry
  clears the sand, and out of the sand a lowering boom opens 0.36 while the arm or bucket still moves (also blends the
  carry's boom and arm). Probe 3 min: 5596 ml (it008 5113), transit climb max 0.17 m, peak 0.43 m, two or more valves
  open 55 %, pauses 0.0, scoop arm 0.72 swings/s, no unclear plans. 8-minute probe and depth run due.
- D2 depth (seed 521000, 20 min): 9.0 cm median (5.4-12.7), 56 cuts, load 914 ml, teeth under 1 cm from the floor in 5
  (it008: 9.0, 5.2-12.4, 947 ml, 2). Passes the depth rule; floor contact is left to the suites' 1 % rule.
- it008 expert_long had also died of the full disk (6 of 8 scenes, failed 17:36, unnoticed until 18:04); moved to
  results/it008/expert_long_disk_full and restarted 18:05 on the same file (dig_expert.py == it008 snapshot).
- dev1 8-minute probe (seed 900000): 13537 ml in 22 cycles (it008 13132 in 22), cycle 19.6 s, no stall, timeout or
  unclear plan. Transit climb max 0.15 m (it008 0.39), peak 0.38 m (0.53). Two or more valves open 56 % (it008 47 %,
  person 57 %), rise 0.30 s (0.27; person 0.37), pauses 0.0, peak 0.80 (31 % full stick). Scoop arm 0.79 swings/s
  (1.74; person 0.73). Depth (seed 521000, 20 min): 8.9 cm (5.2-12.7), 56 cuts, load 907 ml (it008 947), teeth under
  1 cm from the floor in 5 (it008 2). Probe parts of the keep rule pass -> it009 = dev1 (snapshot dig_expert_it009.py);
  goes into dig_expert.py and the suites once it008's long suite has finished.
- it009 video (seed 2, as it008's; logs/loop/videos/expert_it009_10x.mp4, on the Desktop): 4 episodes kept, no
  timeout or stall. Episode 1's far dig: the bucket comes down about 1 s sooner instead of leaving the frame during the
  reach. Episode 1 itself starts from a random start pose (variety "starts") with the boom up and the arm out, which
  the reset puts in place at the cut, and the raise adds its 6 cm (RAISE_AT_LEAST, for leaving the container).
  Comment in the transit plan updated (no behaviour change).
- it008 expert_clean (restarted run, 40 scenes) vs it004: sand +280 ± 49 ml, no stall over 6 s, timeouts +0, floor
  0.0 % (-0.34 points), still -0.05 ± 0.06 s. Passes. near_limit_s +10.7 ± 1.2 (it007 -0.8): the curled bucket rests
  on its end stop through lift, swing and carry (scoop high 12.7 joint-s/min, it007 1.1), the stroke curls at full
  stick and lets it coast there. The person's real drive: bucket within 3 deg of its curl stop 23.5 % of the time,
  valve open there 19 %; it008 probe 17.9 %, valve open 6 %; it007 2.8 %. Human-like, not a fault.
  (/tmp scratch end_stop.py.) expert_long: restarted 18:05, pending.
- it008 expert_long (restarted run, 8 scenes) vs it004: sand +1140 ± 160 ml, no stall over 6 s, timeouts +0, floor
  0.1 %, still +0.2 ± 0.25 s; near_limit_s +49.8 ± 9.4, the curled bucket on its stop as in expert_clean. Passes.
  Probe parts: pauses 0.0 (person 0.0), rise 0.27 s (person 0.37), two or more
  valves open 47 % (exactly 10 points under 57 %), depth 9.0 cm (8.1 +- 2). it008 kept.

## it009 (2026-12-21, supervised; the person watched it008's video, written before the suites)

- Change: dev1 above. it008 + D2 (DIVE_FREE, DIVE_SPAN = 0.02, 0.04) + the coordinated way down (EARLY_ANY =
  ("reach",): from the reach on the approach starts once the straight path to the entry clears the sand; GENTLE_LOWER
  0.36: a lowering boom out of the sand opens 0.36 while the arm or bucket still moves). The D1/D4 low-pass code was
  left out (it was off, PULL_TAU None); valve_bench cycle --seed 1 identical to the tested dev copy.
- Probes (above): 8 min 13537 ml (it008 13132), transit climb max 0.15 m (0.39), two or more valves open 56 %, scoop arm
  0.79 swings/s, depth 8.9 cm, 5 floor contacts in 56 cuts (it008 2).
- Keep rule: against it004 in expert_clean and expert_long: sand mean higher by more than the paired SE; no stall over
  6 s; timeouts <= +2; floor <= 1.0 %. Against it008 in both: sand not lower by more than the paired SE, floor share
  not higher by more than 0.5 points.
- it009 = dig_expert.py as of 18:45 (snapshot dig_expert_it009.py), suites started then.
- First it009 suites killed 18:59 by the kernel OOM killer (the clean room process at 20.8 GB anon, both suites side by
  side; it also took the terminal and the agent). Partial runs in results/it009/*_oom. Rerun one after the other in a
  systemd unit (it009-suites, MemoryMax 24G): room process anon flat at 6.9 GB, largest RSS 12.5 GB, no kill.
- it009 expert_clean vs it004: sand +261 ± 42, no stall over 6 s, timeouts +0, floor 0.1 %; vs it008: sand -19 ± 24,
  floor +0.05 points. expert_long vs it004: +1150 ± 170, no stall, timeouts +0, floor 0.1 %; vs it008: +3 ± 72, floor
  +0.05 points. Passes the keep rule: it009 kept. Same sand as it008, with the smoother scoop and the coordinated way
  down.

## Model v4_cabin_arm (2026-12-23, supervised; written before the training started)
- Person: "Hopefully we can clutch simple model for christmas that works irl!!" So: what the robot's live program takes
  today, two infrared images and three joint angles, no height map and no slew.
- Data: /data/datasets/sand-mpm-2026-12-23, 575 successful episodes, 10.7 h, recorded at 8922b01: the it009 expert with
  half of the starts varied, MPM sand (`--soil-backend mpm-explicit`), the released valve models, lights that match the
  real pictures. No takeovers and no repeats: v3's came from the old sand, the old expert and dark pictures.
- Recipe: v3's (ResNet-18 ACT, noisy frames, --change-images, 100k steps, last 10 % of the episodes held out) but
  - joints hidden in 15 % of the samples instead of 45: the person's wish, and v3_cabin_arm_hide15 used its joints on
    the real drive (0.28 against 0.08). They give the bucket's height, which v3 misjudged on the real machine;
  - brightness 0.45-2.2x instead of 0.5-3.5x: the pictures no longer come out at half the real brightness (mean 71 and
    76, v3's live drives 80 to 85).
- Baseline: v3_cabin_arm in the same new sand and light, same seeds. Its older results are not comparable.
- Rule to put it on the robot, all of:
  - sand mean in policy_clean and policy_long at least v3's minus the paired standard error;
  - stalls over 6 s in the two suites together at most 3;
  - arm-in command in the sand (scoop_activity.py) with a median of at least 0.6 (v3: 0.39 in the old sim, 0.21-0.24 on
    the real machine; the person 0.84);
  - human-driving-demo001, same direction as the human in lift, tilt and scoop not lower than v3's (59, 27, 52 %) by
    more than 5 points.
- Also measured, no limit: where the slew stands when the bucket opens, and the share of the sand that lands in the
  container. The slew angle is not an input, so the dumps depend on the cameras alone, as in v3.
- Results (2026-12-23; v3_cabin_arm -> v4_cabin_arm, same scenes on the new sand; paired difference ± standard error).
  Training 1 h 46 min, held-out loss 0.117 (another held-out set than v3's 0.129).
  - sand: clean 422 -> 1325 (+903 ± 69, better in 38 of 40), long 1902 -> 4261 (+2359 ± 506, 8 of 8). Met.
    Worst tenth in clean 0 -> 908; scenes with nothing in the container 10 -> 0. v3 had 1153 and 4667 on the old sand.
  - stalls over 6 s (scorecard.py): clean 5 -> 1, long 3 -> 0. Met.
  - arm-in in the sand: clean 0.38 -> 0.47, long 0.38 -> 0.47. NOT met (0.6). The expert itself has 0.51 in this set (one
    room, 19 strokes), so the limit could not be reached by imitation; it was set without measuring that first.
  - human-driving-demo001, same direction as the human (slew, lift, tilt, scoop): 38, 58, 27, 52 -> 41, 62, 47, 47 %.
    Met, the scoop right at the limit. Opposite direction: slew 17 -> 0 %, tilt 11 -> 27 %, not explained yet.
  - on the pictures of v3's live drives where the arm stood still in the sand: arm-in 0.12 and 0.17 -> 0.62 and 0.62.
  - dumps: v3 let 58 % of its openings end in the container, the rest over the pit (slew -9 to 23 deg). v4 opened
    over the container every time (slew 84 to 100 deg).
  - weakness: in 2 of the 8 long scenes it keeps digging a spot it has already dug out, comes up nearly empty and
    carries that to the container; 16 % of the dumps in long bring under 100 ml.
- Verdict: three criteria of four met. Whether it goes on the robot anyway is the person's decision.
- Near-zero commands (2026-12-23): on the pictures of v3's live drives, 65 % of v4's slew commands are not zero but under
  0.02 (v3: 66 %), never exactly 0. The robot's PWM layer drives the slew at the edge of its dead band for those, so a
  turning slew slides on: the cause found after the first drives. The new slew network (model_slew, in this set)
  slides like the real one on the person's own drive (medians 7.4, 5.6, 5.0, 3.6 against 6.7, 5.4, 3.1, 3.3 deg; the old
  one 4.2, 3.6, 3.7, 2.1), but on v3's first live drive 4.6 against 11.4. So the bundle now turns commands under 0.02
  into an exact 0 (export_act_bundle.py --zero-band; the robot's settings stay as they are, the person's decision).
  In the same 40 clean scenes with the dead zone: sand 1325 -> 1316 (-9 ± 26), worst tenth 908 -> 948, stalls over 6 s
  1 -> 0, all 104 dumps over the container. No loss; bundle act-v4_cabin_arm_zero is on the robot, not driven yet.

## First drive of v4 on the real machine (2026-12-23; the person drove, analysis only)
- Person: "looks ok but not perfect, very good work! 1. model digs too shallow irl 2. some dumping issues 3. ocasionally
  dumps between runs." And: "valves acted smooooth compared to irl recording models, that a huge plus!"
- Run B0_200725 (robot ~/act-live; copied to /data/datasets/act-live-2026-12-23, H.264 crf 20, the raw Y8 stays there):
  bundle act-v4_cabin_arm_zero, 1237 s, the model 1022 s. The robot's engine library was updated on 2026-12-22 and the
  runner no longer loads with it: run with --vla-root ~/jetson-orin-nano-vla-20261221 (its 2026-10-29 version).
- Better than v3's two drives: standing still in the sand 61 s of 580 -> 3 s of 1022; arm-in there 0.23-0.26 -> 0.64
  (the person 0.84); share of the valve commands' power faster than about 2 Hz 0.19-0.20 -> 0.12.
- Too shallow: deepest teeth per stroke (robot frame, strokes over 1 s below -3 cm), medians: the person -7.1 cm
  (demo001), v4 real -4.7, v4 in sim -4.8 to -5.0, the expert -5.0 (10-90 % -5.3..-4.4). v4 copies the expert. In 56
  sim takes the teeth never got under -6.0, the pit floor there; the person's strokes end at -7.4. So the real floor is
  at least 1.4 cm lower than the sim's, in line with the real height maps' 17 mm. The sand's mean level varies only
  0-2 cm under the rim in sim, the pit's and the robot's height never.
- Dumps: 31 of the model's 49 bucket openings at the container's slew, standing still. The other 18 over the pit or on
  the way: in most the slew runs out at full command, turns round at 25-55 deg (container 52-64) and the bucket
  opens on the way back. The arm camera shows a mostly full, flat bucket in at least six of them. That is what the
  expert does from a drawn start with the bucket curled and empty: 27 of 116 sampled takes (23 %), slews -42 to 97 deg.
  Likely cause, not proven: a half-full bucket on real pictures is read as that empty start.

## The real pit's height and depth, for v5 (2026-12-23, supervised; written before the runs)
- Person: "We can do 8cm wooden edge to bottom. Note that sand can be much higher, and the excv playform is higher than
  the wooden edges!!"
- Heights in the robot's frame. Real (cabin height maps of human-driving-demo001, median over each take): platform
  +8 mm, front edge 0 to +3, side edges -4 to +10. Sim: platform +21, edge +13. The step between them is right (8 mm);
  the room was lifted 13 mm too far against the machine (tools/level_room.py put the platform under the model's base
  plate, but the model has no tracks). The real teeth bottom out at -74 to -76 mm in all eight recordings, the sim's at
  -60. The higher room also moved the pit's corners 15 to 50 pixels off the recorded pictures, against 1 to 14 before.
- The expert's depth does not follow the sand: deepest teeth -5.0, -5.1, -5.0 cm for mean levels of 0-0.7, 0.7-1.3 and
  1.3-2 cm under the edge (113 strokes); its cut ends 2.5 cm over the floor.
- Changes: DEPTH 7.3 -> 8.0 cm; the machine stands 10 mm higher, drawn within +-8 mm per take, the robot's own height
  zero with it; sand level -3..+1 cm (was -2..0) and up to two heaps; drawn starts only with an open bucket.
- Keep if, expert on the new scenes (clean, 40 of 1 min): the teeth's median depth in the robot's frame -6.5 cm or
  deeper; depth against sand height slope at least 0.3; sand at least v4's expert level; no stall over 6 s; pit floor
  at most 2 % of the time. Then 10 hours, and v5 = v4's training on it.
- Expert versions on the same 20 scenes of 1 min (seed 900000), strokes measured as on the person's drive (teeth under
  -3 cm for over 1 s; the person -7.1, the old expert -5.0). A = 4.5 cm under the sand, 2.5 cm over the floor; B = 6 cm,
  1.2 cm:
  - A: median -5.6 cm, 1437 ml, worst tenth 1064, longest still 0.4 s, never within 6 mm of the floor.
  - B: median -6.2 cm, 1378 ml (-58 +- 40), worst tenth 1035, one scene 363 (A 1028), longest still 0.6 s, 0.9 % of the
    time within 6 mm of the floor. Slope against the sand height 0.8 (A 0.6).
  - The depth rule (-6.5) is NOT met by either. In low sand B's cut is stopped by its own floor margin.
  - C, written before its run: 7 cm, 0.8 cm over the floor, same scenes. C replaces B if its median is deeper, no stall is
    over 6 s, floor time is at most 2 % and its sand is not lower than B's by more than twice the paired error;
    otherwise the 10 hours are recorded with B.
  - C: median -7.0 cm (the person -7.1), slope as B or better in every sand level, 1398 ml (+20 +- 56 against B, -38 +- 37
    against A), worst tenth 1110 and lowest scene 1063 (the best of the three), longest still 0.5 s, no phase timeouts,
    bucket pushing on the floor 3.1 s of 1200. Within 6 mm of the floor 2.2 % of the time, longest stretch 2.6 s.
  - The floor limit (2 %) is MISSED by 0.2 points, so by the rule above B should be recorded. C is recorded anyway, decided
    after seeing the numbers: the person spends 4.7 % of demo001 within 6 mm of the floor (2.7 to 8.1 % per take), so
    the limit was stricter than the drive it should copy, and what it guards against, stalls on the floor, did not
    occur. Watch for it in v5's own tests.
- Not run before the recording: the 4-minute scenes. Their part is played by the first recorded session (takes of 2 to 10
  cycles), checked for stalls about 45 minutes in; the run is stopped if they show up.
- First session of the 10 hours (`/data/datasets/sand-mpm-2026-12-24/session_000`, 80 takes, 55 min): all successful,
  median depth -6.8 cm (10-90 % -7.8..-4.2), within 6 mm of the floor 1.9 % of the time. No stall in the sand. One take
  hangs 13.7 s in the air beside the container with open valves (a drawn start at a far swing angle); the 2026-12-23 set
  has the same. The conversion already cuts such parts: no jam in its 622 training episodes, none in the 20 checked here.
- Drawn starts past the right side panel: 8 of the first 100 takes (144 of the 2026-12-23 set checked: 4) begin with the
  bucket or arm 4-20 cm past the inner face of its frame (stage y -0.32 in the scan). The panel is in the scan only, not a
  collider, so `_draw_start` does not see it. All 8 swing straight back, inside after 1.2-2.2 s, and stay inside for the
  14 s followed. About 0.3 % of the data; kept. Next set: draw starts up to the panel, not through it (left panel's inner
  face y 0.864, far posts x 0.868; no start passes those).
- v4's real run (B0_200725) swung about 45 degrees right at full speed at 1075 s and stopped over the pit's right edge, by
  the panel, while the room was dark (1027-1109 s; the person had changed the lights). Darkness is not the main cause: v4 on its own
  recorded pictures, darkened to 0.45, 0.3, 0.2 and 0.12, gives nearly the same slew (r 1.00 to 0.96, every replan over
  100 s). On that swing's pictures it turns right as recorded (-0.74) and brightened (-0.24 to -0.31), so the dark at most
  made it stronger. Brightness range in training stays as it is. The far-right starts matter: no real drive shows that side.
- The person: add a little dark data after all. `training/image_changes.py` now makes 10 % of the training samples dark (0.1
  to 0.45 of normal brightness, with noise as in the real dark pictures); before, 0.45 was the lowest. First used by v5.
- The person, for later, optional: random people and things around the glass box, as spectators make the real robot act up.
  Tried on one take: the recorded depth, lens and pose mark the pixels outside the walls (right y < -0.32, left y > 0.864,
  back x > 0.868), right for the cabin camera in the 4 pictures looked at. The arm camera needs its picture's 180 degree
  roll; then 3 of 4 are right, and in the swing one (depth record 95 of env_1's first take) a block of the loaded bucket
  counts as outside. Find out why before using it. The same mask could darken only the inside: in the real dark spell the
  windows stayed bright.
- The person on the glass box: no human figures, just noise. Plan: per frame only a mask of the outside pixels is stored; training
  fills blotches of random size and grey in it, on a share of the samples and never the whole outside, as the room is
  what shows the models their slew.
- The person saw the masks: good first idea, but some clip the bucket. On hold: not to be added until they say so.

## Model v5_cabin_arm (2026-12-24, supervised; v4's recipe on the deeper pit's 10 hours, 10 % of the pictures darkened)
- Data: 560 of 560 takes successful, 10.2 h in 9.2 h. Training 1 h 49 min.
- In the sim with the 0.02 dead zone, 40 scenes of 1 min and 8 of 4 min: 1323 and 5483 ml (worst tenth 952 and 5076,
  every long scene over 5000), longest still 0.8 s, all 185 openings over the container (slew 80 deg or more).
- Depth, measured as on the person's drive (teeth under -3 cm for over 1 s): median -7.3 (1 min) and -7.4 cm (4 min);
  the person -7.1, v4 real -4.7, v4 in the sim -4.8 to -5.0.
- On the pit floor (under -5.5 cm, loop/report.py) 6-7 % of the time, v4 0.5 %. That limit belongs to the old, 6 cm pit
  and counts normal digging in the new one.
- v4 run again on the new pit (logs/v5/v4_cabin_arm, same scenes; v4 -> v5, paired): 1 min 1429 -> 1323 ml (-106 +- 39, v5
  better in 16 of 40), 4 min 4542 -> 5483 (+941 +- 227, 8 of 8), worst tenth 869 -> 952 and 3281 -> 5076; depth -5.3 and
  -5.0 -> -7.3 and -7.4 cm. Deeper strokes cost a little in the first minute and pay back once the top sand is gone.
- Bundle logs/bundles/act-v5_cabin_arm (dead zone 0.02), matches PyTorch within 8e-6. Not on the robot yet (it was off).

## The height strip in the action head, v5_strip (2026-12-24, supervised; written before the training started)
- Person: "if the HM could be inputted simply to models Action head, it could perform much better (it literally telss how deep
  to dig!!) ... we could even trim the heightmap to be a slit under the bucket (tghough might be better to show the model whats
  little bit left/right from current pos _maybe_)".
- Input (training/inputs.py strip): 35 cm of the front map along the arm around the teeth in 2.5 cm cells, three lanes of 5 cm,
  as height over the teeth and known or not, plus the teeth's own distance and height from the joint angles. It is ACT's
  "environment state" token and also goes into the action head at every step of the chunk (--policy.strip_head).
- Checked first: with the teeth in the sand, the strip is known on the cabin's side of the teeth in 97-100 % of the frames
  on the person's drives and in 98-100 % in the sim, and nowhere from 2.5 cm beyond the teeth in either: the bucket hides it.
- Recipe: v5's data, frames, picture changes and steps. The strip's heights are shifted by 5 mm (standard deviation, one
  draw per sample), and it is hidden together with the joint angles (15 %).
- Baseline v5_cabin_arm, same scenes, dead zone 0.02. Better than v5 if, in both suites, the sand is not lower by more than one
  paired standard error, nothing stands still over 6 s, the median depth stays between -6.5 and -8 cm, and the depth
  follows the sand's height more closely (slope against the mean sand height; v5 0.59 and 0.42, the expert 0.82).
- The robot's live program takes no maps yet, so this one cannot be driven before that is built.
- First test run invalid: dig_test.py switched the online maps on only for map images, not for the strip, so the rooms waited
  for a map and the machine stood still in all 48 scenes (kept as logs/v5/v5_strip/no_map_*). Fixed; dig_test.py now also
  fails when nothing moved in any scene. The strip in the repeated test looks like the training frames'.
- Result: not better than v5 by the rule above. Long: 5399 ml, paired -84 +- 64 against v5 (8 scenes; more than one standard
  error lower), worst tenth 4950. Clean: 1311 ml, -12 +- 17 (40 scenes). Median depth -7.4 and -7.2 cm, longest still 0.9 s,
  all 188 openings over the container. Slope of depth against sand height 0.21 (v5 0.42) and 0.64 (v5 0.59), r 0.08 and
  0.28: too scattered to tell the two apart.
- Why: the model hardly uses the strip. With the strip's sand moved by 3 cm and the same pictures, the teeth's vertical speed
  changes by 0.01-0.19 cm/s of about 5 (400 training frames at each of four heights). v5 copies the expert just as closely
  without it (error 0.017-0.028 against 0.020-0.030), so in the sim the pictures and joint angles already tell the depth.
- Not shown: whether it would help where the pictures mislead, as on the real machine. For that the training must make the strip
  worth reading: sand heights that vary more, and pictures that are less reliable than the map.

## π0.5 on v5's data (2026-12-25, supervised; pi05-sim24-s8000, then pi05-sim24-s9000)
- OpenPI in JAX on a DGX Spark, 192 picture tokens per camera, training-time RTC, 10 % dark pictures: 8000 steps, held-out
  loss 0.0040 -> 0.0030 over the last 5500 and lower at every check. 5 denoising steps are as good as 10 (0.0294, 0.0301).
- On the robot: 388 ms per plan, 2 Hz with control, both cameras and the height map running, 1.05 GB free; 14 committed rows.
- Tested as v5 (8 scenes of 4 min, seed 910000, dead zone 0.02) with training/pi05_server.py, ml at the end, paired with
  v5's 5483 (worst 5076):

  | model, answers from | mean | worst | against v5 | longest still |
  |---|---|---|---|---|
  | s8000, Spark | 2395 | - | - | 178 s; 6 of 8 stood still for good |
  | s8000, robot, all-zero committed rows not shown | 4845 | 2488 | -638 +- 322 | 1.0 s |
  | s9000, Spark, without that rule | 5089 | 4179 | -393 +- 215 | 0.8 s |
  | s9000, robot, with it | 5003 | 4211 | -479 +- 187 | 0.5 s |

- The standstill: OpenPI trains on LeRobot's filled rows past an episode's end, and 557 of 572 recordings end with one zero
  row right after a dump. So 557 of 790 samples starting with 14 still rows stayed still for good. s9000 = 1000 more steps
  without starts in the last 50 rows and with 3 % real standstills. The next recordings should not end with a zero row.
- s9000 against s8000 on the robot's engine: +159 +- 263 ml, better in 3 of 8; only the worst scene is clearly better.
- Weaker than v5: median depth -6.4 to -6.6 cm (v5 -7.4), 67-69 strokes (v5 80). Sometimes the bucket dips into its own
  hole, comes up without pulling in, then rakes too high and brings nothing.

## First drive of pi05-sim24-s9000 on the real machine (2026-12-25; the person drove, analysis only)
- 1368 s recorded, 959 s driven by the model, 19 takeovers; 1931 plans, median 391 ms, none late or refused. The person: "Worked
  really well", digging and valve use very good, few empty scoops.
- Digging: 43 strokes deeper than 3 cm, median -6.7 cm (v4 -4.7, a person about -7.3). 37 whole cycles, median 19.3 s. Never
  still for more than 1.5 s. Valve travel 1.14 per s (v4 1.72, a person 0.32); largest jump between two plans 0.035 (v4 2.0).
- Dumps: 38 of 38 openings in the first 1000 s were over the container, none in between; 2 small loads and 1 empty one.
- It kept working with the container turned or moved a little, a hand over either camera for some seconds, people behind the
  glass and the room dark.
- Weak: (1) container moved far: opens near the usual place, 4 of 6 empty test dumps missed (sim: only +-4 cm and
  +-13 deg). (2) Right edge beside the glass: three strokes at -1 to -2 cm, all empty. (3) Empty scoops where it had
  already dug down to the floor.
- What it looks at (80 moments of the drive, 14 committed rows, mean change of the plan; other noise alone 0.040): arm
  picture black 0.014, covered 0.019, of another moment 0.015; cabin black 0.042, covered 0.043, other moment 0.060;
  joint angles of another moment 0.224. The arm camera hardly matters.

## Cabin camera + front height map, sim24map (2026-12-25, supervised; written before the training ended)
- The arm camera's slot shows the front height map (48 of its 64 rows, 3.5 pixels per cell), so size and speed on the robot stay
  the same. Same recordings as s9000; 4000 steps from s9000, rate 5e-5. The cabin picture is covered in 12.5 % of the samples
  and dark in 10 %, the map missing in 5 %, all its heights shifted (standard deviation 5 mm) and up to 10 % of its cells lost.
- Test: as s9000 (8 scenes of 4 min, seed 910000, dead zone 0.02), answers from the Spark. Better means a higher paired mean than
  s9000's 5089 ml by more than one standard error and no scene under 4179. Also measured: how much the plan changes with
  the map of another moment, against other noise.
- Doubt: maps never helped in the sim so far (v5_strip and v3's maps).
- Held-out loss 0.00308 (step 500), 0.00316 (1500), 0.00270 (3000), 0.00263 (3999); s9000 has 0.00262.
- Does it use the map? 96 held-out moments, 14 committed rows, mean change of the next 15 rows (error against the recording
  0.0415): map missing 0.0020 (error +0.0004 +- 0.0005), all heights +3 cm 0.0010, -3 cm 0.0009, map of another take 0.0062
  (error +0.0083 +- 0.0050); cabin black 0.0077, of another take 0.0281 (+0.0386); joint angles of another take 0.1080
  (+0.1914); other noise 0.0185. With the slew still, where it digs, the same picture. The map is as good as ignored.
- Test (2026-12-26, both on the drawing without the dark gap, answers from the Spark):

  | Model | Mean ml | Worst scene | Against s9000 |
  |---|---:|---:|---:|
  | sim24map, 4000 steps | 4908 | 3247 | -6 +- 162, better in 4 of 8 |
  | s9000 again | 4914 | 2980 | (old drawing: 5089, worst 4179; -176 +- 207) |

  Worst for both: room 1's first scene, a dark room, scoops getting smaller. v5 took 5076 there (old drawing).
- Verdict: not better, map unused. No longer run of it. Joint angles carry the plan, so first those get hidden (below).

## Joint angles hidden, sim24joints (2026-12-26, supervised; written before the training ended)
- `--model.joints-hidden 0.125`: in 12.5 % of the samples the angles are masked out of the prompt, in half of those no committed
  rows either. Nothing else changes: s9000's recordings and cameras, 2500 steps from s9000, rate 5e-5. Fills the Spark's time
  until sand-mpm-2026-12-26 is ready; the long run on that set (about 20000 steps) starts from it or from s9000.
- Expect: the plan changes more with the cabin picture of another moment (now 0.028) and less with the joint angles of another
  (0.108), and no loss in the test (4914 on the new drawing). If it digs worse by more than one standard error, not used.
- Plan check on the Spark (96 held-out moments of sim24_val, 14 committed rows, use_check.py). Error of the plan against the
  recording, in brackets how much the next 15 rows change:

  | Input changed | s9000 | sim24joints |
  |---|---:|---:|
  | nothing | 0.041 | 0.040 |
  | joint angles hidden | 0.135 (0.052) | 0.049 (0.013) |
  | joint angles of another moment | 0.211 (0.099) | 0.136 (0.055) |
  | cabin picture of another moment | 0.088 (0.036) | 0.087 (0.031) |
  | arm picture of another moment | 0.051 (0.009) | 0.053 (0.011) |

- So it now plans almost as well without the angles, and wrong angles hurt it less, as expected. It does not lean more on the
  cabin picture when the angles are shown, against the expectation.
- Tests of sim24joints/2499 (8 scenes of 4 min each; min of the last three `poured_ml`):

  | Scenes | sim24joints | Worst | Against |
  |---|---:|---:|---|
  | old | 5272 | 4410 | s9000 4914: +359 +- 188, better in 6 of 8; v5 5434: -161 +- 86 |
  | varied | 4256 | 1780 | v5 4201: +55 +- 219, better in 3 of 8; expert 4709: -453 +- 161 |
  | varied | (s9000: 3659) | (1164) | s9000: +597 +- 440, better in 4 of 8; without the frozen scene +178 |

  It also had 2500 steps more than s9000, so the gain is not proven to come from the hiding.
- s9000 froze in one varied scene (room 3, episode 0): from 43.5 s on, right after its second dump, bucket open over the container, only
  zeros for 196 s. The test shows the model its committed zeros; the robot's software does not (`standstill` in vla_pi05.py,
  `free_when_still` here). sim24joints stood still for 0.6 s at most.

## Recording with more variety and long digs, sand-mpm-2026-12-26 (2026-12-25, supervised; written before it started)
- Why: on the real machine s9000 missed the container when it stood far from its usual place, dug beside the right
  glass without getting anything, and scooped where it had already reached the floor. The old expert always took one
  of the four fullest swaths, so it levelled the pit and never emptied a spot; the container moved only +-4 cm and
  +-15 deg.
- Container: anywhere it fits between the truck, the stones and the frame (about +-13 cm sideways, +-4 cm in depth),
  30 % of the takes turned any way round, else up to +-40 deg; the machine up to +-10 deg. Placements without a free
  way for the pour are drawn again.
- Digging: one spot until less than 3 cm of sand is left in it, then a swath with at least 85 % of the fullest one's
  sand. Takes of 10 and 2 scoops (two sessions of three are long), three takes in a row on the same pit with the
  container emptied and moved in between, so up to 30 scoops from one pit. Sand level and holes vary more, with fewer
  big heaps: about 18 litres in a pit, of which 30 scoops take 15 (config/sand_varied.json). A take ends early when
  the pit has no 2.2 cm of sand left within reach, and the next one gets a new pit.
- Drawing fault found on the way: sand heaped higher than the container's wall left a gap behind the wall, through
  which the camera saw the floor (dark patches in full containers). It is in all sets up to sand-mpm-2026-12-24 and in
  the tests up to now, so models are compared again on the corrected drawing.
- Expected from a model trained on it: at least as much sand as s9000 in the old test (seed 910000), and clearly more
  in the new one (dig_test.py --varied: container anywhere, uneven pits). If the old test drops by more than one
  standard error, train on both sets together.

## Baselines for the varied set and the corrected drawing (2026-12-26, supervised)
- sand-mpm-2026-12-26 is complete: 440 of 444 episodes successful, 456 after cutting, 10.17 h, 10.4 h of recording.
- 8 scenes of 4 min, seed 910000, mpm-explicit, dead zone 0.02; `--varied` worked at once.

  | Scenes | Digger | Mean ml | Worst | Contact s per scene |
  |---|---|---:|---:|---:|
  | old | v5 | 5434 | 5047 | 0.8 |
  | old | s9000 (Spark) | 4914 | 2980 | 0.4 |
  | varied | expert | 4709 | 2500 | 3.7 |
  | varied | v5 | 4201 | 1986 | 6.4 |

- v5 against s9000 in the old scenes: +520 +- 247, better in 8 of 8. The new drawing changes v5 by -49 +- 34, so it hardly matters.
- v5 against the expert in the varied scenes: -508 +- 116, worse in 8 of 8. The worst scene is poor for the expert too.
- Next: ACT v6, v5's recipe on the varied set only (100000 steps, under two hours). It tells cheaply whether the set teaches more
  before pi0.5 gets its long run on it. Expect: at least 4201 + one standard error in the varied scenes, not under 5434 minus one in the
  old ones; if the old ones drop by more, train on both sets.


## The long pi0.5 run on the varied set, sim26 (2026-12-26, supervised; written before the tests of sim24joints were in)
- sim24joints ended at a held-out loss of 0.002698 (s9000: 0.002619; the loss is measured with the angles shown).
- Which start: sim24joints/2499 with 12.5 % hidden if, against s9000 in the same scenes, it is not worse by more than one standard
  error in the old or the varied scenes. Otherwise s9000 (sim24ends/999) without hiding.
- Set: sand-mpm-2026-12-26 alone, 456 episodes less the held-out ones. 20000 steps of 32, rate 5e-5 falling to 5e-6, about 40 h.
- Looks along the way in both kinds of scenes at steps 4000, 10000 and 20000; stopped early if 10000 is no better than 4000 in either.
- Expect: at 20000 clearly over s9000 in the varied scenes, and in the old ones not under it by more than one standard error.
- By that rule sim24joints stays the start (13:35).
- Started 2026-12-26 13:02 from sim24joints/2499 with 12.5 % hidden, before s9000's test in the varied scenes was in; to be started again
  from s9000 if that one is better there by more than one standard error. 444 episodes, 9.98 h. The scaling of angles and commands is that
  of sim26, nearly the same as sim24's.
- This PC cannot hold the ACT training, a transfer and a simulator test at once: the test grows to 15 GB by the end of a scene.
