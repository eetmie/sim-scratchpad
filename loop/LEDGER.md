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
