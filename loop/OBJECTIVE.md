# Objective of the loop

status: pilot

(pilot: supervised iterations only, each change approved by the person before its runs. The loop runs unattended
only when the line above reads `status: approved`. Only the person changes this file.)

## Goal
An expert, and takeover data from it, that teach ACT policies to dig robustly and in a way that carries over to the
real machine. Not the most sand in the sim: the sim's sand is a randomized load gate on a learned valve model, and an
expert tuned only for sand would learn the sim's gaps (tilt drag in sand is too weak in sim, 0.84 vs 0.67 of free speed).

## Reference (decided by the person, 2026-12-18): B
Optimize robustness and efficiency, kept inside the human's range on measured style statistics
(`/data/datasets/human-driving-demo001`, 5 takes, 8.9 min, ~25 cycles). Not chosen: A, mimic the human drive motion by
motion (too little data, and the sim's weak tilt drag would play copied motions out differently); C, efficiency and
robustness alone (would learn the sim's gaps). Worth copying outright: the human's stuck release (pulse the scoop
while pushing, then lift).

## How a change is judged
Primary, each on its suite, paired per scene against the current best:
- robustness: stalls over 6 s, time on the pit floor, takeovers per hour (policy suites), empty bucket re-dug
- sand: mean and worst tenth (`p10`); a change may not lower either beyond its paired standard error
Bounds from the human drive (outside them a change is rejected even if it moves more sand):
- cycles per minute toward 2.8 (expert 2.1); reversals 30-45 per minute; valve travel 1.0-1.8 per second
- uses the real joint range when it helps (human 2-98 %: tilt 36..134 deg, scoop -112..20; expert 30..115 and -88..22)
- full-stick commands allowed where the human uses them (human 29 % of active commands above 0.9, expert 0 %);
  joints combined as the human does (two or more arm valves at once: human 45 %, expert 35 %)
- nothing that leans on a known sim gap: deeper or faster tilt drags in the sand than the human shows
Noise: 40 clean scenes give about ±20-50 ml paired standard error; 8 long scenes much more. Small effects need the
change repeated on another seed before they count.
