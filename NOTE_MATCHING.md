# Testing note matching

The goal is to work out *which* note was played, as well as when. This is
offline for now: it reads saved recordings and isn't connected to the live mic
loop in `DEMO.md`.

```
recording.wav --audio_to_score.py--> score.json --send_trajectory.py --score--> robot
                     ^
               notes_db/ (recorded once by record_notes.py)
```

All commands run on the lab machine from the repo folder, with the driver
running (`pixi run driver`, plus External Control on the pendant).

## 1. Record the note library (once)

The robot plays every note in `NOTES` 8 times while the mic records it:
2 takes of 21 notes, about 5 minutes.

```
pixi run python3 scripts/record_notes.py --device TONOR
```

- Set the mic position and gain the way you'll record performances, and **don't
  change them afterwards**. Loudness is how `v0`/`v1`/`v2` are told apart.
- Each recording logs how many hits the detector found and how many line up with
  the 8 strokes. Extra detected hits (stick bounce, ringing) are expected and
  ignored. The real stroke times are saved next to each recording as
  `takeN.hits.json`, and the matcher uses those. Recordings marked `CHECK` are listed at the
  end. Delete them (`.wav` and `.hits.json`) and re-record just those notes:
  `--notes r3_v1 r5_v0`.
- Recordings made before `.hits.json` existed still work. Run this once and the
  extra hits in them are ignored too:
  ```
  pixi run python3 scripts/audio_to_score.py label-db notes_db
  ```
- Running it again adds `take3`, `take4`, ... More takes make matching more reliable.
- Try a small set first: `--notes r0_v0 r0_v2 r6_v0 r6_v2 --takes 1`.

## 2. Check the notes can be told apart

```
pixi run python3 scripts/audio_to_score.py check-db notes_db
```

This matches every recorded hit against the other takes, then prints the
percentage it got right and which notes it mixes up. It also lists each note's
**level** (median peak, dB). The `v0`/`v1`/`v2` of one position should be clearly
apart, a few dB each. If they're about the same, the robot isn't hitting harder
for the faster strokes, and no matching can separate them. The fix for that is in
`NOTES`: a bigger difference in stroke time or height. If two notes are always
confused, treat them as one.

## 3. Record yourself, transcribe, and have the robot imitate it

Use the same mic, position and gain as the note library. Record yourself (no ROS
needed). It counts down, then records for 6 s:

```
pixi run python3 scripts/record_take.py my_take.wav --device TONOR
```

Turn the recording into a score:

```
pixi run python3 scripts/audio_to_score.py transcribe my_take.wav --db notes_db -o score.json
```

This prints each hit's time, the matched note, and how confident the match is.
**Check the hit count first** against what you played:
- **Extra hits about 0.1–0.2 s after real ones:** stick bounces. Hits closer than
  0.2 s after the previous one are already dropped. If bounces still get through,
  raise that (`--min-gap 0.3`). If you play fast notes on purpose, lower it.
- **Soft strokes missing:** lower `--height` (default `0.1`, i.e. 10% of the
  loudest hit), e.g. `--height 0.05`.

The last lines say whether `send_trajectory.py` can play the score. Then, with
the driver running (stop the rhythm-loop `send_trajectory.py` if it's running):

```
pixi run python3 scripts/send_trajectory.py --score score.json
```

The arm takes 1 s to reach the first note, then plays the rest with your timing.
`--score` with no file plays `MY_SCORE` from `send_trajectory.py`.
