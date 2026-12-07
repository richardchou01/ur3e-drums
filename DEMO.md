# Demo: the robot copies your rhythm

Rhythm only: the robot plays back *when* you hit, on one drum. Note matching
(which drum) lives on the `audio_to_score` branch and isn't part of this demo.

## The loop

| Phase | Time | What happens |
|---|---|---|
| Countdown | 1.5 s | Terminal shows `GET READY` and then `3... 2... 1...` |
| **Your turn** | 5 s | Green `YOUR TURN - PLAY NOW`: the mic records you |
| Gap | ~1 s | Hits are detected and sent to the robot |
| **Robot's turn** | 5 s | Cyan `ROBOT'S TURN`: the arm plays your hits with the same spacing |
| Gap | ~1 s | Then it repeats from the countdown |

The robot starts playing about 1 s after the recording ends. If you start
1 s into your turn, the robot also waits 1 s before its first hit.

## Before you start

- Teach pendant **speed slider at 100%**. The scaled controller stretches
  timing at anything lower, and the rhythm will drag.
- The drum and arm are in the usual spot. The first move goes to the
  rebound pose over 2 s.
- Pick the mic. `--device` takes part of its name, e.g. `--device TONOR`, so you
  don't need its number, which changes between machines and USB ports. If the name
  doesn't match a recording device, the publisher prints the devices that can
  record. To list every device:
  ```
  pixi run python3 -m sounddevice
  ```
  In that list, the mic is the one with a non-zero number of inputs (`(1 in, 0 out)`
  or similar).
- **Build the action interface** (`drum_interfaces`). Without this you get
  `No module named 'drum_interfaces'`. Build it on each new machine, and again
  whenever pixi reinstalls the environment (after a `pixi.toml`/`pixi.lock` change):
  ```
  pixi run build
  ```
  Check it worked:
  ```
  pixi run python3 -c "from drum_interfaces.action import GetBeats; print('ok')"
  ```

## Run it (4 terminals, in this order)

1. Driver. Then on the pendant, start the External Control program:
   ```
   pixi run driver
   ```
2. Beat server:
   ```
   pixi run python3 scripts/beat_server.py
   ```
3. Robot client. It moves to ready and then logs `Ready, waiting for beats`:
   ```
   pixi run python3 scripts/send_trajectory.py
   ```
4. Mic publisher. **Start this last**: it waits for Enter, so roll the camera first:
   ```
   pixi run python3 scripts/audio_publisher.py --source mic --device TONOR
   ```

Press Enter in terminal 4 and play along with the cues. Ctrl+C in terminal 3
stops the arm mid-trajectory. Ctrl+C in terminal 4 stops the loop.

## Tuning on the day

- **Missed hits / `Heard nothing`**: lower the sensitivity, e.g. `--sensitivity 8`.
- **Extra hits from talking or room noise**: raise it, e.g. `--sensitivity 16`.
  Keep the room quiet during your turn, and don't talk over the recording.
- **Which drum / how hard**: the robot plays every hit as one note from Gabe's
  `NOTES` table. Change `RHYTHM_NOTE` near the top of `scripts/send_trajectory.py`
  (`r0`..`r6` = base position, `v0` slowest stroke .. `v2` fastest stroke).
- Every round prints `Heard N hits: 0.52, 1.03, ...`. Check that against what you
  played before you record the take.
- Dry run without playing live, using a wav recorded earlier with `scripts/record.py`:
  ```
  pixi run python3 scripts/audio_publisher.py --source file --wav run_1.wav
  ```
- To check the timing without the real arm, use `pixi run mock` in place of `pixi run driver`.

## Filming tips

- Put terminal 4 in the shot or screen-record it. The coloured banners show
  viewers whose turn it is.
- Keep the patterns simple and clearly spaced: 4 even beats, then
  "long-long-short-short-long". Hits closer than 0.1 s are merged, and very
  fast rolls get shortened strokes.
- Start every take from a fresh run of step 4, so the first round is clean.
