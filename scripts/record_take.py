#!/usr/bin/env python3
"""Record yourself playing, for audio_to_score.py transcribe.

    pixi run python3 scripts/record_take.py my_take.wav --device TONOR --seconds 6

Use the same mic, position and gain as the note library (notes_db): levels are
saved raw, not normalised, because loudness is how the speeds are told apart.
Needs no ROS.
"""
import argparse
import time

import numpy as np
import sounddevice as sd
from scipy.io import wavfile


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out", nargs="?", default="my_take.wav", help="wav to write (default: my_take.wav)")
    p.add_argument("--seconds", type=float, default=6.0, help="recording length (default: 6)")
    p.add_argument(
        "--device",
        type=lambda s: int(s) if s.isdigit() else s,
        help="microphone: its number or part of its name, e.g. TONOR "
        "(default: the system's default input)",
    )
    args = p.parse_args()

    try:
        info = sd.query_devices(args.device, "input")
    except (ValueError, sd.PortAudioError) as e:
        mics = "\n".join(
            f"  {i}: {d['name']}"
            for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0
        )
        raise SystemExit(f"Can't record from --device {args.device!r}: {e}\n"
                         f"Devices that can record:\n{mics}")
    fs = int(info["default_samplerate"])

    input(f"Recording {args.seconds:.0f} s from '{info['name']}'. Press Enter to start... ")
    for n in (3, 2, 1):
        print(f"  {n}...", flush=True)
        time.sleep(0.5)
    print(">>> PLAY NOW <<<", flush=True)
    audio = sd.rec(int(args.seconds * fs), samplerate=fs, channels=1,
                   dtype="float32", device=args.device)
    sd.wait()
    print("STOP")

    x = audio[:, 0]
    if np.max(np.abs(x)) >= 0.99:
        print("WARNING: the recording clipped; turn the gain down (and re-record the "
              "note library at the new gain)")
    wavfile.write(args.out, fs, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    print(f"Saved {args.out}. Next:\n"
          f"  pixi run python3 scripts/audio_to_score.py transcribe {args.out} "
          f"--db notes_db -o score.json")


if __name__ == "__main__":
    main()
