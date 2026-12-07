#!/usr/bin/env python3
import argparse
import time

import numpy as np
import rclpy
import sounddevice as sd
from rclpy.node import Node
from scipy.io import wavfile
from scipy.signal import find_peaks, stft
from std_msgs.msg import Float64MultiArray

record_seconds = 5.0  # listening time
buffer_seconds = 1.0  # buffer time for compute and communication
play_seconds = 5.0  # how long the arm gets to play back what it heard
lead = 0.5  # the client needs this long to start a trajectory

low_hz, high_hz = 40, 10000
sensitivity = 12
min_gap = 0.1


def banner(text, color="1;37"):
    """Big, coloured phase cue on stdout, readable on camera."""
    line = "=" * 40
    print(f"\n\033[{color}m{line}\n   {text}\n{line}\033[0m", flush=True)


def countdown():
    for n in (3, 2, 1):
        print(f"\033[1;33m   {n}...\033[0m", flush=True)
        time.sleep(0.5)


def to_mono_float(data):
    data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data / (np.max(np.abs(data)) + 1e-12)


def detect_hits(audio, sample_rate):
    nperseg, hop = 1024, 256
    frequencies, times, Zxx = stft(
        audio, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop
    )
    band = (frequencies >= low_hz) & (frequencies <= high_hz)
    logmag = np.log1p(100 * np.abs(Zxx[band, :]))

    lag = 3
    prev = np.maximum.reduce([np.roll(logmag, k, axis=1) for k in range(1, lag + 1)])
    flux = np.maximum(logmag - prev, 0).sum(axis=0)
    flux[:lag] = 0

    noise = np.median(np.abs(flux - np.median(flux)))
    height = np.median(flux) + sensitivity * noise
    frame_dt = times[1] - times[0]
    peaks, _ = find_peaks(flux, height=height, distance=max(1, int(min_gap / frame_dt)))
    return [float(t) for t in times[peaks] if t < record_seconds]


class FileSource:
    def __init__(self, path):
        try:
            self.sample_rate, data = wavfile.read(path)
        except FileNotFoundError:
            raise SystemExit(
                f"Couldn't find {path}. Give another file with --wav, or use --source mic"
            )
        self.clip = to_mono_float(data)[: int(record_seconds * self.sample_rate)]
        self.description = (
            f"{path} (first {len(self.clip) / self.sample_rate:.1f} s, repeated)"
        )

    def record(self):
        time.sleep(record_seconds)  # take as long as a real recording would
        return self.clip, self.sample_rate


def input_devices():
    """(number, name) for every device that can record."""
    return [
        (i, d["name"])
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]


class MicSource:
    def __init__(self, device=None):
        try:
            info = sd.query_devices(device, "input")
        except (ValueError, sd.PortAudioError) as e:
            mics = "\n".join(f"  {i}: {name}" for i, name in input_devices())
            raise SystemExit(
                f"Can't record from --device {device!r}: {e}\n"
                f"Devices that can record:\n{mics or '  (none found - is the mic plugged in?)'}\n"
                "Pass one of these numbers, or part of the name, e.g. --device TONOR"
            )
        self.sd, self.device = sd, device
        self.sample_rate = int(info["default_samplerate"])  # a rate the mic supports
        self.description = f"microphone '{info['name']}' at {self.sample_rate} Hz"

    def record(self):
        audio = self.sd.rec(
            int(record_seconds * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
        )
        self.sd.wait()  # blocks for the whole recording
        return to_mono_float(audio[:, 0]), self.sample_rate


class AudioPublisher(Node):
    def __init__(self, source):
        super().__init__("audio_publisher")
        self.pub = self.create_publisher(Float64MultiArray, "hit_times", 10)
        self.source = source
        self.get_logger().info(f"Audio publisher ready, using {source.description}")

    def run_once(self):
        # record
        banner("GET READY", "1;33")
        countdown()
        banner(f">>> YOUR TURN - PLAY NOW ({record_seconds:.0f} s) <<<", "1;32")
        audio, sample_rate = self.source.record()
        recorded_at = time.monotonic()
        banner("STOP - listening done", "1;31")

        # buffer: compute, then publish lead s before the buffer ends
        hits = detect_hits(audio, sample_rate)
        time.sleep(max(0.0, recorded_at + buffer_seconds - lead - time.monotonic()))
        self.pub.publish(Float64MultiArray(data=hits))
        self.get_logger().info(
            f"Heard {len(hits)} hits: " + ", ".join(f"{t:.2f}" for t in hits)
        )
        if hits:
            banner(f"ROBOT'S TURN - {len(hits)} hits", "1;36")
        else:
            banner("Heard nothing - play louder or lower --sensitivity", "1;31")

        # robot plays (5 s), buffer (1 s), then the next recording
        time.sleep(
            max(
                0.0,
                recorded_at
                + buffer_seconds
                + play_seconds
                + buffer_seconds
                - time.monotonic(),
            )
        )


def main():
    global sensitivity
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--source",
        choices=["file", "mic"],
        default="file",
        help="where the audio comes from (default: file)",
    )
    p.add_argument(
        "--wav",
        default="output.wav",
        help="wav file for --source file (default: output.wav)",
    )
    p.add_argument(
        "--device",
        type=lambda s: int(s) if s.isdigit() else s,
        help="microphone for --source mic: its number or part of its name, "
        "e.g. TONOR (default: the system's default input; "
        "list them: pixi run python3 -m sounddevice)",
    )
    p.add_argument(
        "--sensitivity",
        type=float,
        default=sensitivity,
        help="hit threshold; lower hears quieter hits, higher ignores room noise "
        f"(default: {sensitivity})",
    )
    p.add_argument(
        "--no-wait",
        action="store_true",
        help="start listening right away instead of waiting for Enter",
    )
    args = p.parse_args()
    sensitivity = args.sensitivity  # detect_hits reads the module value

    source = MicSource(args.device) if args.source == "mic" else FileSource(args.wav)

    rclpy.init()
    node = AudioPublisher(source)
    try:
        if not args.no_wait:
            # start the robot client first, then roll the camera and press Enter
            input("\nPress Enter to start the first round (Ctrl+C to quit)... ")
        while rclpy.ok():
            node.run_once()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
