#!/usr/bin/env python3
"""Record the note database for audio_to_score.py: the robot plays every note
in NOTES (send_trajectory.py) a few times while the mic records it.

    pixi run python3 scripts/record_notes.py --device TONOR

writes one file per note per take:

    notes_db/r0_v0/take1.wav
    notes_db/r0_v1/take1.wav
    ...

Running it again adds take2, take3, ... next to the existing ones, so you can
top up the database later. Matching works best with 2+ takes per note, all
recorded with the same mic, placement and gain you'll use for the performances
you want to transcribe. Don't touch the mic gain between takes: loudness is how
the velocities (v0/v1/v2) are told apart.

Needs only the driver running (not the beat server, publisher or
send_trajectory.py). Afterwards, check how well the notes can be told apart:

    pixi run python3 scripts/audio_to_score.py check-db notes_db
"""
import argparse
import time
from pathlib import Path

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from scipy.io import wavfile
from trajectory_msgs.msg import JointTrajectoryPoint

from audio_publisher import MicSource, sd
from audio_to_score import detect_hits, load_wav
from send_trajectory import (
    NOTES,
    build_trajectory,
    joint_names,
    ready_time,
    speed_warnings,
    to_duration,
)


def note_score(name, hits, gap, lead):
    """`hits` strokes of one note, `gap` s apart, the first `lead` s in."""
    return [(name, lead)] + [(name, gap)] * (hits - 1)


def next_take_path(db, name):
    folder = Path(db) / name
    folder.mkdir(parents=True, exist_ok=True)
    k = 1
    while (folder / f"take{k}.wav").exists():
        k += 1
    return folder / f"take{k}.wav"


class ArmClient(Node):
    """Sends a trajectory and blocks until the arm has finished it."""

    def __init__(self):
        super().__init__("note_recorder")
        self.client = ActionClient(
            self,
            FollowJointTrajectory,
            "/scaled_joint_trajectory_controller/follow_joint_trajectory",
        )
        self.goal_handle = None  # not `handle`: rclpy's Node owns that name

    def play(self, points):
        self.client.wait_for_server()
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = joint_names
        for t, positions in points:
            point = JointTrajectoryPoint()
            point.positions = list(positions)
            point.time_from_start = to_duration(t)
            goal.trajectory.points.append(point)

        future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        handle = future.result()
        if not handle.accepted:
            raise RuntimeError("Arm rejected the trajectory")
        self.goal_handle = handle
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.goal_handle = None
        result = result_future.result().result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(
                f"Arm stopped early: error {result.error_code} {result.error_string}"
            )

    def move_to(self, positions, seconds):
        self.play([(seconds, positions)])

    def stop(self):
        if self.goal_handle is not None:
            future = self.goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
            self.get_logger().info("Stopped the arm")


def record_note(arm, mic, name, path, args):
    """Play one note `args.hits` times while recording; save to `path`.
    Returns how many hits audio_to_score.py finds in the recording."""
    points, warnings = build_trajectory(
        note_score(name, args.hits, args.gap, args.lead)
    )
    for w in warnings + speed_warnings(points):
        arm.get_logger().warn(f"{name}: {w}")

    duration = points[-1][0] + args.tail
    audio = sd.rec(
        int(duration * mic.sample_rate),
        samplerate=mic.sample_rate,
        channels=1,
        dtype="float32",
        device=mic.device,
    )
    try:
        arm.play(points)
        sd.wait()  # the tail: let the last hit ring out
    except BaseException:
        sd.stop()
        raise

    x = audio[:, 0]
    peak = float(np.max(np.abs(x)))
    if peak >= 0.99:
        arm.get_logger().warn(
            f"{name}: the recording clipped - turn the mic gain down and re-record "
            "every note (loudness has to be comparable across notes)"
        )
    # raw levels, not normalised: loudness is how velocities are told apart
    wavfile.write(path, mic.sample_rate, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return len(detect_hits(load_wav(path)))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--device",
        type=lambda s: int(s) if s.isdigit() else s,
        help="microphone: its number or part of its name, e.g. TONOR "
        "(default: the system's default input)",
    )
    p.add_argument("--db", default="notes_db", help="database folder (default: notes_db)")
    p.add_argument(
        "--notes",
        nargs="+",
        default=list(NOTES),
        metavar="NOTE",
        help="which notes to record (default: all of NOTES)",
    )
    p.add_argument("--takes", type=int, default=2, help="takes of every note (default: 2)")
    p.add_argument("--hits", type=int, default=8, help="strokes per take (default: 8)")
    p.add_argument("--gap", type=float, default=0.5, help="seconds between strokes (default: 0.5)")
    p.add_argument("--lead", type=float, default=0.5, help="seconds before the first stroke (default: 0.5)")
    p.add_argument("--tail", type=float, default=1.0, help="seconds recorded after the last stroke (default: 1.0)")
    p.add_argument("--move-time", type=float, default=1.0, help="seconds to move between notes (default: 1.0)")
    args, _ = p.parse_known_args()  # leave any ROS arguments alone

    unknown = [n for n in args.notes if n not in NOTES]
    if unknown:
        raise SystemExit(f"Unknown notes {unknown}; known notes: {list(NOTES)}")
    build_trajectory(note_score(args.notes[0], args.hits, args.gap, args.lead))  # fail early

    mic = MicSource(args.device)
    per_note = args.move_time + args.lead + (args.hits - 1) * args.gap + args.tail + 0.5
    total = per_note * len(args.notes) * args.takes
    print(
        f"Recording {len(args.notes)} notes x {args.takes} takes x {args.hits} hits "
        f"with {mic.description} into {args.db}/  (about {total / 60:.0f} min)\n"
        "Keep the room quiet, and don't touch the mic or its gain until it's done."
    )
    input("Press Enter to start (Ctrl+C to quit)... ")

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # we handle Ctrl+C
    arm = ArmClient()
    log = arm.get_logger()
    bad = []
    try:
        first = True
        for take in range(1, args.takes + 1):
            for name in args.notes:
                # get to this note's top first, so the recording holds only the strokes
                arm.move_to(NOTES[name].top, ready_time if first else args.move_time)
                first = False
                time.sleep(0.3)  # let the move's noise die down

                path = next_take_path(args.db, name)
                heard = record_note(arm, mic, name, path, args)
                status = "ok" if heard == args.hits else "CHECK"
                log.info(f"[take {take}/{args.takes}] {name}: {path}  heard {heard}/{args.hits} hits  {status}")
                if heard != args.hits:
                    bad.append((path, heard))
    except KeyboardInterrupt:
        arm.stop()
        log.info("Stopped. Files already saved are kept; run again to add more takes.")
    finally:
        arm.destroy_node()
        rclpy.try_shutdown()

    if bad:
        print(
            "\nThese recordings don't have the expected number of hits, so they'll add "
            "wrong examples to the database. Listen to them, then delete them and "
            "re-record just those notes with --notes NAME ..."
        )
        for path, heard in bad:
            print(f"  {path}: heard {heard}/{args.hits}")
    print(f"\nNext: pixi run python3 scripts/audio_to_score.py check-db {args.db}")


if __name__ == "__main__":
    main()
