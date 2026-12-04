#!/usr/bin/env python3
import rclpy
from rclpy.action import ActionServer
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from drum_interfaces.action import GetBeats


class BeatServer(Node):
    def __init__(self):
        super().__init__("beat_server")
        self.create_subscription(Float64MultiArray, "hit_times", self.on_hit_times, 10)
        self.server = ActionServer(self, GetBeats, "get_beats", self.execute)

        self.latest = []  # newest hit times from the publisher
        self.latest_id = 0  # counts sets received
        self.sent_id = 0  # last set sent to the client
        self.get_logger().info("Beat server ready")

    def on_hit_times(self, msg):
        self.latest = list(msg.data)
        self.latest_id += 1
        self.get_logger().info(f"Received {len(self.latest)} hits from the publisher")

    def execute(self, goal_handle):
        try:
            if self.latest_id == self.sent_id:  # nothing new since the last answer
                goal_handle.abort()
                return GetBeats.Result()

            self.sent_id = self.latest_id
            hit_times = list(self.latest)
            goal_handle.succeed()
            self.get_logger().info(f"Sent {len(hit_times)} hits")
            return GetBeats.Result(hit_times=hit_times, bpm=0.0)
        except Exception as e:
            self.get_logger().error(f"execute failed: {e!r}")
            goal_handle.abort()
            return GetBeats.Result()


def main():
    rclpy.init()
    node = BeatServer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
