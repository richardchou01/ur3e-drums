import math

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from trajectory_msgs.msg import JointTrajectoryPoint

from drum_interfaces.action import GetBeats

joint_names = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

hz = 8
step = 1.0 / hz

ready_time = 2.0
start = 0.1
lead = 0.5
repeats = 1


def to_duration(t):
    return Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))


def to_radians(degree):
    return (degree / 360.0) * 2 * math.pi


hit_pose = [to_radians(d) for d in [-120.0, -7.42, 7.6, -43.6, -1.35, 76.5]]
rebound_pose = [to_radians(d) for d in [-120.0, -10.0, 7.43, -56.13, -1.43, 62.11]]


def build_trajectory(hit_times, start=start, first_hit=lead):
    trajectories = [(start, rebound_pose)]
    for k, h in enumerate(hit_times):
        t = first_hit + h
        gap = (hit_times[k + 1] - h) if k + 1 < len(hit_times) else 2 * step
        stroke = min(step, gap / 2)  # fast notes get a shorter stroke
        if t - stroke > trajectories[-1][0] + 1e-3:
            trajectories.append((t - stroke, rebound_pose))  # hold up
        trajectories.append((t, hit_pose))  # hit drum
        trajectories.append((t + stroke, rebound_pose))  # rebound
    return trajectories


class TrajectoryClient(Node):
    def __init__(self):
        super().__init__("trajectory_client")
        self.client = ActionClient(
            self,
            FollowJointTrajectory,
            "/scaled_joint_trajectory_controller/follow_joint_trajectory",
        )
        self.beat_client = ActionClient(self, GetBeats, "get_beats")
        self.arm_handle = None
        self.retry_timer = None
        self.waiting_logged = False

    def move_to_ready(self):
        self.client.wait_for_server()
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = joint_names
        point = JointTrajectoryPoint()
        point.positions = rebound_pose
        point.time_from_start = to_duration(ready_time)
        goal.trajectory.points.append(point)
        self.get_logger().info("Moving to the ready (rebound) pose...")
        self.client.send_goal_async(goal).add_done_callback(self.on_ready_response)

    def on_ready_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error("Arm rejected the move to the ready pose")
            rclpy.shutdown()
            return
        self.arm_handle = handle
        handle.get_result_async().add_done_callback(self.on_ready)

    def on_ready(self, future):
        result = future.result().result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().error(
                f"Couldn't reach the ready pose: error {result.error_code} {result.error_string}"
            )
        self.arm_handle = None
        self.get_logger().info("Ready, waiting for beats")
        self.request_beats()

    def request_beats(self):
        self.beat_client.wait_for_server()
        goal = GetBeats.Goal(repeats=repeats)
        future = self.beat_client.send_goal_async(goal)
        future.add_done_callback(self.on_beats_goal_response)

    def on_beats_goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error("Beat server rejected the request")
            rclpy.shutdown()
            return
        handle.get_result_async().add_done_callback(self.on_beats_result)

    def on_beats_result(self, future):
        response = future.result()
        if response.status == GoalStatus.STATUS_ABORTED:
            # the server has nothing new yet, ask again shortly
            if not self.waiting_logged:
                self.get_logger().info("Waiting for the next recording...")
                self.waiting_logged = True
            self.retry_later(0.1)
            return
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().warn(
                f"Beat server problem (goal status {response.status}), asking again in 1 s"
            )
            self.retry_later(1.0)
            return

        self.waiting_logged = False
        hit_times = list(response.result.hit_times)
        if not hit_times:  # the recording had no hits
            self.get_logger().info("No hits heard in that recording")
            self.retry_later(0.1)
            return
        self.get_logger().info(f"Got {len(hit_times)} hits")
        self.send_trajectory(hit_times)

    def retry_later(self, seconds):
        self.retry_timer = self.create_timer(seconds, self.retry)

    def retry(self):
        if self.retry_timer is not None:  # remove the timer after it expirees
            self.destroy_timer(self.retry_timer)
            self.retry_timer = None
        self.request_beats()

    def send_trajectory(self, hit_times):
        self.client.wait_for_server()  # wait for a connection else the program can hang

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = joint_names

        trajectories = build_trajectory(hit_times)

        for t, positions in trajectories:
            point = JointTrajectoryPoint()
            point.positions = positions
            point.time_from_start = to_duration(t)
            goal.trajectory.points.append(point)

        future = self.client.send_goal_async(goal)
        future.add_done_callback(self.on_goal_response)

    def on_goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error("Arm rejected the trajectory")
            rclpy.shutdown()
            return
        self.get_logger().info("Playing...")
        self.arm_handle = handle
        handle.get_result_async().add_done_callback(self.on_result)

    def on_result(self, future):
        result = future.result().result
        if result.error_code == FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().info("Done")
        else:
            self.get_logger().error(
                f"Arm stopped early: error {result.error_code} {result.error_string}"
            )
        self.arm_handle = None
        self.request_beats()  # loop: ask for the next recording's hits

    def stop(self):
        if self.arm_handle is not None:
            future = self.arm_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
            self.get_logger().info("Stopped the arm")


def main():
    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )  # we handle Ctrl+C ourselves
    node = TrajectoryClient()
    node.move_to_ready()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.stop()
    except ExternalShutdownException:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
