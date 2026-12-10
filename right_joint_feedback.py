"""Right-arm joint feedback from the active new robot ROS controller."""
import math
import time

import rclpy
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.qos import qos_profile_sensor_data

NAMES = [f"right_arm_joint{i}" for i in range(1, 8)]
TOPIC = "/right_arm_controller/state"


class FeedbackUnavailable(RuntimeError):
    """No sufficiently recent controller position has arrived."""


class RightJointFeedback:
    def __init__(self, node):
        self.node = node
        self.latest = None
        deadline = time.monotonic() + 5.
        while True:
            publishers = node.get_publishers_info_by_topic(TOPIC)
            if publishers or time.monotonic() >= deadline:
                break
            rclpy.spin_once(node, timeout_sec=.1)
        if (len(publishers) != 1 or publishers[0].node_name != "right_arm_controller"
                or publishers[0].node_namespace != "/"):
            raise RuntimeError("Expected the new robot right-arm controller state publisher")
        self.subscription = None
        self.resume()

    def pause(self):
        if self.subscription is not None:
            self.node.destroy_subscription(self.subscription)
            self.subscription = None
        self.latest = None

    def resume(self):
        if self.subscription is None:
            self.subscription = self.node.create_subscription(
                JointTrajectoryControllerState, TOPIC, self.receive, qos_profile_sensor_data)

    def receive(self, msg):
        feedback = msg.feedback if len(msg.feedback.positions) else msg.actual
        if (set(msg.joint_names) != set(NAMES)
                or len(msg.joint_names) != len(feedback.positions)
                or len(msg.joint_names) != len(feedback.velocities)):
            return
        indices = [msg.joint_names.index(name) for name in NAMES]
        positions = [math.degrees(feedback.positions[i]) for i in indices]
        if not all(math.isfinite(pos) and math.isfinite(feedback.velocities[i])
                   for pos, i in zip(positions, indices)):
            return
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp_ns > 0 and (self.latest is None or stamp_ns > self.latest[0]):
            self.latest = stamp_ns, time.monotonic(), positions

    def degrees(self, max_age=.18):
        if self.latest is None:
            raise FeedbackUnavailable("No complete ROS right-arm feedback")
        stamp_ns, received, positions = self.latest
        message_age = (self.node.get_clock().now().nanoseconds - stamp_ns) * 1e-9
        if not 0 <= message_age <= max_age or time.monotonic() - received > max_age:
            raise FeedbackUnavailable(f"ROS right-arm feedback stale: {message_age:.3f} s")
        return positions.copy()
