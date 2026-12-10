"""Right-arm joint feedback from the active new robot ROS controller."""
import math
import time

import rclpy
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.qos import qos_profile_sensor_data

NAMES = [f"right_arm_joint{i}" for i in range(1, 8)]
TOPICS = ("/right_arm_controller/controller_state", "/right_arm_controller/state")


class FeedbackUnavailable(RuntimeError):
    """No sufficiently recent controller position has arrived."""


class RightJointFeedback:
    def __init__(self, node):
        self.node = node
        self.latest = self.subscription = None
        started = time.monotonic()
        deadline = started + 10.
        stable = None
        stable_since = started
        details = "no controller state publishers"
        while (now := time.monotonic()) < deadline:
            candidate = None
            for topic in TOPICS:
                graph = self.publishers(topic)
                if graph:
                    details = f"{topic}: {graph}"
                    if self.known_endpoint(graph):
                        candidate = topic, graph[0][3]
                    # Never mask a conflict on the preferred state topic.
                    break
                if now - started < 1.:
                    break
            if candidate != stable:
                stable, stable_since = candidate, now
            if stable is not None and now - stable_since >= .25:
                self.topic, self.publisher_gid = stable
                self.resume()
                return
            rclpy.spin_once(node, timeout_sec=.05)
        raise RuntimeError(f"right-arm feedback did not have one stable controller publisher: {details}")

    def publishers(self, topic):
        return [
            (p.node_namespace, p.node_name, p.topic_type, bytes(p.endpoint_gid).hex())
            for p in self.node.get_publishers_info_by_topic(topic)
        ]

    @staticmethod
    def known_endpoint(graph):
        return len(graph) == 1 and graph[0][:3] == (
            "/", "right_arm_controller", "control_msgs/msg/JointTrajectoryControllerState")

    def pause(self):
        if self.subscription is not None:
            self.node.destroy_subscription(self.subscription)
            self.subscription = None
        self.latest = None

    def resume(self):
        if self.subscription is None:
            self.subscription = self.node.create_subscription(
                JointTrajectoryControllerState, self.topic, self.receive, qos_profile_sensor_data)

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
        graph = self.publishers(self.topic)
        if not self.known_endpoint(graph) or graph[0][3] != self.publisher_gid:
            raise FeedbackUnavailable(f"controller publisher changed during the run: {graph}")
        if self.latest is None:
            raise FeedbackUnavailable("No complete ROS right-arm feedback")
        stamp_ns, received, positions = self.latest
        message_age = (self.node.get_clock().now().nanoseconds - stamp_ns) * 1e-9
        if not 0 <= message_age <= max_age or time.monotonic() - received > max_age:
            raise FeedbackUnavailable(f"ROS right-arm feedback stale: {message_age:.3f} s")
        return positions.copy()
