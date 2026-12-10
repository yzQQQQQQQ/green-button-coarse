"""Check one fresh second of both arms' ROS joint feedback."""
import math
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

NAMES = [f"{side}_arm_joint{i}" for side in ("left", "right") for i in range(1, 8)]


def main():
    rclpy.init()
    node = rclpy.create_node("check_new_robot_home")
    samples = []

    def receive(msg):
        if not set(NAMES).issubset(msg.name) or len(msg.name) != len(msg.position):
            return
        if len(msg.velocity) != len(msg.name):
            return
        indices = [msg.name.index(name) for name in NAMES]
        rows = [(math.degrees(msg.position[i]), math.degrees(msg.velocity[i])) for i in indices]
        age = node.get_clock().now().nanoseconds*1e-9 - msg.header.stamp.sec - msg.header.stamp.nanosec*1e-9
        if 0 <= age < .5 and all(math.isfinite(v) for row in rows for v in row):
            samples.append((time.monotonic(), rows))

    node.create_subscription(JointState, "/joint_states", receive, qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and (not samples or samples[-1][0]-samples[0][0] < 1):
            rclpy.spin_once(node, timeout_sec=.1)
        if len(samples) < 6 or samples[-1][0]-samples[0][0] < 1:
            raise SystemExit("Missing fresh, complete 14-axis feedback")
        for name, (position, velocity) in zip(NAMES, samples[-1][1]):
            print(f"{name:<19} {position:+8.3f} deg {velocity:+8.3f} deg/s")
        max_angle = max(abs(p) for _, rows in samples for p, _ in rows)
        max_velocity = max(abs(v) for _, rows in samples for _, v in rows)
        print(f"{len(samples)} samples, max position {max_angle:.3f} deg, max speed {max_velocity:.3f} deg/s")
        return 0 if max_angle <= 1. and max_velocity <= 12. else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
