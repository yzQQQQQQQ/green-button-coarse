"""Dispatch one verified, joint-linear right-arm path to the on-robot controller."""

import math
import os
import re
import signal
import time
import uuid
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from initial_pose import STANDOFF, TOLERANCE
from right_joint_feedback import FeedbackUnavailable


NAMES = [f"right_arm_joint{i}" for i in range(1, 8)]
ACTION = "/right_arm_controller/follow_joint_trajectory"
START_DEG = 0.12
GOAL_DEG = 0.18
TRACKING_DEG = 1.0
COMMAND_CAP_DEG_S = 2.0


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def axes(values):
    q = np.asarray(values, dtype=float)
    require(q.shape == (7,) and np.isfinite(q).all(), "invalid right-arm joint vector")
    return q


def checked_live_start(proof, micro):
    """Accept only the single-wall verifier's complete path and actual-start certificate."""
    require(isinstance(proof, dict) and proof.get("valid") is True, "no live single-wall certificate")
    fcl = proof["path_collision_check"]
    require(re.fullmatch(r"[0-9a-f]{64}", proof["validation_snapshot_sha256"])
            and proof["world_objects"] == ["wall_x75"] and proof["wall_near_face_x_m"] == .750 and proof["observed_voxels"] == 0 and proof["samples"] >= 2
            and fcl.get("valid") is True and fcl["checked"] == proof["samples"]
            and proof["min_hand_plane_bound_mm"] >= 25. and 0 <= proof["exposure_age_s"] <= 5.,
            "invalid or stale single-wall path certificate")
    if micro:
        require(proof["reposition_check"]["valid"] is True, "missing live micro-motion envelope")
    else:
        require(abs(.001*proof["endpoint_standoff_mm"] - STANDOFF) <= TOLERANCE, "insufficient live preapproach standoff")
    return np.degrees(axes(proof["checked_start_rad"]))


def checked_points(planning, velocity_caps_rad_s, speed_cap_deg_s=COMMAND_CAP_DEG_S):
    """Preserve the validated position polyline, only lengthening segment times."""
    selected = planning["selected"]
    require(planning["status"] == "planned" and planning["plan_only"] is True
            and planning["executed"] is False and planning["tcp"] == "right_tcp"
            and planning["frame"] == "base_link" and planning["joint_names"] == NAMES
            and selected["joint_names"] == NAMES, "unexpected plan source or joint group")
    require(re.fullmatch(r"[0-9a-f]{64}", planning["validation_snapshot_sha256"])
            and planning["world_objects"] == ["wall_x75"] and planning["wall_near_face_x_m"] == .750
            and planning["observed_voxels"] == 0 and selected.get("stage") == "preapproach"
            and planning["start_collision_check"].get("valid") is True
            and selected["path_collision_check"].get("valid") is True
            and selected["path_collision_check"]["checked"] == selected["samples"]
            and selected["reason"] == "accepted_sampled_plan"
            and selected.get("interpolation") == "linear_positions_only", "incomplete independent collision validation")
    require(planning["start_hand_plane_gap_m"] >= .025
            and selected["min_sampled_hand_plane_gap_mm"] >= 25, "insufficient hand clearance")
    if selected.get("stage") == "reposition":
        require(selected["reposition_check"]["valid"] is True, "invalid reposition envelope")
    q = np.asarray(selected["preview_path_rad"], dtype=float)
    t = np.asarray(selected["preview_time_s"], dtype=float)
    require(q.ndim == 2 and q.shape[1] == 7 and q.shape[0] >= 2 and np.isfinite(q).all()
            and q.shape[0] == selected["trajectory_points"] <= selected["samples"]
            and t.shape == (len(q),) and np.isfinite(t).all()
            and t[0] == 0 and np.all(np.diff(t) > 0), "invalid path or timestamps")
    require(np.max(np.abs(q[0] - np.radians(axes(planning["start_deg"])))) < 1.e-7
            and np.max(np.abs(q[-1] - axes(selected["goal_joints_rad"]))) < 1.e-7,
            "path does not match planned endpoints")
    limits = np.radians(np.asarray(planning["effective_joint_limits_deg"], dtype=float))
    require(limits.shape == (7, 2) and np.isfinite(limits).all()
            and np.all(q >= limits[:, 0] - 1.e-8) and np.all(q <= limits[:, 1] + 1.e-8),
            "invalid joint bounds")
    require(0 < speed_cap_deg_s <= COMMAND_CAP_DEG_S, "invalid joint speed cap")
    caps = np.minimum(axes(velocity_caps_rad_s), math.radians(speed_cap_deg_s))
    require(np.all(caps > 0), "missing positive URDF velocity bounds")
    dt = np.maximum(np.diff(t), np.max(np.abs(np.diff(q, axis=0)) / caps, axis=1))
    # Round up each segment separately so message quantization never exceeds a cap.
    ns = np.r_[0, np.cumsum(np.ceil(dt * 1.e9).astype(np.int64))]
    require(0 < ns[-1] <= 180_000_000_000 and np.all(np.diff(ns) > 0), "invalid retimed duration")
    return q, ns


def driver_overlay():
    require(os.environ.get("ROS_DOMAIN_ID") == "41", "expected new robot ROS domain 41")
    loaded = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (proc / "cmdline").read_bytes().split(b"\0")[0]
            if os.path.basename(cmd) != b"ros2_control_node":
                continue
            maps = (proc / "maps").read_text()
        except FileNotFoundError:
            continue
        except PermissionError:
            continue
        libs = set(re.findall(r"(/[^\n ]*/libem_robot_hardware_can\.so[^\s]*)", maps))
        require(len(libs) == 1 and " (deleted)" not in "\n".join(
            line for line in maps.splitlines() if "libem_robot_hardware_can.so" in line), "unexpected hardware library")
        loaded.append((proc.name, libs.pop()))
    expected = (Path.home() / "em_robot/em_robot_moveit2"
                / "install/em_robot_hardware_can/lib/libem_robot_hardware_can.so").resolve()
    require(len(loaded) == 1 and Path(loaded[0][1]).resolve() == expected,
            "the active controller must use the new robot hardware plugin")
    return dict(pid=loaded[0][0], library=loaded[0][1])


def execute_checked(node, planning, encoders, report, *, check_scene, verify_only=False,
                    speed_cap_deg_s=COMMAND_CAP_DEG_S):
    """One action request. check_scene() must revalidate this live single-wall scene immediately before send."""
    import rclpy
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from action_msgs.srv import CancelGoal
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import JointTolerance
    from controller_manager_msgs.srv import ListControllers
    from rcl_interfaces.msg import ParameterType
    from rcl_interfaces.srv import GetParameters
    from rclpy.action import ActionClient
    from rclpy.qos import qos_profile_action_status_default
    from trajectory_msgs.msg import JointTrajectoryPoint
    from unique_identifier_msgs.msg import UUID

    report.update(stage="not_sent", request_sent=False, accepted=False, reached=False)
    interrupted = []
    old_handlers = {}
    owned_clients = []
    act = None
    status_subscription = None
    other_active = set()
    reply = None
    result_future = None
    goal_uuid = UUID(uuid=list(uuid.uuid4().bytes))
    micro = (planning.get("selected") or {}).get("stage") == "reposition"
    start_deg = .04 if micro else START_DEG
    goal_deg = .05 if micro else GOAL_DEG
    tracking_deg = .15 if micro else TRACKING_DEG
    report["tolerances_deg"] = dict(start=start_deg, goal=goal_deg, tracking=tracking_deg)

    def tick():
        require(not interrupted, "operator requested stop")
        require(rclpy.ok(context=node.context), "ROS context stopped")
        rclpy.spin_once(node, timeout_sec=.018)
        require(not interrupted, "operator requested stop")
        require(not other_active, "another right-arm trajectory is active")

    def await_reply(fut, seconds):
        until = time.monotonic() + seconds
        while not fut.done():
            require(time.monotonic() < until, "ROS service response timeout")
            tick()
        return fut.result()

    def service(kind, name):
        client = node.create_client(kind, name)
        owned_clients.append(client)
        require(client.wait_for_service(timeout_sec=2.), f"unavailable: {name}")
        return client

    def parameter(name, keys):
        req = GetParameters.Request(names=keys)
        cli = service(GetParameters, f"/{name}/get_parameters")
        response = await_reply(cli.call_async(req), 2.)
        require(len(response.values) == len(keys), f"missing parameters on {name}")
        return response.values

    def measured():
        return axes(encoders.degrees(max_age=.18)).copy()

    def wait_for_position(after_stamp=-1):
        deadline = time.monotonic() + .65
        message = "no fresh ROS right-arm feedback"
        while time.monotonic() < deadline:
            tick()
            if encoders.latest is None or encoders.latest[0] <= after_stamp:
                continue
            try:
                return measured(), encoders.latest[0]
            except FeedbackUnavailable as exc:
                message = str(exc)
        raise FeedbackUnavailable(message)

    def settled(target=None, seconds=.32):
        until = time.monotonic() + seconds
        measurements = []
        stamp = -1
        while len(measurements) < 2 or time.monotonic() < until:
            q_meas, stamp = wait_for_position(stamp)
            measurements.append(q_meas)
            if target is not None:
                require(np.max(np.abs(q_meas-target)) <= start_deg, "live start differs from verified path")
        require(np.max(np.ptp(measurements, axis=0)) < .08, "arm not stationary")
        return measurements[-1]

    def duration(ns):
        sec, nano = divmod(int(ns), 1_000_000_000)
        return Duration(sec=sec, nanosec=nano)

    def on_status(message):
        other_active.clear()
        for status in message.status_list:
            uid = bytes(status.goal_info.goal_id.uuid)
            if uid != bytes(goal_uuid.uuid) and status.status in (GoalStatus.STATUS_ACCEPTED,
                    GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING):
                other_active.add(uid)

    def cancel_and_observe():
        # Cancel precisely this UUID, even when the original send reply was lost.
        encoders.resume()
        request = CancelGoal.Request()
        request.goal_info.goal_id = goal_uuid
        pending = None
        observed_result = result_future
        hold_start = None
        hold_q = None
        report.update(cancellation_confirmed=False, stop_observed=False)
        until = time.monotonic() + 3.0
        next_cancel = 0.
        while time.monotonic() < until and rclpy.ok(context=node.context):
            now = time.monotonic()
            if reply is not None and reply.done() and observed_result is None:
                handle = reply.result()
                if not handle.accepted:
                    report.update(stage="rejected", accepted=False)
                    return
                report["accepted"] = True
                observed_result = handle.get_result_async()
            if observed_result is not None and observed_result.done():
                terminal = observed_result.result()
                report["action_status"] = int(terminal.status)
                report["cancellation_confirmed"] = terminal.status == GoalStatus.STATUS_CANCELED
            if now >= next_cancel and "action_status" not in report:
                if pending is None or pending.done():
                    if pending is not None:
                        report["cancel_return_code"] = int(pending.result().return_code)
                    pending = cancel_client.call_async(request)
                next_cancel = now + .25
            try:
                q_actual = measured()
                if hold_q is None or np.max(np.abs(q_actual - hold_q)) > .05:
                    hold_start, hold_q = now, q_actual
                report["stop_observed"] = now - hold_start >= .4
                report["last_measured_deg"] = q_actual.tolist()
            except Exception:
                hold_start, hold_q = None, None
                report["stop_observed"] = False
            if report.get("action_status") in (4, 5, 6) and report["stop_observed"]:
                return
            rclpy.spin_once(node, timeout_sec=.025)

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, lambda number, frame: interrupted.append(number))
        report["driver"] = driver_overlay()
        require(callable(check_scene), "live single-wall revalidation is required")
        sim, interpolation = parameter("right_arm_controller", ["use_sim_time", "interpolation_method"])
        require(sim.type == ParameterType.PARAMETER_BOOL and not sim.bool_value
                and interpolation.type == ParameterType.PARAMETER_STRING and interpolation.string_value == "splines",
                "controller clock or interpolation incompatible with joint-linear positions-only path")
        ctrl = service(ListControllers, "/controller_manager/list_controllers")
        states = await_reply(ctrl.call_async(ListControllers.Request()), 2.).controller
        right = [s for s in states if s.name == "right_arm_controller" and s.state == "active"
                 and s.type == "joint_trajectory_controller/JointTrajectoryController"]
        require(len(right) == 1 and set(right[0].claimed_interfaces) == {f"{k}/position" for k in NAMES},
                "right-arm position controller not active or interfaces differ")
        (description,) = parameter("robot_state_publisher", ["robot_description"])
        urdf = ElementTree.fromstring(description.string_value)
        limits = [float(urdf.find(f"./joint[@name='{k}']/limit").attrib["velocity"]) for k in NAMES]
        keys = [f"robot_description_planning.joint_limits.{k}.{field}" for k in NAMES
                for field in ("has_velocity_limits", "max_velocity")]
        overrides = parameter("move_group", keys)
        require(len(overrides) == 14, "incomplete live MoveIt velocity configuration")
        for i, (enabled, maximum) in enumerate(zip(overrides[::2], overrides[1::2])):
            require(enabled.type == ParameterType.PARAMETER_BOOL and enabled.bool_value
                    and maximum.type == ParameterType.PARAMETER_DOUBLE
                    and math.isfinite(maximum.double_value) and maximum.double_value > 0
                    and math.isfinite(limits[i]) and limits[i] >= 0,
                    f"invalid live velocity configuration: {NAMES[i]}")
            limits[i] = min(limits[i], maximum.double_value) if limits[i] else maximum.double_value
        q, ns = checked_points(planning, limits, speed_cap_deg_s)
        report["effective_velocity_caps_rad_s"] = np.minimum(limits, math.radians(speed_cap_deg_s)).tolist()
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = NAMES
        goal.trajectory.points = [JointTrajectoryPoint(positions=row.tolist(), time_from_start=duration(t))
                                  for row, t in zip(q, ns)]
        goal.path_tolerance = [JointTolerance(name=k, position=math.radians(tracking_deg)) for k in NAMES]
        goal.goal_tolerance = [JointTolerance(name=k, position=math.radians(goal_deg)) for k in NAMES]
        goal.goal_time_tolerance = duration(2_000_000_000)
        act = ActionClient(node, FollowJointTrajectory, ACTION)
        cancel_client = service(CancelGoal, ACTION + "/_action/cancel_goal")
        require(act.wait_for_server(timeout_sec=2.), "trajectory server unavailable")
        status_subscription = node.create_subscription(GoalStatusArray, ACTION + "/_action/status",
                                                       on_status, qos_profile_action_status_default)
        verify = check_scene()
        verified_at = time.monotonic()
        checked_start = checked_live_start(verify, micro)
        report["scene_recheck"] = verify
        report["start_measured_deg"] = settled(np.degrees(q[0])).tolist()
        report.update(retimed_duration_s=float(ns[-1])*1.e-9, goal_uuid=bytes(goal_uuid.uuid).hex())
        actual_start, _ = wait_for_position()
        require(not interrupted and np.max(np.abs(actual_start-np.degrees(q[0]))) <= start_deg
                and np.max(np.abs(actual_start-checked_start)) <= start_deg, "unexpected start")
        require(verify["exposure_age_s"]+time.monotonic()-verified_at <= 5., "scene stale before dispatch")
        report["start_measured_deg"] = actual_start.tolist()
        if verify_only:
            report["stage"] = "ready_for_dispatch"
            return report
        encoders.pause()
        report.update(stage="request_sent", request_sent=True)
        dispatch_time = time.monotonic()
        until = dispatch_time + report["retimed_duration_s"] + 4.
        reply = act.send_goal_async(goal, goal_uuid=goal_uuid)
        while not reply.done():
            tick()
            require(time.monotonic() < dispatch_time + 2., "goal acknowledgment timeout")
        handle = reply.result()
        if not handle.accepted:
            report["stage"] = "rejected"
            raise RuntimeError("trajectory rejected")
        result_future = handle.get_result_async()
        report.update(stage="accepted", accepted=True)
        while not result_future.done():
            tick()
            require(time.monotonic() < until, "trajectory timed out")
        terminal = result_future.result()
        report.update(action_status=int(terminal.status), result_error_code=int(terminal.result.error_code))
        require(terminal.status == GoalStatus.STATUS_SUCCEEDED and terminal.result.error_code == 0,
                f"trajectory terminal status {terminal.status}, result {terminal.result.error_code}: {terminal.result.error_string}")
        encoders.resume()
        actual, _ = wait_for_position()
        encoders.pause()
        err = float(np.max(np.abs(actual-np.degrees(q[-1]))))
        report.update(final_measured_deg=actual.tolist(), final_max_joint_error_deg=err)
        require(err <= goal_deg, "measured joint endpoint differs from goal")
        report.update(stage="reached", reached=True)
        return report
    except BaseException as exc:
        report["error"] = str(exc) or type(exc).__name__
        if (report["request_sent"] and report["stage"] != "rejected"
                and report.get("action_status") != GoalStatus.STATUS_SUCCEEDED):
            try:
                cancel_and_observe()
            except Exception as cancel_error:
                report["cancel_error"] = str(cancel_error)
            if report.get("stage") != "rejected" and not (report.get("action_status") in (4, 5, 6)
                                                          and report.get("stop_observed")):
                report["stop_warning"] = "Stop unconfirmed. Use the on-site emergency stop if motion continues."
                print(report["stop_warning"], flush=True)
        raise
    finally:
        try:
            if act is not None:
                act.destroy()
            if status_subscription is not None:
                node.destroy_subscription(status_subscription)
            for client in owned_clients:
                node.destroy_client(client)
        finally:
            for sig, previous in old_handlers.items():
                signal.signal(sig, previous)
