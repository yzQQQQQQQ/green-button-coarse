"""Operator-started, single-wall right-arm preapproach; no contact stage."""
import argparse
import copy
import fcntl
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from coarse_button_check import capture, current_state, observe_series
from robot_run_helpers import measure_endpoint, same_button, save
from right_joint_feedback import RightJointFeedback
from wall_execute import START_DEG, checked_live_start, driver_overlay, execute_checked
from wall_live_path import _fk, _joint_positions, validate_live_path
from wall_plan import NAMES, TCP, plan_preapproach
from initial_pose import OFFSET_FRAME


def measure(node, enc, out, info, target_uv):
    out.mkdir()
    rejected = []
    for attempt in range(2):
        info["observations"] = []
        try:
            samples, measured = capture(node)
            frame, button = observe_series(samples, info, out, target_uv=target_uv)
            break
        except ValueError as exc:
            if attempt or not str(exc).startswith((
                    "live capture timed out", "too few independently verified button observations")):
                raise
            rejected.append({"reason": str(exc), "observations": info["observations"]})
            info["capture_retries"] = rejected
    # Keep the multi-frame agreement gate and fuse the normals that passed it.
    # The frame closest to the median center remains the overlay image.
    inliers = [obs for obs in info["observations"] if "normal" in obs]
    normal = np.mean([obs["normal"] for obs in inliers], axis=0)
    lift_samples = [item["head_positions"]["lift_joint"] for item in samples]
    if max(lift_samples) - min(lift_samples) > .001:
        raise ValueError("lift moved during camera capture")
    button = dict(button, normal=(normal / np.linalg.norm(normal)).tolist(),
                  lift_m=float(frame["head_positions"]["lift_joint"]))
    info["button"] = button
    info["normal_frames"] = len(inliers)
    state = current_state(node, measured)
    for attempt in range(5):
        try:
            angles = np.radians(enc.degrees(max_age=.18))
            break
        except RuntimeError:
            if attempt == 4:
                raise
            rclpy.spin_once(node, timeout_sec=.02)
    if np.max(abs(angles - _joint_positions(state))) > np.radians(START_DEG):
        raise ValueError("encoder and planning state disagree")
    for name, angle in zip(NAMES, angles):
        state.joint_state.position[state.joint_state.name.index(name)] = float(angle)
    return frame, button, state


def preview(node, state, frame, button, path, output):
    image = frame["rgb"].copy()
    camera = np.linalg.inv(frame["T"])
    config = copy.deepcopy(state)
    links = [f"right_arm_link{i}" for i in range(1, 8)] + [TCP]
    rows = np.unique(np.linspace(0, len(path)-1, min(12, len(path))).astype(int))
    for index in rows:
        for name, angle in zip(NAMES, path[index]):
            config.joint_state.position[config.joint_state.name.index(name)] = float(angle)
        poses = _fk(node, config, links)
        from lift_model import raised_pose
        points = np.array([(camera @ raised_pose(poses[name], button["lift_m"]))[:3, 3] for name in links])
        color = (255, 160, 0) if index == rows[0] else (0, 200, 255)
        for a, b in zip(points, points[1:]):
            if min(a[2], b[2]) <= .05:
                continue
            pixels, _ = cv2.projectPoints(np.float64([a,b]), np.zeros(3), np.zeros(3), frame["k"], frame["d"])
            pixels = np.rint(pixels.reshape(2,2)).astype(int)
            cv2.line(image, tuple(pixels[0]), tuple(pixels[1]), color, 1, cv2.LINE_AA)
    cv2.drawMarker(image, tuple(np.rint(button["uv"]).astype(int)), (0,255,0), cv2.MARKER_CROSS, 20, 2)
    cv2.putText(image, "Model joint centers + TCP | blue: start | yellow: path", (12,28),
                cv2.FONT_HERSHEY_SIMPLEX, .63, (0,180,255), 2)
    if not cv2.imwrite(str(output), image):
        raise OSError(f"could not write {output}")


def run(node, out, report, execute, resume, auto_start, target_uv, check_dispatch):
    report["driver"] = driver_overlay()
    enc = RightJointFeedback(node)
    frame, button, start = measure(node, enc, out/"capture", report.setdefault("capture", {}), target_uv)
    if resume:
        saved_path = (out.parent/resume/"result.json").resolve()
        if saved_path.parent.parent != out.parent.resolve():
            raise ValueError("resume requires a run ID in the new robot runs directory")
        saved = json.loads(saved_path.read_text())
        if saved["driver"] != report["driver"]:
            raise ValueError("the controller has changed since the route preview")
        same_button(saved["capture"]["button"], button)
        plan = saved["plan"]
        if plan.get("offset_frame") != OFFSET_FRAME:
            raise ValueError("saved route uses a different offset; replan without --resume")
        if "model_lift_m" not in plan or abs(button["lift_m"]-plan["model_lift_m"]) > .001:
            raise ValueError("lift height differs from the saved plan")
        if np.max(abs(np.radians(plan["start_deg"])-_joint_positions(start))) > np.radians(START_DEG):
            raise ValueError("right arm moved since the saved plan")
        report["resumed_run"] = resume
    else:
        plan = plan_preapproach(node, start, button["point"], button["normal"], lift_m=button["lift_m"],
                                standoff=.10, retry_step_m=.002, max_offset_m=.006)
    report["plan"] = plan
    if plan["status"] != "planned" or plan["selected"]["stage"] != "preapproach":
        raise RuntimeError(f"planning failed: {plan.get('reason',plan['status'])}")
    selected = plan["selected"]
    preview(node, start, frame, button, selected["preview_path_rad"], out/"route.jpg")
    print("本次轨迹预览:", out/"route.jpg", flush=True)
    print("计划停距 (TCP, mm):", selected["endpoint_standoff_mm"], flush=True)
    last = {}

    def preflight_once():
        checks = report.setdefault("checks", [])
        info = {}
        checks.append(info)
        check_dir = out/f"check_{len(checks)}"
        _, fresh, live = measure(node, enc, check_dir, info, target_uv)
        same_button(button, fresh)
        if np.max(abs(_joint_positions(start)-_joint_positions(live))) > np.radians(START_DEG):
            raise ValueError("right arm moved since preview")
        after = dict(zip(live.joint_state.name, live.joint_state.position))
        for name, old in zip(start.joint_state.name, start.joint_state.position):
            if name not in NAMES and abs(after[name]-old) > .003:
                raise ValueError(f"configuration changed since preview: {name}")
        final = {}

        def refresh_cap():
            readbacks = info["after_wall_readbacks"] = []
            pan_joints = {f"pan_tilt_{i}_joint" for i in (1, 2, 3)}
            for attempt in range(1, 4):
                recent = {}
                readbacks.append(recent)
                latest, observed, current = measure(node, enc, check_dir/f"after_wall_{attempt}", recent, target_uv)
                same_button(button, observed)
                same_button(fresh, observed)
                right_drift_deg = float(np.degrees(np.max(abs(
                    _joint_positions(live)-_joint_positions(current)))))
                recent["right_drift_deg"] = right_drift_deg
                if right_drift_deg > .003:
                    raise ValueError(f"right arm moved {right_drift_deg:.3f} deg during wall validation")
                current_joints = dict(zip(current.joint_state.name, current.joint_state.position))
                changes = {name: current_joints[name]-old for name, old in after.items()
                           if name not in NAMES and abs(current_joints[name]-old) > .001}
                recent["configuration_change_rad_or_m"] = changes
                if not changes:
                    final.update(state=current, button=observed, rgb_s=latest["rgb_s"])
                    return observed["point"], observed["normal"]
                if any(name not in pan_joints or abs(delta) > .0016 for name, delta in changes.items()):
                    raise ValueError(f"configuration changed during wall validation: {changes}")
            raise ValueError("pan-tilt feedback did not return to the validated configuration")

        proof = validate_live_path(node, live, fresh["point"], fresh["normal"], plan, step_m=.002,
                                   lift_m=fresh["lift_m"],
                                   refresh_cap=refresh_cap)
        proof["exposure_age_s"] = node.get_clock().now().nanoseconds*1e-9 - final.pop("rgb_s")
        info["proof"] = proof
        checked_live_start(proof, False)
        last.update(final)
        return proof

    def preflight():
        try:
            return preflight_once()
        except ValueError as exc:
            if str(exc) != "pan-tilt feedback did not return to the validated configuration":
                raise
            # Re-certify the same joint path against the new head pose.
            return preflight_once()

    if not execute and not check_dispatch:
        preflight()
        report["status"] = "preflight_passed"
    save(out, report)
    if check_dispatch:
        action = report["action"] = {}
        execute_checked(node, plan, enc, action, check_scene=preflight, verify_only=True)
        report["status"] = action["stage"]
        return
    if not execute:
        return
    if not auto_start and (not sys.stdin.isatty()
                           or input("现场核对本次轨迹、人员和支架间隙后输入 MOVE 启动：").strip().upper() != "MOVE"):
        report["status"] = "cancelled_before_dispatch"
        return
    action = report["action"] = {}
    execute_checked(node, plan, enc, action, check_scene=preflight)
    measure_endpoint(node, last["state"], last["button"], plan, action, .002)
    report.update(status="preapproach_reached", measured_fk_standoff_mm=action["measured_fk_standoff_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check-dispatch", action="store_true",
                        help="verify through the last start check without sending a goal")
    parser.add_argument("--auto-start", action="store_true", help="execute without the interactive MOVE prompt")
    parser.add_argument("--resume", help="reuse a saved trajectory by run ID")
    parser.add_argument("--button-uv", nargs=2, metavar=("U", "V"), type=int,
                        help="green button pixel to select when there are other green objects")
    args = parser.parse_args()
    if args.auto_start and not args.execute:
        parser.error("--auto-start requires --execute")
    if args.check_dispatch and args.execute:
        parser.error("--check-dispatch and --execute are mutually exclusive")
    out = Path(__file__).resolve().parent/"runs"/(datetime.now().strftime("%Y%m%d_%H%M%S")+f"_{os.getpid()}")
    out.mkdir(parents=True)
    report = dict(status="checking", execute_requested=args.execute, target_uv=args.button_uv)
    with (Path.home()/".right_green_coarse.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node("right_wall75_manual")
        try:
            run(node, out, report, args.execute, args.resume, args.auto_start, args.button_uv, args.check_dispatch)
        except (KeyboardInterrupt, Exception) as exc:
            report.update(status="stopped", reason=f"{type(exc).__name__}: {exc}")
        finally:
            save(out, report)
            node.destroy_node()
            rclpy.shutdown()
    print(report["status"], report.get("reason",""), report.get("measured_fk_standoff_mm",""), out)
    return 0 if report["status"] in ("preflight_passed","ready_for_dispatch",
                                     "preapproach_reached","cancelled_before_dispatch") else 1


if __name__ == "__main__":
    raise SystemExit(main())
