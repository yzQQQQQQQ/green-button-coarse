#!/usr/bin/env python3
"""Locate B1, B2 and E1 in that order using registered head RGB-D frames."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from button_head_observation import _rays
from cabinet_button_pair import center
from cabinet_controls import annotate, recognize
from initial_pose import OFFSET_FRAME, backward_target


CONTROLS = ("B1", "B2", "E1")
DIRECTORY = Path(__file__).resolve().parent
SNAPSHOT_KEYS = ("rgb", "depth", "k", "d", "T")


def depth_position(sample, box):
    """Fit the central cap surface, then intersect the centre pixel's ray."""
    rgb, depth, k, d, transform = (sample[key] for key in SNAPSHOT_KEYS)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or rgb.shape[:2] != depth.shape or depth.dtype.kind != "u" or depth.dtype.itemsize != 2):
        raise ValueError("expected registered BGR8 and 16-bit millimetre depth")
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or d.size not in (0, 4, 5, 8, 12, 14) or not np.isfinite(d).all()):
        raise ValueError("invalid camera intrinsics")
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("invalid optical-to-base transform")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or abs(np.linalg.det(rotation) - 1) > 1e-4):
        raise ValueError("invalid optical-to-base transform")

    x, y, width, height = box
    if x < 0 or y < 0 or x + width > depth.shape[1] or y + height > depth.shape[0]:
        raise ValueError("control box crosses the image boundary")
    u, v = center(box)
    radius = 0.30 * min(width, height)
    if radius < 3:
        raise ValueError("control is too small for depth fitting")
    xx, yy = np.meshgrid(np.arange(x, x + width), np.arange(y, y + height))
    disk = (xx - u)**2 + (yy - v)**2 <= radius**2
    us, vs = xx[disk], yy[disk]
    metres = depth[vs, us] * 0.001
    good = (metres > .15) & (metres < 2.)
    minimum = max(22, int(np.ceil(.78 * len(metres))))
    if good.sum() < minimum:
        raise ValueError("insufficient valid depth in the control centre")

    points = _rays(np.column_stack((us[good], vs[good])), k, d) * metres[good, None]
    median_z = np.median(points[:, 2])
    inliers = np.abs(points[:, 2] - median_z) <= .012
    for _ in range(3):
        if inliers.sum() < minimum:
            raise ValueError("mixed depth or occluded control surface")
        support = points[inliers]
        middle = support.mean(axis=0)
        _, singular, axes = np.linalg.svd(support - middle, full_matrices=False)
        normal = axes[-1]
        inliers &= np.abs((points - middle) @ normal) <= .003
    if (inliers.sum() < minimum or singular[1] / np.sqrt(len(support)) < .001
            or singular[-1] > .45 * singular[1]):
        raise ValueError("poorly supported control plane")
    if normal @ middle > 0:
        normal = -normal
    ray = _rays([[u, v]], k, d)[0]
    if -(normal @ ray) / np.linalg.norm(ray) < .45:
        raise ValueError("control surface viewed at a grazing angle")
    camera_point = ray * ((normal @ middle) / (normal @ ray))
    central = ((us - u)**2 + (vs - v)**2 <= 2.**2) & good
    central_depth = metres[central]
    if central_depth.size < 5 or abs(np.median(central_depth) - camera_point[2]) > .006:
        raise ValueError("control centre depth disagrees with the fitted surface")
    return {
        "uv": [float(u), float(v)], "box": list(box),
        "point_m": (rotation @ camera_point + transform[:3, 3]).tolist(),
        "normal": (rotation @ normal).tolist(),
        "depth_m": float(camera_point[2]), "support_pixels": int(inliers.sum()),
    }


def locate(samples, detect, output):
    observations = {name: [] for name in CONTROLS}
    rejected = {name: [] for name in CONTROLS}
    for index, sample in enumerate(samples, 1):
        image = sample["rgb"]
        found = recognize(image, detect(image))
        selected = {name: found[name] for name in CONTROLS if name in found}
        if not cv2.imwrite(str(output / f"frame_{index}.jpg"), annotate(image, selected)):
            raise OSError("could not write the annotated frame")
        for name in CONTROLS:
            try:
                if name not in selected:
                    raise ValueError("control identity not verified in this frame")
                observations[name].append(dict(frame=index, **depth_position(sample, selected[name])))
            except ValueError as exc:
                rejected[name].append({"frame": index, "reason": str(exc)})

    results = []
    for name in CONTROLS:
        views = observations[name]
        result = {"id": name, "status": "unverified", "observations": views, "rejected": rejected[name]}
        results.append(result)
        if len(views) < max(3, len(samples) // 2 + 1):
            result["reason"] = "too few verified observations"
            continue
        points = np.array([view["point_m"] for view in views])
        normals = np.array([view["normal"] for view in views])
        span_mm = float(np.linalg.norm(points[:, None] - points, axis=-1).max() * 1000)
        span_deg = float(np.degrees(np.arccos(np.clip((normals @ normals.T).min(), -1, 1))))
        result.update(position_span_mm=span_mm, normal_span_deg=span_deg)
        if span_mm > 12 or span_deg > 15:
            result["reason"] = "position or normal inconsistent across frames"
            continue
        point = np.median(points, axis=0)
        normal = normals.mean(axis=0)
        result.update(status="located", point_m=point.tolist(),
                      normal=(normal / np.linalg.norm(normal)).tolist(),
                      preapproach_m=backward_target(point).tolist())
    return results


def load_snapshots(paths):
    from hashlib import sha256

    samples = []
    exposures = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            sample = {key: data[key] for key in SNAPSHOT_KEYS}
        digest = sha256(sample["rgb"].tobytes() + sample["depth"].tobytes()).digest()
        if digest in exposures:
            raise ValueError("duplicate RGB-D snapshot")
        exposures.add(digest)
        samples.append(sample)
    return samples


def live_run(detect, out, plan, report):
    import rclpy
    from coarse_button_check import capture, current_state

    rclpy.init()
    node = rclpy.create_node("locate_b1_b2_e1")
    try:
        samples, measured = capture(node, camera_only=not plan)
        if plan:
            lift = [sample["head_positions"]["lift_joint"] for sample in samples]
            if np.ptp(lift) > .001:
                raise ValueError("lift height changed during capture")
            state = current_state(node, measured)
        report["controls"] = locate(samples, detect, out)
        if plan:
            from wall_plan import plan_preapproach

            os.environ.setdefault("BUTTON_SCENE_CHECKER", str(DIRECTORY / "coarse_scene_checker"))
            for control in report["controls"]:
                if control["status"] == "located":
                    try:
                        control["plan"] = plan_preapproach(
                            node, state, control["point_m"], control["normal"],
                            retry_step_m=.002, max_offset_m=.006, lift_m=float(np.median(lift)))
                    except (ValueError, RuntimeError, OSError) as exc:
                        control["plan"] = {"status": "failed", "reason": str(exc)}
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DIRECTORY / "cabinet_yolo11n_v3_best.pt")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshot", type=Path, nargs="+", help="replay at least three different RGB-D NPZ snapshots")
    mode.add_argument("--plan", action="store_true", help="request three independent MoveIt previews from the same live start")
    args = parser.parse_args()
    if args.snapshot and len(args.snapshot) < 3:
        parser.error("--snapshot requires at least three independently captured RGB-D snapshots")
    out = DIRECTORY / "runs" / (datetime.now().strftime("three_controls_%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    report = {"frame": "base_link", "units": "m", "offset_frame": OFFSET_FRAME,
              "order": list(CONTROLS), "plan_requested": args.plan, "controls": []}
    try:
        from ultralytics import YOLO

        if not args.weights.is_file():
            raise FileNotFoundError(args.weights)
        model = YOLO(str(args.weights))

        def detect(image):
            result = model.predict(image, imgsz=960, conf=.16, device="cpu", verbose=False)[0]
            return [{"label": result.names[int(box.cls.item())], "xyxy": box.xyxy[0].tolist(),
                     "conf": box.conf.item()} for box in result.boxes]

        if args.snapshot:
            report["controls"] = locate(load_snapshots(args.snapshot), detect, out)
        else:
            live_run(detect, out, args.plan, report)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        report["error"] = str(exc)
    (out / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for control in report["controls"]:
        print(control["id"], control["status"], control.get("preapproach_m", control.get("reason")),
              control.get("plan", {}).get("status", ""))
    if "error" in report:
        print(report["error"])
    print(out / "result.json")
    complete = len(report["controls"]) == len(CONTROLS) and all(
        control["status"] == "located" and (not args.plan or control.get("plan", {}).get("status") == "planned")
        for control in report["controls"])
    return 0 if complete and "error" not in report else 1


if __name__ == "__main__":
    raise SystemExit(main())
