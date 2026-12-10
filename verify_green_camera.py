"""Measure the green cap from live RGB-D without starting the arms."""
import argparse
import json
from datetime import datetime
from math import dist, isfinite
from pathlib import Path

import rclpy
from coarse_button_check import capture, observe_series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", nargs=3, metavar=("X", "Y", "Z"), type=float,
                        help="independently measured button point in base_link, metres")
    args = parser.parse_args()
    if args.reference and not all(isfinite(v) for v in args.reference):
        parser.error("reference coordinates must be finite")
    rclpy.init()
    node = rclpy.create_node("new_robot_green_camera_verify")
    out = Path(__file__).resolve().parent / "runs" / datetime.now().strftime("camera_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    report = {"observations": []}
    try:
        frames, _ = capture(node, camera_only=True)
        best, button = observe_series(frames, report, out)
        report.update(head_joints=best["head_positions"], K=best["k"].tolist(), D=best["d"].tolist())
        print("button base_link m", button["point"])
        print("camera depth m", button["depth_m"])
        print("center spread mm", report["centre_span_mm"], "normal spread deg", report["normal_span_deg"])
        print("K", report["K"], "D", report["D"])
        if args.reference:
            error_mm = 1000*dist(button["point"], args.reference)
            delta_mm = [1000*(a-b) for a,b in zip(button["point"], args.reference)]
            report.update(reference_base_m=args.reference, reference_error_mm=error_mm,
                          reference_delta_mm=delta_mm)
            print("reference error mm", error_mm, "delta xyz mm", delta_mm)
    except (RuntimeError, ValueError) as exc:
        report["reason"] = str(exc)
        print(report["reason"])
    finally:
        (out/"result.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print("Evidence", out)
        node.destroy_node()
        rclpy.shutdown()
    return int("reason" in report)


if __name__ == "__main__":
    raise SystemExit(main())
