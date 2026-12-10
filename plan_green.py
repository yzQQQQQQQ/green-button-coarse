"""Read the current green button and save a plan-only preapproach."""
import json
import os
from datetime import datetime
from pathlib import Path

import rclpy
from coarse_button_check import capture, current_state, observe_series
from wall_plan import plan_preapproach


def main():
    rclpy.init()
    node = rclpy.create_node("new_robot_green_plan_only")
    out = Path(__file__).resolve().parent / "runs" / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    out.mkdir(parents=True)
    report = {"observations": [], "status": "checking"}
    try:
        samples, measured = capture(node)
        frame, button = observe_series(samples, report, out)
        result = plan_preapproach(node, current_state(node, measured), button["point"], button["normal"],
                                  standoff=.10, retry_step_m=.002, max_offset_m=.006,
                                  lift_m=frame["head_positions"]["lift_joint"])
        report.update(status=result["status"], plan=result)
        selected = result.get("selected") or {}
        print("Button in base_link (m):", button["point"], flush=True)
        print("Planned standoff (mm):", selected.get("endpoint_standoff_mm"), flush=True)
    except (ValueError, RuntimeError) as exc:
        report.update(status="stopped", reason=str(exc))
    finally:
        (out/"result.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        node.destroy_node()
        rclpy.shutdown()
    print(report["status"], report.get("reason") or report.get("plan", {}).get("reason", ""), out)
    return 0 if report["status"] == "planned" else 1


if __name__ == "__main__":
    raise SystemExit(main())
