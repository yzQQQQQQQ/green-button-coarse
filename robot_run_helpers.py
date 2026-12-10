import json

import numpy as np
from initial_pose import TOLERANCE, planned_backward_target
from wall_live_path import measured_tcp


def save(directory, report):
    tmp = directory / "result.tmp"
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(directory / "result.json")


def same_button(first, second):
    if "lift_m" in first and "lift_m" in second and abs(first["lift_m"]-second["lift_m"]) > .001:
        raise ValueError("lift height changed between observations")
    offset = np.linalg.norm(np.subtract(first["point"], second["point"]))
    angle = np.degrees(np.arccos(np.clip(np.dot(first["normal"], second["normal"]), -1, 1)))
    if offset > .005 or angle > 10.:
        raise ValueError(f"button changed between observations ({offset*1000:.1f} mm, {angle:.1f} deg)")


def measure_endpoint(node, state, obs, plan, action, step_m):
    selected = plan["selected"]
    start, end = (measured_tcp(node, state, action[key], obs["lift_m"])
                  for key in ("start_measured_deg", "final_measured_deg"))
    delta = end-start
    normal = np.array(obs["normal"])
    standoff = float((end-obs["point"])@normal if selected["stage"] == "reposition"
                     else obs["point"][0]-end[0])
    action.update(measured_fk_endpoint_m=end.tolist(), measured_fk_delta_mm=(1000*delta).tolist(),
                  measured_fk_standoff_mm=1000*standoff)
    if selected["stage"] == "reposition":
        direction = np.array(selected["tcp_delta_m"])/step_m
        advance = float(delta @ direction)
        if (not .6*step_m <= advance <= 1.3*step_m or np.linalg.norm(delta) > 1.3*step_m
                or np.linalg.norm(delta-advance*direction) > .35*step_m or delta @ normal <= 0):
            raise RuntimeError("actual encoder FK does not confirm the planned millimetre reposition")
    elif (np.linalg.norm(end-planned_backward_target(obs["point"], selected)) > TOLERANCE
          or np.linalg.norm(end-selected["endpoint_tcp_m"]) > .004):
        raise RuntimeError("actual encoder FK does not confirm the preapproach endpoint")


