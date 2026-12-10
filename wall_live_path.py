"""Check a planned right-arm polyline again against the single wall and fresh button pose."""
import copy
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from initial_pose import OFFSET_FRAME, STANDOFF, TOLERANCE, backward_target, planned_backward_target
from wall_plan import LOCKED_JOINT_SAMPLE_DEG, LOCKED_TCP_MODE, locked_path_orientation

from button_preapproach_plan import (
    FRAME, NAMES, TCP, HandModel, SnapshotChecker, matrix, micro_path_check,
)


def _call(node, service_type, name, request):
    import rclpy

    client = node.create_client(service_type, name)
    try:
        if not client.wait_for_service(timeout_sec=3.):
            raise RuntimeError(f"{name} unavailable")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=6.)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"{name} did not return a response")
        return future.result()
    finally:
        node.destroy_client(client)


def _fk(node, state, links):
    from moveit_msgs.srv import GetPositionFK

    request = GetPositionFK.Request()
    request.header.frame_id = FRAME
    request.robot_state = state
    request.fk_link_names = links
    res = _call(node, GetPositionFK, "/compute_fk", request)
    if (res.error_code.val != 1 or list(res.fk_link_names) != links
            or len(res.pose_stamped) != len(links)):
        raise ValueError(f"MoveIt FK could not resolve {links} in {FRAME}")
    poses = {}
    for link, stamped in zip(links, res.pose_stamped):
        if stamped.header.frame_id != FRAME:
            raise ValueError(f"unexpected FK frame {stamped.header.frame_id!r}")
        poses[link] = matrix(stamped.pose)
        if not np.isfinite(poses[link]).all():
            raise ValueError(f"nonfinite FK for {link}")
    return poses


def _joint_positions(state):
    js = state.joint_state
    if (len(js.name) != len(js.position) or len(set(js.name)) != len(js.name)
            or not np.isfinite(js.position).all() or not set(NAMES).issubset(js.name)):
        raise ValueError("incomplete or invalid right-arm state")
    return np.array([js.position[js.name.index(k)] for k in NAMES])


def measured_tcp(node, state, q_deg, lift_m=0.):
    """Base-frame right TCP xyz (metres), using actual right joint angles in degrees."""
    q = np.radians(np.asarray(q_deg, dtype=float))
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("seven finite actual right-arm angles in degrees required")
    _joint_positions(state)
    configuration = copy.deepcopy(state)
    js = configuration.joint_state
    for name, pos in zip(NAMES, q):
        js.position[js.name.index(name)] = float(pos)
    from lift_model import raised_pose
    return raised_pose(_fk(node, configuration, [TCP])[TCP], lift_m)[:3, 3]


def _model(node, state, q0, lift_m):
    from rcl_interfaces.srv import GetParameters

    req = GetParameters.Request()
    req.names = ["robot_description", "robot_description_semantic"] + [
        f"robot_description_planning.joint_limits.{joint}.{key}"
        for joint in NAMES for key in ("has_position_limits", "min_position", "max_position")
    ]
    values = _call(node, GetParameters, "/move_group/get_parameters", req).values
    if len(values) != len(req.names):
        raise ValueError("incomplete MoveIt model parameters")
    urdf, srdf = (v.string_value for v in values[:2])
    if not urdf or not srdf:
        raise ValueError("loaded URDF or SRDF missing")
    xml = ET.fromstring(urdf)
    parent = xml.find("joint[@name='right_arm_joint1']/parent").get("link")
    poses = _fk(node, state, [TCP] if parent == FRAME else [TCP, parent])
    from lift_model import active_snapshot, raised_pose
    model = HandModel(xml, raised_pose(poses[parent], lift_m))
    for j in range(len(NAMES)):
        active, lo, hi = values[2+3*j:5+3*j]
        if active.type not in (0, 1) or (active.bool_value and (not lo.type or not hi.type)):
            raise ValueError(f"invalid positional limits for {NAMES[j]}")
        for end, param in enumerate((lo, hi)):
            if param.type == 0:
                continue
            if param.type not in (2, 3):
                raise ValueError(f"nonnumeric positional limit for {NAMES[j]}")
            val = param.double_value if param.type == 3 else float(param.integer_value)
            if not np.isfinite(val):
                raise ValueError(f"nonfinite positional limit for {NAMES[j]}")
            bound = model.limits[end, j]
            model.limits[end, j] = min(val, bound) if end else max(val, bound)
    if (np.any(model.limits[0] >= model.limits[1])
            or not np.allclose(model.pose(q0), raised_pose(poses[TCP], lift_m), atol=.001, rtol=0)):
        raise ValueError("invalid limits or disagreement with live MoveIt TCP FK")
    return active_snapshot(urdf, lift_m), srdf, model


def _scene(node):
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents as C
    from moveit_msgs.srv import GetPlanningScene
    from shape_msgs.msg import SolidPrimitive

    req = GetPlanningScene.Request()
    req.components.components = (C.SCENE_SETTINGS | C.ROBOT_STATE | C.ROBOT_STATE_ATTACHED_OBJECTS
        | C.WORLD_OBJECT_NAMES | C.WORLD_OBJECT_GEOMETRY | C.OCTOMAP | C.TRANSFORMS
        | C.ALLOWED_COLLISION_MATRIX | C.LINK_PADDING_AND_SCALING | C.OBJECT_COLORS)
    snapshot = _call(node, GetPlanningScene, "/get_planning_scene", req).scene
    if snapshot.is_diff or snapshot.robot_state.attached_collision_objects:
        raise ValueError("need a complete scene and verified bare-gripper geometry")
    from moveit_msgs.msg import PlanningSceneWorld
    from wall_scene import wall_object
    snapshot.world = PlanningSceneWorld()
    snapshot.object_colors = []
    diff = PlanningScene()
    diff.is_diff = diff.robot_state.is_diff = True
    diff.world.collision_objects = [wall_object()]
    return snapshot, diff


def validate_live_path(node, state, point, normal, planning, *, step_m, lift_m, refresh_cap=None):
    """Recheck the same path from fresh feedback in the single-wall scene."""
    q0 = _joint_positions(state)
    point, normal = (np.asarray(v, dtype=float) for v in (point, normal))
    if (point.shape != (3,) or normal.shape != (3,) or not np.isfinite([point, normal]).all()
            or not .95 <= np.linalg.norm(normal) <= 1.05):
        raise ValueError("invalid fresh cap plane")
    normal = normal / np.linalg.norm(normal)
    if state.is_diff or state.attached_collision_objects:
        raise ValueError("complete measured bare-gripper robot state required")
    if planning.get("status") != "planned" or planning.get("frame") != FRAME or planning.get("tcp") != TCP:
        raise ValueError("expected verified right TCP plan in base_link")
    selected = planning["selected"]
    stage = selected.get("stage")
    if (stage not in ("preapproach", "reposition") or selected.get("joint_names") != NAMES
            or selected.get("interpolation") != "linear_positions_only"):
        raise ValueError("unsupported stage, joint order or interpolation")
    micro = stage == "reposition"
    locked = planning.get("orientation_mode") == LOCKED_TCP_MODE
    if micro and (step_m is None or not .001 <= step_m <= .005):
        raise ValueError("reposition step must be 1–5 mm")
    path = np.asarray(selected["preview_path_rad"], dtype=float)
    times = np.asarray(selected["preview_time_s"], dtype=float)
    if (path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or times.shape != (len(path),)
            or not np.isfinite(path).all() or not np.isfinite(times).all()
            or times[0] != 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("incomplete or invalid trajectory")

    urdf, srdf, model = _model(node, state, q0, lift_m)
    # Include the segment the controller may traverse from its actual sample to point zero.
    polyline = np.vstack((q0, path))
    if (np.any(polyline < model.limits[0]-1.e-6) or np.any(polyline > model.limits[1]+1.e-6)):
        raise ValueError("path exceeds current effective joint limits")
    if micro and (np.max(np.abs(polyline-q0)) > np.radians(2.)
                  or np.abs(np.diff(polyline, axis=0)).sum() > np.radians(12.)):
        raise ValueError("micro path exceeds joint excursion bounds from live start")
    samples = [q0]
    for a, b in zip(polyline[:-1], polyline[1:]):
        dq = np.abs(b-a)
        sample_angle = LOCKED_JOINT_SAMPLE_DEG if locked else 1.
        steps = max(1, int(np.ceil(dq.sum()/np.radians(sample_angle))))
        if micro:
            steps = max(steps, int(np.ceil((dq @ model.tcp_levers)/.00015)))
        samples.extend(a + f*(b-a) for f in np.arange(1, steps+1)/steps)
    samples = np.asarray(samples)
    micro_report = micro_path_check(model, samples, normal, step_m) if micro else None
    if micro and not micro_report["valid"]:
        raise ValueError(f"fresh micro path exceeds TCP corridor: {micro_report}")
    orientation_report = None
    if locked:
        body = _fk(node, state, ["body_link"])["body_link"][:3, :3]
        target_rotation = body @ Rotation.from_quat(planning["locked_tcp_in_body_xyzw"]).as_matrix()
        orientation_report = locked_path_orientation(model, samples, target_rotation)
        if not orientation_report["valid"]:
            raise ValueError(f"live path changes the locked right TCP orientation: {orientation_report}")

    snapshot, diff = _scene(node)
    with tempfile.TemporaryDirectory(prefix="preflight_scene_") as directory:
        checker = SnapshotChecker(directory, snapshot, diff, state, urdf, srdf)
        checked = checker.check(samples)
        if checked.get("valid") is not True or checked.get("checked") != len(samples):
            raise ValueError(f"live scene rejected path: {checked}")
        digest = checker.digest.hexdigest()

    # The wall is static. Refresh cap geometry after the slower mesh check.
    # The caller verifies that the robot configuration used by the mesh check still holds.
    if refresh_cap is not None:
        if micro:
            raise ValueError("cap refresh unsupported for physical repositioning")
        point, normal = (np.asarray(v, dtype=float) for v in refresh_cap())
        normal /= np.linalg.norm(normal)
    gaps = np.array([model.gap(q, point, normal) for q in samples])
    # For the farthest tool corner, bound travel from the closer sampled endpoint.
    radius_extra = max(0., np.linalg.norm(model.corners, axis=1).max()-np.linalg.norm(model.tcp[:3,3]))
    axes = np.array([np.linalg.norm(axis) for _, axis in model.parts if axis is not None])
    corner_levers = model.tcp_levers + radius_extra*axes
    half_travel = .5 * (np.abs(np.diff(samples, axis=0)) @ corner_levers)
    gap_bound = float(np.min(np.minimum(gaps[:-1], gaps[1:])-half_travel))
    if not np.isfinite(gap_bound) or gap_bound < .025:
        raise ValueError(f"live gripper-to-cap plane bound {gap_bound*1000:.2f} mm below 25 mm")
    tcp = model.pose(path[-1])[:3,3]
    standoff = float((tcp-point)@normal if micro else point[0]-tcp[0])
    target = backward_target(point) if micro else planned_backward_target(point, selected)
    endpoint_error = float(np.linalg.norm(tcp-target))
    if not micro and (planning.get("offset_frame") != OFFSET_FRAME or
                      not np.isfinite(endpoint_error) or endpoint_error > TOLERANCE):
        raise ValueError(f"live base-back endpoint differs by {endpoint_error*1000:.2f} mm")

    return dict(valid=True, samples=len(samples), validation_snapshot_sha256=digest, model_lift_m=lift_m,
                observed_voxels=0, world_objects=["wall_x75"], wall_near_face_x_m=.750, checked_start_rad=q0.tolist(),
                connector_max_joint_deg=float(np.degrees(np.abs(path[0]-q0).max())),
                min_hand_plane_bound_mm=1000*gap_bound, endpoint_tcp_m=tcp.tolist(),
                endpoint_standoff_mm=1000*standoff, endpoint_target_error_mm=1000*endpoint_error,
                path_collision_check=checked, path_orientation_check=orientation_report,
                reposition_check=micro_report)
