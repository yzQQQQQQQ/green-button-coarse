"""Right-arm coarse pre-approach. All ROS calls are read-only or plan-only."""
import copy
import hashlib
import itertools
import json
import os
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


FRAME = "base_link"
WRIST = "right_arm_link7"
TCP = "right_tcp"
NAMES = [f"right_arm_joint{i}" for i in range(1, 8)]
BASE_UP = np.array([0., 0., 1.])
FACE_TOL_DEG = 25.
BODY_X_TOL_DEG = 1.
BODY_X_MODE = "body_link_positive_x_axis_only"
LOCKED_TCP_MODE = "current_tcp_in_body_link"
LOCKED_TCP_TOL_DEG = 1.
LOCKED_JOINT_SAMPLE_DEG = .2


def transform(r=None, xyz=(0., 0., 0.)):
    out = np.eye(4)
    out[:3, 3] = xyz
    if r is not None:
        out[:3, :3] = r
    return out


def numbers(element, key, default):
    return np.asarray([float(x) for x in element.get(key, default).split()])


def origin(xml):
    if xml is None:
        return np.eye(4)
    return transform(Rotation.from_euler("xyz", numbers(xml, "rpy", "0 0 0")).as_matrix(),
                     numbers(xml, "xyz", "0 0 0"))


def matrix(pose):
    p, q = pose.position, pose.orientation
    return transform(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [p.x, p.y, p.z])


def geom_corners(geom):
    from ament_index_python.packages import get_package_share_directory
    shape = list(geom)[0]
    if shape.tag == "mesh":
        uri = shape.attrib["filename"]
        if not uri.startswith("package://"):
            raise ValueError(f"unsupported mesh URI {uri}")
        pkg, name = uri[len("package://"):].split("/", 1)
        data = (Path(get_package_share_directory(pkg))/name).read_bytes()
        count = struct.unpack_from("<I", data, 80)[0]
        if count == 0 or len(data) != 84 + count*50:
            raise ValueError(f"unsupported collision mesh {name}")
        v = np.ndarray((count,3,3), dtype="<f4", buffer=data, offset=96,
                       strides=(50,12,4)).reshape(-1,3)
        bounds = np.stack((v.min(axis=0), v.max(axis=0))) * numbers(shape, "scale", "1 1 1")
    else:
        if shape.tag == "box":
            half = numbers(shape, "size", "") / 2
        elif shape.tag == "cylinder":
            half = np.array([float(shape.attrib["radius"])]*2 + [float(shape.attrib["length"])/2])
        elif shape.tag == "sphere":
            half = np.full(3, float(shape.attrib["radius"]))
        else:
            raise ValueError(f"unsupported collision geometry {shape.tag}")
        bounds = np.stack((-half, half))
    return np.asarray(list(itertools.product(*bounds.T)))


class HandModel:
    """Kinematics and conservative gripper bounds from the loaded MoveIt URDF."""
    def __init__(self, xml, base):
        self.links = {l.attrib["name"]: l for l in xml.findall("link")}
        self.joints = {j.attrib["name"]: j for j in xml.findall("joint")}
        self.parent_joint = {j.find("child").get("link"): j for j in self.joints.values()}
        self.base = base
        self.parts = []
        bounds = []
        proximal = self.joints[NAMES[0]].find("parent").get("link")
        for joint in self.path(proximal, WRIST):
            name, kind = joint.get("name"), joint.get("type")
            jtf = origin(joint.find("origin"))
            if kind == "fixed":
                self.parts.append((jtf, None))
                continue
            if kind != "revolute" or name != NAMES[len(bounds)]:
                raise ValueError(f"unrecognized right-arm chain at {name}")
            self.parts.append((jtf, numbers(joint.find("axis"), "xyz", "1 0 0")))
            lim = joint.find("limit")
            bounds.append([float(lim.get("lower")), float(lim.get("upper"))])
        if len(bounds) != 7:
            raise ValueError("seven right revolute joints required")
        self.limits = np.asarray(bounds).T
        self.tcp = np.eye(4)
        for j in self.path(WRIST, TCP):
            if j.attrib["type"] != "fixed":
                raise ValueError("right_tcp is not fixed to wrist")
            self.tcp = self.tcp @ origin(j.find("origin"))
        if np.linalg.norm(self.tcp[:3,3]) < .001:
            raise ValueError("right_tcp offset missing")
        # Upper bound on TCP travel per radian of each joint, independent of q.
        reach = np.linalg.norm(self.tcp[:3,3])
        levers = []
        for local, axis in reversed(self.parts):
            if axis is not None:
                levers.append(reach * np.linalg.norm(axis))
            reach += np.linalg.norm(local[:3,3])
        self.tcp_levers = np.array(levers[::-1])
        corners = []
        self.collision_links = []
        for link in self.links:
            if not link.startswith("right_gri_"):
                continue
            frames = [np.eye(4)]
            for j in self.path(WRIST, link):
                local = origin(j.find("origin"))
                if j.get("type") == "fixed":
                    frames = [t @ local for t in frames]
                elif j.get("type") == "prismatic":
                    axis = numbers(j.find("axis"), "xyz", "1 0 0")
                    lim = j.find("limit")
                    frames = [t @ local @ transform(xyz=axis*float(lim.get(k)))
                              for t in frames for k in ("lower","upper")]
                else:
                    raise ValueError(f"unsupported tool joint {j.get('name')}")
            for col in self.links[link].findall("collision"):
                vertices = geom_corners(col.find("geometry"))
                self.collision_links.append(link)
                for frame in frames:
                    t = frame @ origin(col.find("origin"))
                    corners.extend(vertices @ t[:3,:3].T + t[:3,3])
        if not {"right_gri_l_link","right_gri_r_link"}.issubset(self.collision_links):
            raise ValueError("collision geometry for both fingers required")
        self.corners = np.array(corners)

    def path(self, parent, child):
        chain = []
        while child != parent:
            j = self.parent_joint[child]
            chain.append(j)
            child = j.find("parent").get("link")
        return reversed(chain)

    def wrist(self, q):
        t = self.base
        angles = iter(q)
        for local, axis in self.parts:
            t = t @ local
            if axis is not None:
                t = t @ transform(Rotation.from_rotvec(axis * next(angles)).as_matrix())
        return t

    def pose(self, q):
        return self.wrist(q) @ self.tcp

    def gap(self, q, center, normal):
        w = self.wrist(q)
        return float(np.min(self.corners @ (w[:3,:3].T @ normal)) + (w[:3,3]-center) @ normal)


def orientations(current, model, normal, fractions=(0., .5, 1.)):
    direction = model.tcp[:3,:3].T @ model.tcp[:3,3]
    forward = current @ (direction / np.linalg.norm(direction))
    inward = -normal
    cross = np.cross(forward, inward)
    angle = np.arctan2(np.linalg.norm(cross), forward @ inward)
    if angle < 1e-8:
        axis = np.array([1., 0., 0.])
    elif np.linalg.norm(cross) < 1e-8:
        basis = np.eye(3)[np.argmin(np.abs(forward))]
        axis = np.cross(basis, forward)
        axis /= np.linalg.norm(axis)
    else:
        axis = cross / np.linalg.norm(cross)
    return [Rotation.from_rotvec(angle*f*axis).as_matrix() @ current for f in fractions]


def surface_basis(normal):
    tangent = np.cross([0.,0.,1.], normal)
    if np.linalg.norm(tangent) < .15:
        tangent = np.cross([1.,0.,0.], normal)
    tangent /= np.linalg.norm(tangent)
    return tangent, np.cross(normal, tangent)


def gripper_alignment(rotation, normal):
    """Angles for TCP +Z (approach) and TCP Y (jaw opening) in base_link."""
    forward, jaw = rotation[:, 2], rotation[:, 1]
    return dict(
        approach_elevation_deg=float(np.degrees(np.arcsin(np.clip(forward @ BASE_UP, -1., 1.)))),
        jaw_elevation_deg=float(np.degrees(np.arcsin(np.clip(jaw @ BASE_UP, -1., 1.)))),
        cap_normal_error_deg=float(np.degrees(np.arccos(np.clip(-forward @ normal, -1., 1.)))),
    )


def body_x_error_deg(rotation, body_x):
    return float(np.degrees(np.arccos(np.clip(rotation[:, 2] @ body_x, -1., 1.))))


def rotation_error_deg(actual, target):
    return float(np.degrees(Rotation.from_matrix(target.T @ actual).magnitude()))


def locked_path_orientation(model, samples, target):
    """Bound TCP angular error along the sampled joint-linear path."""
    samples = np.asarray(samples)
    rotations = np.asarray([model.pose(q)[:3, :3] for q in samples])
    errors = np.degrees(Rotation.from_matrix(target.T @ rotations).magnitude())
    axis_norms = np.asarray([np.linalg.norm(axis) for _, axis in model.parts if axis is not None])
    half_turn = .5 * np.degrees(np.abs(np.diff(samples, axis=0)) @ axis_norms)
    bound = float(np.max(np.maximum(errors[:-1], errors[1:]) + half_turn))
    return dict(valid=bound <= LOCKED_TCP_TOL_DEG, samples=len(samples),
                max_sample_error_deg=float(np.max(errors)), max_error_bound_deg=bound,
                tolerance_deg=LOCKED_TCP_TOL_DEG)


def lateral_candidates(point, standoff, orientation, mode, step, radius):
    from initial_pose import backward_target

    target = backward_target(point, standoff)
    def candidate(y, z):
        return target + [0., y, z], orientation, dict(
            stage="preapproach", standoff_m=standoff, side_m=float(y), up_m=float(z),
            base_lateral_offset_m=[float(y), float(z)], orientation=mode)

    yield candidate(0., 0.)
    for ring in np.arange(step, radius + 1.e-9, step):
        for dy, dz in ((0., -1.), (1., 0.), (-1., 0.), (0., 1.), (1., -1.), (-1., -1.), (1., 1.), (-1., 1.)):
            y, z = ring * np.array([dy, dz]) / np.hypot(dy, dz)
            yield candidate(y, z)


def candidates(point, normal, current, model, standoff):
    ori = orientations(current, model, normal)
    tangent, up = surface_basis(normal)
    # Axial standoff never decreases below the requested distance.
    for extra, side, vertical, rotation in [
        (0,0,0,0), (0,0,0,1), (0,0,0,2), (.03,0,0,0), (.03,0,0,1),
        (.03,.015,0,1), (.03,-.015,0,1), (.05,0,.015,0), (.05,0,0,2),
        (.05,.015,0,0), (.05,-.015,0,0), (.05,0,-.015,1)]:
        d = standoff+extra
        target = point + normal*d + tangent*side + up*vertical
        yield target, ori[rotation], dict(standoff_m=d, side_m=side, up_m=vertical,
                                         orientation=("current","half_to_normal","toward_surface")[rotation])


def mm_candidates(point, normal, start_pose, model, standoff, step, radius, reposition, *, base_back=False):
    if not (.001 <= step <= .005 and step <= radius <= .020):
        raise ValueError("retry step must be 1–5 mm and search radius between step and 20 mm")
    tangent, up = surface_basis(normal)
    current = start_pose[:3,:3]
    if reposition:
        for side, vertical in [(0,0), (1,0), (-1,0), (0,1), (0,-1)]:
            direction = normal + side*tangent + vertical*up
            delta = step * direction / np.linalg.norm(direction)
            target = start_pose[:3,3] + delta
            yield target, current, dict(stage="reposition", standoff_m=float((target-point)@normal),
                                        tcp_delta_m=delta.tolist(), orientation="current")
        return

    rotations = []
    fractions = (1., .75, .5, .25, 0.) if base_back else (0., .5, 1.)
    labels = {1.: "toward_surface", .75: "three_quarters_to_normal", .5: "half_to_normal",
              .25: "quarter_to_normal", 0.: "current"}
    for fraction, rotation in zip(fractions, orientations(current, model, normal, fractions)):
        if not any(np.allclose(rotation, old, atol=1e-8, rtol=0) for _,old in rotations):
            rotations.append((labels[fraction],rotation))
    if base_back:
        from initial_pose import backward_target
        target = backward_target(point, standoff)
        for label, rotation in rotations:
            yield target, rotation, dict(stage="preapproach", standoff_m=standoff,
                                         side_m=0., up_m=0., orientation=label)
        return
    for i in range(1 + int(np.floor(radius/step + 1e-9))):
        r = i*step
        offsets = [(0,0,0)] if i == 0 else [(0,r,0),(0,-r,0),(0,0,r),(0,0,-r)]
        for extra, side, vertical in offsets:
            target = point + normal*(standoff+extra) + tangent*side + up*vertical
            for label, rotation in rotations:
                yield target, rotation, dict(stage="preapproach", standoff_m=standoff+extra,
                                             side_m=side, up_m=vertical, orientation=label)


def micro_path_check(model, samples, normal, step):
    """Conservative TCP corridor between samples of a piecewise joint-linear path."""
    poses = [model.pose(q) for q in samples]
    delta = np.asarray([p[:3,3] - poses[0][:3,3] for p in poses])
    angles = Rotation.from_matrix(np.stack([poses[0][:3,:3].T @ p[:3,:3] for p in poses])).magnitude()
    dq = np.abs(np.diff(samples, axis=0))
    # Any point in each interval is at most half its travel bound from a sampled end.
    half_arc = 0.5 * (dq @ model.tcp_levers)
    half_angle = 0.5 * dq.sum(axis=1)
    travel = np.linalg.norm(delta,axis=1)
    outward = delta @ normal
    max_travel = float(np.max(np.maximum(travel[:-1],travel[1:]) + half_arc))
    min_outward = float(np.min(np.minimum(outward[:-1],outward[1:]) - half_arc))
    max_angle = float(np.max(np.maximum(angles[:-1],angles[1:]) + half_angle))
    eps = min(.00025, .20*step)
    ok = (max_travel <= step + eps and min_outward >= -.00010
          and max_angle <= np.radians(1.) and travel[-1] >= .7*step and outward[-1] >= .45*step)
    return dict(valid=bool(ok), tcp_excursion_bound_mm=1000*max_travel,
                min_outward_bound_mm=1000*min_outward, rotation_bound_deg=float(np.degrees(max_angle)),
                final_displacement_mm=float(1000*travel[-1]), final_outward_mm=float(1000*outward[-1]))


def solve(model, target, rotation, start, orientation_weight=.15):
    def residual(q):
        t = model.pose(q)
        angle = Rotation.from_matrix(rotation.T @ t[:3,:3]).as_rotvec()
        return np.r_[t[:3,3]-target, orientation_weight*angle, .0002*(q-start)]
    bounds = model.limits
    seed = np.clip(start, bounds[0]+1e-8, bounds[1]-1e-8)
    q = least_squares(residual, seed, bounds=bounds, max_nfev=100, ftol=1e-8).x
    err = residual(q)
    return q, float(np.linalg.norm(err[:3])), float(np.degrees(np.linalg.norm(err[3:6])/orientation_weight))


def solve_tool_axis(model, target, axis, start):
    """Constrain the feed direction without constraining rotation around it."""
    def residual(q):
        pose = model.pose(q)
        return np.r_[pose[:3, 3] - target, .075 * (pose[:3, 2] - axis),
                     .0002 * (q - start)]

    lower, upper = model.limits
    seed = np.clip(start, lower + 1.e-8, upper - 1.e-8)
    q = least_squares(residual, seed, bounds=(lower, upper), max_nfev=140, ftol=1.e-8).x
    pose = model.pose(q)
    return q, float(np.linalg.norm(pose[:3, 3] - target)), body_x_error_deg(pose[:3, :3], axis)


class SnapshotChecker:
    """A separate FCL process uses one immutable world, ACM and tool state."""
    def __init__(self, directory, snapshot, diff, state, urdf, srdf):
        from rclpy.serialization import serialize_message
        default = Path(__file__).resolve().parent/"coarse_scene_checker"/"build"/"coarse_scene_checker"
        self.binary = Path(os.environ.get("BUTTON_SCENE_CHECKER", str(default)))
        self.directory = Path(directory)
        if snapshot.is_diff or not srdf:
            raise ValueError("complete MoveIt world and semantic model required")
        self.digest = hashlib.sha256()
        for name, data in (("snapshot.cdr", serialize_message(snapshot)), ("diff.cdr", serialize_message(diff)),
                           ("start.cdr", serialize_message(state)), ("robot.urdf", urdf.encode()),
                           ("robot.srdf", srdf.encode())):
            (self.directory/name).write_bytes(data)
            self.digest.update(data)

    def check(self, path):
        if not self.binary.is_file():
            return dict(valid=None, reason="coarse_scene_checker is not built")
        samples="".join(" ".join(format(float(x),".17g") for x in row)+"\n" for row in path)
        try:
            process=subprocess.run([str(self.binary),str(self.directory)],input=samples,
                                   capture_output=True,text=True,timeout=60,check=True)
            reports=[line[6:] for line in process.stdout.splitlines() if line.startswith("CHECK ")]
            if len(reports)!=1:
                raise ValueError("malformed collision checker response")
            checked=json.loads(reports[0])
            if checked.get("valid") is True and checked.get("checked")!=len(path):
                raise ValueError("collision checker did not visit every sample")
            if checked.get("valid") not in (True,False):
                raise ValueError("collision checker status missing")
            return checked
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            message=getattr(exc,"stderr",None) or str(exc)
            return dict(valid=None, reason=message[-800:])


def plan_preapproach(node, state, point, normal, standoff=0.10, *,
                     retry_step_m=None, max_offset_m=.010, reposition=False, lift_m=0.,
                     level_gripper=False, locked_tcp_in_body=None):
    """Returns JSON-compatible diagnostics. Nothing in this module executes a trajectory."""
    import rclpy
    from rclpy.action import ActionClient
    from geometry_msgs.msg import Pose
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import (CollisionObject, JointConstraint, Constraints,
                                 OrientationConstraint, PlanningSceneComponents)
    from moveit_msgs.srv import GetPositionFK, GetPlanningScene
    from rcl_interfaces.srv import GetParameters
    from shape_msgs.msg import SolidPrimitive
    from initial_pose import OFFSET_FRAME

    point = np.asarray(point, dtype=float)
    normal = np.asarray(normal, dtype=float)
    if (point.shape!=(3,) or normal.shape!=(3,) or not np.isfinite(np.r_[point, normal]).all()
            or not .95 <= np.linalg.norm(normal) <= 1.05 or not .02 <= standoff <= .25):
        raise ValueError("invalid button point, normal, or standoff")
    normal = normal / np.linalg.norm(normal)
    if reposition and retry_step_m is None:
        raise ValueError("reposition requires an explicit retry_step_m")
    locked = locked_tcp_in_body is not None
    constrained = locked or level_gripper
    if (reposition and constrained) or (locked and level_gripper):
        raise ValueError("select one orientation constraint for preapproach only")
    if retry_step_m is not None and not (.001 <= retry_step_m <= .005 and retry_step_m <= max_offset_m <= .020):
        raise ValueError("use a 1–5 mm step and a search radius from step to 20 mm")
    q0 = np.array([state.joint_state.position[state.joint_state.name.index(k)] for k in NAMES])
    if not np.isfinite(q0).all():
        raise ValueError("invalid start joint feedback")
    def service(typ, name):
        client = node.create_client(typ, name)
        if not client.wait_for_service(timeout_sec=3.):
            raise RuntimeError(f"{name} unavailable")
        return client
    def wait(future, seconds):
        rclpy.spin_until_future_complete(node, future, timeout_sec=seconds)
        if not future.done(): raise RuntimeError("MoveIt request timed out")
        return future.result()
    par = service(GetParameters, "/move_group/get_parameters")
    req = GetParameters.Request()
    req.names = ["robot_description","robot_description_semantic"]
    urdf, srdf = [v.string_value for v in wait(par.call_async(req), 5.).values]
    from lift_model import active_snapshot, raised_pose
    collision_urdf = active_snapshot(urdf, lift_m)
    xml = ET.fromstring(urdf)
    root = xml.find("joint[@name='right_arm_joint1']/parent").get("link")
    fk = service(GetPositionFK, "/compute_fk")
    def fk_links(configuration, links):
        req = GetPositionFK.Request()
        req.header.frame_id=FRAME
        req.fk_link_names=links
        req.robot_state=configuration
        res=wait(fk.call_async(req),5.)
        if res.error_code.val!=1 or len(res.pose_stamped)!=len(links):
            raise RuntimeError(f"MoveIt FK failed for {links}: {res.error_code.val}")
        return {k:raised_pose(matrix(v.pose), lift_m) for k,v in zip(res.fk_link_names,res.pose_stamped)}
    links = [TCP, WRIST] + ([] if root == FRAME else [root])
    if constrained and "body_link" not in links:
        links.append("body_link")
    poses = fk_links(state, links)
    model = HandModel(xml, np.eye(4) if root==FRAME else poses[root])
    # MoveIt's planning overrides can be tighter than the loaded URDF.
    keys = ("has_position_limits", "min_position", "max_position")
    req.names = [f"robot_description_planning.joint_limits.{joint}.{key}"
                 for joint in NAMES for key in keys]
    values = wait(par.call_async(req),5.).values
    node.destroy_client(par)
    if len(values) != len(req.names):
        raise RuntimeError("incomplete MoveIt joint-limit parameter response")
    overrides = {}
    for i,name in enumerate(NAMES):
        active,low,high = values[3*i:3*i+3]
        if active.type == 1 and active.bool_value and (low.type == 0 or high.type == 0):
            raise ValueError(f"incomplete MoveIt position limits for {name}")
        for end,param in enumerate((low,high)):
            if param.type == 0:
                continue
            if param.type not in (2,3):
                raise ValueError(f"invalid MoveIt position limit for {name}")
            value = param.double_value if param.type==3 else float(param.integer_value)
            if not np.isfinite(value):
                raise ValueError(f"nonfinite MoveIt position limit for {name}")
            if end == 0:
                model.limits[0,i] = max(model.limits[0,i], value)
            else:
                model.limits[1,i] = min(model.limits[1,i], value)
            overrides.setdefault(name,{})[keys[end+1]] = value
    if (model.limits[1] <= model.limits[0]).any():
        raise ValueError("empty intersection of MoveIt and URDF joint limits")
    if not np.allclose(model.pose(q0), poses[TCP], atol=.001, rtol=0):
        raise ValueError("MoveIt TCP and loaded URDF forward kinematics disagree")
    start_gap = model.gap(q0,point,normal)
    result = dict(status="no_plan", selected=None, attempts=[], frame=FRAME, tcp=TCP,
                  wrist_to_tcp_m=model.tcp[:3,3].tolist(), start_deg=np.degrees(q0).tolist(),
                  effective_joint_limits_deg=np.degrees(model.limits.T).tolist(), joint_names=NAMES,
                  moveit_limit_parameters_rad=overrides,
                  start_hand_plane_gap_m=start_gap, gripper_collision_links=sorted(set(model.collision_links)),
                  model_lift_m=lift_m, offset_frame=OFFSET_FRAME,
                  observed_voxels=0, world_objects=["wall_x75"], wall_near_face_x_m=.750, plan_only=True, executed=False)
    if locked:
        relative_rotation = Rotation.from_quat(locked_tcp_in_body).as_matrix()
        target_rotation = poses["body_link"][:3,:3] @ relative_rotation
        result.update(orientation_mode=LOCKED_TCP_MODE, locked_tcp_in_body_xyzw=list(locked_tcp_in_body))
        targets = list(lateral_candidates(point, standoff, target_rotation, LOCKED_TCP_MODE,
                                           retry_step_m or .002, max_offset_m))
    elif level_gripper:
        body_axis = poses["body_link"][:3, 0]
        result["orientation_mode"] = BODY_X_MODE
        result["body_x_in_base"] = body_axis.tolist()
        targets = list(lateral_candidates(point, standoff, body_axis, BODY_X_MODE,
                                           retry_step_m or .002, max_offset_m))
    else:
        targets = list(mm_candidates(point,normal,model.pose(q0),model,standoff,
                                     retry_step_m or .002,max_offset_m,reposition,base_back=not reposition))
    # Plane clearance uses tool collision meshes at the full modeled aperture range.
    min_gap = .025
    if start_gap<min_gap:
        result["reason"]="start_hand_inside_clearance_margin"
        node.destroy_client(fk)
        return result
    act = ActionClient(node,MoveGroup,"/move_action")
    scratch = tempfile.TemporaryDirectory(prefix="coarse_scene_")
    try:
        if not act.wait_for_server(timeout_sec=3.): raise RuntimeError("/move_action unavailable")
        goal=MoveGroup.Goal()
        goal.planning_options.plan_only=True
        scene=goal.planning_options.planning_scene_diff
        scene.is_diff=True
        scene.robot_state.is_diff=True
        from wall_scene import wall_object
        obj=wall_object()
        scene.world.collision_objects=[obj]
        world_client=service(GetPlanningScene,"/get_planning_scene")
        try:
            world_req=GetPlanningScene.Request()
            c=PlanningSceneComponents
            world_req.components.components=(c.SCENE_SETTINGS|c.ROBOT_STATE|c.ROBOT_STATE_ATTACHED_OBJECTS|
                c.WORLD_OBJECT_NAMES|c.WORLD_OBJECT_GEOMETRY|c.OCTOMAP|c.TRANSFORMS|
                c.ALLOWED_COLLISION_MATRIX|c.LINK_PADDING_AND_SCALING|c.OBJECT_COLORS)
            snapshot=wait(world_client.call_async(world_req),6.).scene
        finally:
            node.destroy_client(world_client)
        # Private copy of the world for this plan-only request.
        from moveit_msgs.msg import PlanningSceneWorld
        snapshot.world=PlanningSceneWorld()
        snapshot.object_colors=[]
        checker=SnapshotChecker(scratch.name,snapshot,scene,state,collision_urdf,srdf)
        result["validation_snapshot_sha256"]=checker.digest.hexdigest()
        start_check=checker.check([q0])
        result["start_collision_check"]=start_check
        if retry_step_m is not None and start_check.get("valid") is not True:
            result["reason"]="original_start_invalid" if start_check.get("valid") is False else "start_check_unavailable"
            if start_check.get("valid") is False and not reposition:
                diagnostic = dict(solved=False, attempts=0, trajectory_generated=False)
                result["goal_ik_diagnostic"] = diagnostic
                for target, rotation, spec in targets:
                    diagnostic["attempts"] += 1
                    solver = solve_tool_axis if level_gripper else solve
                    q, err, angle = solver(model,target,rotation,q0)
                    if (err <= min(.001,.20*retry_step_m)
                            and angle <= (1. if constrained else 3.)
                            and model.gap(q,point,normal) >= min_gap):
                        diagnostic.update(solved=True, target_m=target.tolist(), residual_mm=1000*err,
                                          orientation=spec["orientation"])
                        break
            return result
        # Send the same fully specified scene content as was provided to the
        # independent verifier, without publishing or applying it globally.
        full=copy.deepcopy(snapshot)
        if obj.id in {existing.id for existing in full.world.collision_objects}:
            raise ValueError("local observed collision object ID already used in scene")
        full.world.collision_objects.append(obj)
        goal.planning_options.planning_scene_diff=full
        req=goal.request
        req.start_state=copy.deepcopy(state)
        req.group_name="right_arm"
        req.allowed_planning_time=3.
        req.num_planning_attempts=1
        req.max_velocity_scaling_factor=.08
        req.max_acceleration_scaling_factor=.08
        if locked:
            orientation_constraint = OrientationConstraint()
            orientation_constraint.header.frame_id = FRAME
            orientation_constraint.link_name = TCP
            xyz_w = Rotation.from_matrix(target_rotation).as_quat()
            (orientation_constraint.orientation.x, orientation_constraint.orientation.y,
             orientation_constraint.orientation.z, orientation_constraint.orientation.w) = map(float, xyz_w)
            orientation_constraint.parameterization = OrientationConstraint.ROTATION_VECTOR
            axis_tol = np.radians(.55)
            orientation_constraint.absolute_x_axis_tolerance = axis_tol
            orientation_constraint.absolute_y_axis_tolerance = axis_tol
            orientation_constraint.absolute_z_axis_tolerance = axis_tol
            orientation_constraint.weight = 1.
            req.path_constraints.orientation_constraints = [orientation_constraint]
            result["path_orientation_constraint"] = dict(
                link=TCP, frame=FRAME, per_axis_deg=.55, maximum_error_deg=LOCKED_TCP_TOL_DEG)
        pos_tol = .003 if retry_step_m is None else min(.001, .20*retry_step_m)
        joint_tol = .001 if retry_step_m is None else min(.0001, retry_step_m/50)
        if retry_step_m is not None and not reposition and not constrained:
            relaxed_targets = [(target, rotation, dict(spec, orientation_preference=spec["orientation"],
                                                       orientation="relaxed_angle"))
                               for target, rotation, spec in targets]
            center_count = sum(not spec["side_m"] and not spec["up_m"] for _, _, spec in targets)
            targets = targets[:center_count] + relaxed_targets[:center_count] + targets[center_count:] + relaxed_targets[center_count:]
        for target, rotation, spec in targets:
            attempt=dict(**spec, target_tcp_m=target.tolist())
            result["attempts"].append(attempt)
            relaxed = spec["orientation"] == "relaxed_angle"
            if level_gripper:
                q, pos_err, angle_err = solve_tool_axis(model, target, body_axis, q0)
            else:
                q, pos_err, angle_err = solve(model, target, rotation, q0, .003 if relaxed else .15)
            attempt.update(ik_error_mm=round(pos_err*1000,2),ik_error_deg=round(angle_err,2))
            angle_tol = LOCKED_TCP_TOL_DEG if locked else BODY_X_TOL_DEG if level_gripper else .5 if reposition else 3.
            if pos_err > pos_tol or (not relaxed and angle_err > angle_tol):
                attempt["reason"]="ik_residual"
                continue
            ik_tcp=model.pose(q)
            if constrained:
                face_error = gripper_alignment(ik_tcp[:3,:3], normal)["cap_normal_error_deg"]
                attempt["ik_cap_normal_error_deg"] = face_error
                if face_error > FACE_TOL_DEG:
                    attempt["reason"] = "ik_gripper_alignment"
                    continue
            if relaxed or level_gripper:
                rotation = ik_tcp[:3,:3]
            goal_gap=model.gap(q,point,normal)
            attempt.update(ik_joints_rad=q.tolist(), ik_tcp_m=ik_tcp[:3,3].tolist(),
                           goal_hand_plane_gap_mm=round(goal_gap*1000,2))
            if goal_gap<min_gap:
                attempt["reason"]="goal_gripper_clearance"
                continue
            if start_check.get("valid") is False:
                attempt["reason"]="original_start_invalid"
                continue
            goal_constraint=Constraints()
            for name,val in zip(NAMES,q):
                c=JointConstraint(joint_name=name,position=float(val),weight=1.,
                                  tolerance_above=joint_tol,tolerance_below=joint_tol)
                goal_constraint.joint_constraints.append(c)
            req.goal_constraints=[goal_constraint]
            handle=wait(act.send_goal_async(goal),4.)
            if not handle.accepted: raise RuntimeError("MoveGroup rejected plan-only request")
            reply=wait(handle.get_result_async(),12.).result
            attempt["moveit_code"]=reply.error_code.val
            if reply.error_code.val!=1:
                attempt["reason"]="moveit_plan_failed"
                if reply.error_code.val == -10: break
                continue
            traj=reply.planned_trajectory.joint_trajectory
            if len(traj.joint_names)!=len(NAMES) or set(traj.joint_names)!=set(NAMES) or not traj.points:
                raise RuntimeError("unexpected MoveIt trajectory group")
            order=[traj.joint_names.index(k) for k in NAMES]
            path=np.array([p.positions for p in traj.points])[:,order]
            start_delta=float(np.max(abs(path[0]-q0)))
            attempt["adapted_start_delta_deg"]=float(np.degrees(start_delta))
            if start_delta>1.e-4:
                attempt["reason"]="moveit_changed_start_state"
                continue
            if not np.isfinite(path).all() or np.max(abs(path[-1]-q))>.005:
                attempt["reason"]="trajectory_endpoint_mismatch"
                continue
            times = np.array([p.time_from_start.sec + p.time_from_start.nanosec*1e-9 for p in traj.points])
            if not np.isfinite(times).all() or times[0]<0 or np.any(np.diff(times)<=0):
                attempt["reason"]="invalid_trajectory_times"
                continue
            # Export and check the same joint-linear polyline from the measured start.
            if times[0] > 0:
                path=np.vstack((q0,path))
                times=np.r_[0.,times]
            else:
                path[0]=q0
            if len(path)<2 or times[-1]<=0:
                attempt["reason"]="empty_trajectory"
                continue
            if reposition and (np.max(np.abs(path-q0))>np.radians(2.) or
                               np.abs(np.diff(path,axis=0)).sum()>np.radians(12.)):
                attempt["reason"]="reposition_joint_excursion"
                continue
            samples=[q0]
            for a,b in zip(path[:-1],path[1:]):
                sample_angle = LOCKED_JOINT_SAMPLE_DEG if locked else 1.
                steps=max(1,int(np.ceil(np.sum(abs(b-a))/np.radians(sample_angle))))
                if reposition:
                    steps=max(steps, int(np.ceil(np.abs(b-a)@model.tcp_levers/.00015)))
                samples.extend(a+f*(b-a) for f in np.arange(1,steps+1)/steps)
            if locked:
                orientation_check = locked_path_orientation(model, samples, target_rotation)
                attempt["path_orientation_check"] = orientation_check
                if not orientation_check["valid"]:
                    attempt["reason"] = "path_changes_locked_tcp_orientation"
                    continue
            if reposition:
                attempt["reposition_check"]=micro_path_check(model,samples,normal,retry_step_m)
                if not attempt["reposition_check"]["valid"]:
                    attempt["reason"]="reposition_path_outside_corridor"
                    continue
            gap=min(model.gap(v,point,normal) for v in samples)
            attempt.update(min_sampled_hand_plane_gap_mm=round(gap*1000,2), samples=len(samples))
            if gap<min_gap:
                attempt["reason"]="path_gripper_clearance"
                continue
            if any((sample<model.limits[0]-1.e-6).any() or (sample>model.limits[1]+1.e-6).any()
                   for sample in samples):
                attempt["reason"]="path_joint_limits"
                continue
            path_check=checker.check(samples)
            attempt["path_collision_check"]=path_check
            if path_check.get("valid") is False:
                attempt["reason"]="same_scene_waypoint_invalid"
                continue
            final_state=copy.deepcopy(state)
            for k,val in zip(NAMES,path[-1]):
                final_state.joint_state.position[final_state.joint_state.name.index(k)]=float(val)
            end=fk_links(final_state,[TCP])[TCP]
            target_error=np.linalg.norm(end[:3,3]-target)
            end_orientation_err=np.degrees(Rotation.from_matrix(rotation.T@ end[:3,:3]).magnitude())
            if target_error>(.005 if retry_step_m is None else pos_tol) or end_orientation_err>(.5 if reposition else 4.):
                attempt["reason"]="planned_fk_residual"
                continue
            if constrained:
                alignment = gripper_alignment(end[:3,:3], normal)
                if locked:
                    alignment["locked_tcp_error_deg"] = rotation_error_deg(end[:3,:3], target_rotation)
                    orientation_ok = alignment["locked_tcp_error_deg"] <= LOCKED_TCP_TOL_DEG
                else:
                    alignment["body_x_error_deg"] = body_x_error_deg(end[:3,:3], body_axis)
                    orientation_ok = alignment["body_x_error_deg"] <= BODY_X_TOL_DEG
                attempt["endpoint_alignment"] = alignment
                if not orientation_ok or alignment["cap_normal_error_deg"] > FACE_TOL_DEG:
                    attempt["reason"] = "planned_fk_gripper_alignment"
                    continue
            verified=start_check.get("valid") is True and path_check.get("valid") is True
            attempt["reason"]="accepted_sampled_plan" if verified else "collision_check_unavailable"
            result["status"]="planned" if verified else "candidate_unverified"
            result["selected"]=dict(attempt, goal_joints_rad=path[-1].tolist(), joint_names=NAMES,
                                    endpoint_tcp_m=end[:3,3].tolist(), endpoint_error_mm=round(1000*target_error,2),
                                    endpoint_standoff_mm=round(1000*float(
                                        (end[:3,3]-point)@normal if reposition else point[0]-end[0,3]),2),
                                    endpoint_cap_plane_distance_mm=round(1000*float((end[:3,3]-point)@normal),2),
                                    endpoint_quat_xyzw=Rotation.from_matrix(end[:3,:3]).as_quat().tolist(),
                                    target_quat_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(),
                                    trajectory_points=len(path),
                                    preview_path_rad=path.tolist(),
                                    preview_time_s=times.tolist(), interpolation="linear_positions_only")
            return result
        result["reason"]="original_start_invalid" if start_check.get("valid") is False else "no_accepted_candidate"
        return result
    finally:
        node.destroy_client(fk)
        act.destroy()
        scratch.cleanup()
