"""Read the head RGB-D camera and plan a right-fingertip pre-approach on the Orin."""
import time
from collections import deque
from threading import Lock, Thread

import cv2
import numpy as np

from button_head_observation import observe


MOUNT = "pan_tilt_cam_link"
OPTICAL = "camera_color_optical_frame"
MOUNT_JOINTS = ("lift_joint", "pan_tilt_1_joint", "pan_tilt_2_joint", "pan_tilt_3_joint")
def mount_from_file():
    import yaml
    from pathlib import Path
    config = Path.home()/"make/src/config/vision_extrinsics.yaml"
    setup = yaml.safe_load(config.read_text())
    solution = (config.parent/setup["solution"]).resolve()
    calibration = yaml.safe_load(solution.read_text())
    if not calibration.get("optimizer_success"):
        raise ValueError("head calibration has no successful solution")
    matrix = np.asarray(calibration["T_pan_tilt_cam_link_camera_color_optical_frame"], dtype=float)
    if matrix.shape != (4,4):
        raise ValueError("invalid head calibration matrix")
    return matrix


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def recent_pairs(rgb, depth, ci, now_mono, now_ros):
    """Pick newest independent exposures first, leaving time for bracketing head feedback."""
    available = [(rx, msg, stamp(msg)) for rx, msg in depth]
    pairs = []
    last_color = last_depth = float("inf")
    for rx, a in sorted(rgb, key=lambda item: stamp(item[1]), reverse=True):
        ts = stamp(a)
        if not 0 <= now_ros-ts <= 2.5 or now_mono-rx <= .3 or last_color-ts < .12:
            continue
        eligible = [(abs(ds-ts), b) for dx,b,ds in available
                    if ds < last_depth and abs(ds-ts) <= .020 and abs(dx-rx) <= .25]
        if not eligible:
            continue
        _, b = min(eligible, key=lambda item:item[0])
        if not (a.header.frame_id == b.header.frame_id == OPTICAL and b.encoding == "16UC1"
                and (a.width,a.height) == (b.width,b.height) == (ci.width,ci.height)):
            raise ValueError("depth is not registered in the colour frame")
        if not pairs and now_ros-ts > 1.:
            break
        pairs.append((rx,a,b))
        last_color,last_depth = ts,stamp(b)
        if len(pairs) == 6:
            break
    return pairs[::-1]


def capture(node, *, camera_only=False):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from cv_bridge import CvBridge
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data as qos
    from head_mount_fk import mount_chain, exposure_pose
    from wall_live_path import _call
    from rcl_interfaces.srv import GetParameters
    from sensor_msgs.msg import CameraInfo, Image, JointState


    bridge = CvBridge()
    if camera_only:
        from ament_index_python.packages import get_package_share_directory
        from pathlib import Path
        desc = (Path(get_package_share_directory("em_robot_description")) /
                "urdf/em_robot_description.urdf").read_text()
    else:
        desc = _call(node, GetParameters, "/move_group/get_parameters",
                     GetParameters.Request(names=["robot_description"])).values[0].string_value
        from lift_model import active_snapshot
        desc = active_snapshot(desc)
    chain = mount_chain(desc)
    mount_to_optical = mount_from_file()
    rgb, depth, info = deque(maxlen=40), deque(maxlen=40), deque(maxlen=12)
    joints = {k: deque(maxlen=500) for k in MOUNT_JOINTS}
    arm = deque(maxlen=800)
    feedback_lock = Lock()
    def receive_joints(msg):
        ts = time.monotonic()
        with feedback_lock:
            for name, pos in zip(msg.name, msg.position):
                if name in joints:
                    joints[name].append((ts, stamp(msg), pos))
            if "right_arm_joint7" in msg.name:
                arm.append((ts, msg))
    image_qos = QoSProfile(depth=4, reliability=ReliabilityPolicy.RELIABLE)
    joint_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
    joint_node = rclpy.create_node(f"{node.get_name()}_capture_joints", context=node.context)
    joint_node.create_subscription(JointState, "/joint_states", receive_joints, joint_qos)
    subs = [node.create_subscription(Image, "/camera/color/image_raw", lambda m: rgb.append((time.monotonic(),m)), image_qos),
            node.create_subscription(Image, "/camera/depth/image_raw", lambda m: depth.append((time.monotonic(),m)), image_qos),
            node.create_subscription(CameraInfo, "/camera/color/camera_info", lambda m: info.append(m), qos)]
    started = time.monotonic()
    deadline = started + 12.
    next_check = started + 3.
    pairs = []
    qualified = []
    rejected_exposures = []
    executor = SingleThreadedExecutor(context=node.context)
    executor.add_node(joint_node)
    feedback_thread = Thread(target=executor.spin, name="head-joint-capture", daemon=True)
    feedback_thread.start()
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.02)
            now = time.monotonic()
            if now < next_check or not (rgb and depth and info):
                continue
            next_check = now + .12
            with feedback_lock:
                arm_latest = arm[-1] if arm else None
                joint_history = {name: tuple(rows) for name, rows in joints.items()}
            if arm_latest is None and not camera_only:
                continue
            ros_now = node.get_clock().now().nanoseconds*1e-9
            pairs = recent_pairs(rgb,depth,info[-1],now,ros_now)
            wanted = 6 if now-started < 9. else 3
            if len(pairs) < wanted or (not camera_only and
                    (now-arm_latest[0] > .4 or abs(ros_now-stamp(arm_latest[1])) > .5)):
                continue
            qualified, rejected_exposures = [], []
            for _, a, b in pairs:
                arrival = now - (ros_now-stamp(a))
                try:
                    mount, head_positions = exposure_pose(chain, joint_history, arrival)
                except ValueError as exc:
                    rejected_exposures.append(str(exc))
                    continue
                qualified.append((a, b, mount, head_positions))
            if len(qualified) >= wanted and 0 <= ros_now-stamp(qualified[-1][0]) <= 1.:
                break
        else:
            raise ValueError(f"live capture timed out after 12 s: RGB buffer={len(rgb)}, "
                             f"depth={len(depth)}, info={len(info)}, joint states={len(arm)}, "
                             f"eligible pairs={len(pairs)}, with continuous head feedback={len(qualified)} "
                             f"(need 3, exposure difference <=20 ms, newest <=1 s); "
                             f"rejected exposures={sorted(set(rejected_exposures))}")
        ci = info[-1]
        if ci.header.frame_id != OPTICAL or ci.distortion_model not in ("plumb_bob", "rational_polynomial"):
            raise ValueError("unexpected colour camera frame or distortion model")
        with feedback_lock:
            arm_history = tuple(arm)
        if not camera_only and (time.monotonic() - arm_history[-1][0] > .4 or
                                abs(node.get_clock().now().nanoseconds*1e-9-stamp(arm_history[-1][1])) > .5):
            raise ValueError("right-arm feedback not current")
        snapshots = []
        for a, b, mount, head_positions in qualified:
            mode="exposure_joint_fk_plus_local_solution"
            sample=dict(rgb=bridge.imgmsg_to_cv2(a, "bgr8"),
                                  depth=bridge.imgmsg_to_cv2(b,"passthrough"),
                                  k=np.reshape(ci.k,(3,3)), d=np.array(ci.d),
                                  T=mount@mount_to_optical, head_positions=head_positions,
                                  rgb_s=stamp(a),depth_s=stamp(b),transform_mode=mode)
            before=[m for _,m in arm_history if stamp(m)<=stamp(a)]
            after=[m for _,m in arm_history if stamp(m)>stamp(a)]
            if before and after:
                left,right=before[-1],after[0]
                span=stamp(right)-stamp(left)
                if 0<span<.12:
                    names=[f"right_arm_joint{j}" for j in range(1,8)]
                    q0,q1=(np.array([m.position[m.name.index(j)] for j in names]) for m in (left,right))
                    sample["self_arm_q"]=q0+(q1-q0)*((stamp(a)-stamp(left))/span)
                    sample["self_arm_bracket_span_rad"]=float(np.max(np.abs(q1-q0)))
            snapshots.append(sample)
        return snapshots, dict(zip(arm_history[-1][1].name,arm_history[-1][1].position)) if arm_history else None
    finally:
        executor.shutdown()
        feedback_thread.join()
        for sub in subs:
            node.destroy_subscription(sub)
        joint_node.destroy_node()


def current_state(node, measured):
    import rclpy
    from moveit_msgs.srv import GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents
    client=node.create_client(GetPlanningScene,"/get_planning_scene")
    try:
        if not client.wait_for_service(timeout_sec=3.):
            raise RuntimeError("MoveIt planning scene not available")
        req=GetPlanningScene.Request()
        req.components.components=PlanningSceneComponents.ROBOT_STATE|PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        fut=client.call_async(req)
        rclpy.spin_until_future_complete(node,fut,timeout_sec=4.)
        if not fut.done():
            raise RuntimeError("planning scene timed out")
        state=fut.result().scene.robot_state
        js=state.joint_state
        if measured is not None:
            for name in (f"{side}_arm_joint{i}" for side in ("right","left") for i in range(1,8)):
                if name not in measured or abs(measured[name]-js.position[js.name.index(name)])>.015:
                    raise ValueError(f"planning scene disagrees with arm feedback: {name}")
        return state
    finally:
        node.destroy_client(client)


def observe_series(samples, result, out, *, snapshot=False, target_uv=None):
    """Choose a repeatable button observation and save the measured RGB-D pair."""
    observations=[]
    for i, s in enumerate(samples):
        try:
            o=observe(s["rgb"],s["depth"],s["k"],s["d"],s["T"],target_uv)
            observations.append((i,o))
            result["observations"].append(dict(frame=i,**o))
        except ValueError as exc:
            result["observations"].append(dict(frame=i,rejected=str(exc)))
    if len(observations)<(1 if snapshot else max(3,len(samples)//2+1)):
        cv2.imwrite(str(out/"last_observation.jpg"),samples[-1]["rgb"])
        raise ValueError("too few independently verified button observations")
    points=np.array([o["point"] for _,o in observations])
    normals=np.array([o["normal"] for _,o in observations])
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    separation=float(np.linalg.norm(points[:,None]-points,axis=-1).max()*1000)
    angular_span=float(np.degrees(np.arccos(np.clip((normals@normals.T).min(),-1,1))))
    result.update(centre_span_mm=separation,normal_span_deg=angular_span)
    if separation>12. or angular_span>15.:
        raise ValueError("target centre or normal varied between frames")
    i=int(np.argmin(np.linalg.norm(points-np.median(points,axis=0),axis=1)))
    index,obs=observations[i]
    result["representative_frame"]=index
    result["button"]=obs
    best=samples[index]
    np.savez_compressed(out/"measurement.npz",**{k:best[k] for k in ("rgb","depth","k","d","T")})
    img=best["rgb"].copy()
    x,y=np.rint(obs["uv"]).astype(int)
    cv2.drawMarker(img,(int(x),int(y)),(0,255,255),cv2.MARKER_CROSS,24,2)
    cv2.imwrite(str(out/"button.jpg"),img)
    return best,obs
