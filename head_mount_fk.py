"""Head kinematics from the loaded URDF and exposure-bracketing motor feedback."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from button_preapproach_plan import origin

ACTIVE = ("lift_joint", "pan_tilt_1_joint", "pan_tilt_2_joint", "pan_tilt_3_joint")


def mount_chain(urdf):
    joints = {j.find("child").get("link"):j for j in ET.fromstring(urdf).findall("joint")}
    chain, names = [], []
    link = "pan_tilt_cam_link"
    while link != "base_link":
        j = joints[link]
        name, kind = j.get("name"), j.get("type")
        if name in ACTIVE or kind != "fixed":
            if name not in ACTIVE or j.find("mimic") is not None:
                raise ValueError(f"unrecognized head chain joint {name}")
            if name == "lift_joint" and kind == "fixed":
                axis = None
            else:
                expected = "prismatic" if name == "lift_joint" else "revolute"
                if kind != expected:
                    raise ValueError(f"unexpected {name} type {kind}")
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1.):
                    raise ValueError(f"invalid {name} axis")
            names.append(name)
        else:
            axis = None
        chain.append((name, kind, origin(j.find("origin")), axis))
        link = j.find("parent").get("link")
    if tuple(names[::-1]) != ACTIVE:
        raise ValueError("unexpected base-to-head chain")
    return chain[::-1]


def mount_pose(chain, positions):
    t = np.eye(4)
    for name, kind, fixed, axis in chain:
        t = t @ fixed
        if name == "lift_joint" and kind == "fixed":
            if not abs(positions[name]) <= .002:
                raise ValueError("measured lift outside fixed MoveIt model reference (2 mm)")
        elif kind == "prismatic":
            t[:3,3] += t[:3,:3] @ (axis*positions[name])
        elif kind == "revolute":
            t[:3,:3] = t[:3,:3] @ Rotation.from_rotvec(axis*positions[name]).as_matrix()
    return t


def exposure_pose(chain, history, arrival):
    readings, clocks = {}, []
    for name in ACTIVE:
        rows = np.array([r for r in history[name] if abs(r[0]-arrival)<.30])
        if (len(rows)<3 or not np.isfinite(rows).all() or rows[0,0]>arrival-.12 or rows[-1,0]<arrival+.12
                or np.max(np.diff(rows[:,0]))>.16 or np.any(np.diff(rows[:,1])<=0)):
            raise ValueError(f"no continuous head feedback around exposure: {name}")
        clocks.append(np.interp(arrival,rows[:,0],rows[:,1]))
        readings[name] = rows
    if np.ptp(clocks)>.08:
        raise ValueError("head and lift feedback clocks disagree")
    stamp = float(np.median(clocks))
    def at(ts):
        q = {}
        for name,rows in readings.items():
            if not rows[0,1] <= ts <= rows[-1,1]:
                raise ValueError(f"exposure not bracketed in motor clock: {name}")
            q[name] = float(np.interp(ts,rows[:,1],rows[:,2]))
        return q
    q = at(stamp)
    pose = mount_pose(chain, q)
    # Include intermediate samples to detect an excursion that returns to its start.
    times = {stamp-.12,stamp+.12}
    for rows in readings.values():
        times.update(ts for ts in rows[:,1] if abs(ts-stamp)<.12)
    for ts in times:
        alt = mount_pose(chain,at(ts))
        if (np.linalg.norm(alt[:3,3]-pose[:3,3])>.002 or
                Rotation.from_matrix(pose[:3,:3].T @ alt[:3,:3]).magnitude()>np.radians(.5)):
            raise ValueError("head moved during exposure-time uncertainty window")
    return pose,q
