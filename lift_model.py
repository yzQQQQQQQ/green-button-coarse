"""Read the stock lift geometry and instantiate it at a measured height."""
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory


def stock_lift():
    root = Path(get_package_share_directory("em_robot_description"))
    return ET.parse(root/"urdf/em_robot_description.urdf").find("joint[@name='lift_joint']")


def active_snapshot(urdf, lift_m=None):
    """Replace the fixed lift in a local XML copy only."""
    xml = ET.fromstring(urdf)
    fixed = xml.find("joint[@name='lift_joint']")
    real = stock_lift()
    if (fixed is None or fixed.get("type") != "fixed" or real is None
            or real.get("type") != "prismatic"):
        raise ValueError("unexpected manufacturer lift model")
    for field in ("parent", "child", "origin"):
        if fixed.find(field).attrib != real.find(field).attrib:
            raise ValueError(f"MoveIt and full model lift differ at {field}")
    if real.find("parent").get("link") != "base_link":
        raise ValueError("lift parent is not base_link")
    children = {j.find("child").get("link"): j for j in xml.findall("joint")}
    for joint_name in ("right_arm_joint1", "left_arm_joint1"):
        link = xml.find(f"joint[@name='{joint_name}']/parent").get("link")
        while link != real.find("child").get("link"):
            if link == "base_link" or link not in children:
                raise ValueError(f"{joint_name} is outside lift geometry")
            link = children[link].find("parent").get("link")
    axis = np.fromstring(real.find("axis").get("xyz"), sep=" ")
    rpy = np.fromstring(real.find("origin").get("rpy", "0 0 0"), sep=" ")
    if not np.array_equal(axis, [0., 0., 1.]) or not np.array_equal(rpy, [0., 0., 0.]):
        raise ValueError("unsupported lift axis or origin")
    if lift_m is None:
        xml.remove(fixed)
        xml.append(copy.deepcopy(real))
    else:
        limits = real.find("limit")
        if not float(limits.get("lower")) - .0005 <= lift_m <= float(limits.get("upper")) + .0005:
            raise ValueError(f"lift feedback {lift_m:.4f} m outside stock range")
        pose = fixed.find("origin")
        xyz = np.fromstring(pose.get("xyz"), sep=" ") + axis * lift_m
        pose.set("xyz", " ".join(f"{v:.9f}" for v in xyz))
    return ET.tostring(xml, encoding="unicode")


def raised_pose(pose, lift_m):
    result = pose.copy()
    result[2, 3] += lift_m
    return result
