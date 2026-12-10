"""Head RGB-D observation of the unique green cap on the demo stand."""

import cv2
import numpy as np


def _faces(mask):
    # A cap may touch the same-coloured can in the colour mask. Use a local
    # inscribed disk and test its boundary independently of the entire contour.
    short = min(mask.shape)
    radius_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    half = max(3, round(short * 0.005))
    kernel = np.ones((2 * half + 1, 2 * half + 1), np.uint8)
    peaks = ((radius_map == cv2.dilate(radius_map, kernel)) &
             (radius_map >= max(3.5, short * 0.005)) &
             (radius_map <= short * 0.10)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(peaks)
    angles = np.arange(32) * (2 * np.pi / 32)
    radii = np.linspace(0.50, 2.20, 18)[:, None]
    dx = radii * np.cos(angles)
    dy = radii * np.sin(angles)
    result = []
    for i in range(1, count):
        left, top, width, height = stats[i, :4]
        ys, xs = np.nonzero(labels[top:top+height, left:left+width] == i)
        # Select a member of the maximum plateau, including concave plateaux.
        mid = np.argmin((xs - xs.mean())**2 + (ys - ys.mean())**2)
        x, y = int(left + xs[mid]), int(top + ys[mid])
        radius = float(radius_map[y, x])
        xx, yy = np.rint(x + radius * dx).astype(int), np.rint(y + radius * dy).astype(int)
        if xx.min() < 0 or yy.min() < 0 or xx.max() >= mask.shape[1] or yy.max() >= mask.shape[0]:
            continue
        occupied = mask[yy, xx] != 0
        stop = np.argmax(np.vstack((~occupied, np.ones(32, bool))), axis=0)
        edges = 0.5 + 0.10 * stop
        if occupied[:7].mean() < 0.86 or occupied[-4:].mean() > 0.47:
            continue
        if np.median(edges) > 1.60 or np.percentile(edges, 80) > 1.85:
            continue
        result.append((x, y, radius))
    return result


def _rays(uv, k, d):
    undistorted = cv2.undistortPoints(np.ascontiguousarray(uv, dtype=float).reshape(-1, 1, 2), k, d)
    return np.column_stack((undistorted.reshape(-1, 2), np.ones(len(uv))))


def _geometry(b, green_mask, depth, k, d, transform):
    x, y, radius = b
    pad = int(np.ceil(1.5 * radius))
    xx, yy = np.meshgrid(np.arange(x-pad, x+pad+1), np.arange(y-pad, y+pad+1))
    face = ((xx - x)**2 + (yy - y)**2 <= (1.48 * radius)**2) & (green_mask[yy, xx] != 0)
    support = cv2.erode(face.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    if support.sum() < 22:
        raise ValueError("green_face_too_small")
    u, v = xx[support], yy[support]
    z = depth[v, u].astype(float) * 0.001
    good = np.isfinite(z) & (z > 0.15) & (z < 2.0)
    if good.sum() < 22 or good.sum() < 0.78 * len(z):
        raise ValueError("green_face_insufficient_valid_depth")
    centre_uv = [float(u.mean()), float(v.mean())]
    u, v, z = u[good], v[good], z[good]
    depth_m = float(np.median(z))
    radius_m = radius * depth_m / np.sqrt(k[0, 0] * k[1, 1])
    if not 0.004 <= radius_m <= 0.035:
        raise ValueError("implausible_cap_size")
    cloud = _rays(np.column_stack((u, v)), k, d) * z[:, None]
    inlier = abs(z - depth_m) <= 0.012
    for _ in range(3):
        if inlier.sum() < max(22, .78 * len(z)):
            raise ValueError("mixed_or_occluded_cap_depth")
        pts = cloud[inlier]
        mid = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - mid, full_matrices=False)
        inlier = abs((cloud - mid) @ vt[-1]) <= .003
    if inlier.sum() < max(22, .78 * len(z)):
        raise ValueError("inadequate_plane_support")
    pts = cloud[inlier]
    mid = pts.mean(axis=0)
    _, s, vt = np.linalg.svd(pts - mid, full_matrices=False)
    normal = vt[-1]
    if s[1] / np.sqrt(len(pts)) < 0.0016 or s[-1] > 0.45 * s[1]:
        raise ValueError("poorly_conditioned_cap_plane")
    if normal @ mid > 0:
        normal = -normal
    ray = _rays([centre_uv], k, d)[0]
    if -(normal @ ray) / np.linalg.norm(ray) < .45:
        raise ValueError("grazing_cap_plane")
    centre_camera = ray * ((normal @ mid) / (normal @ ray))
    if np.linalg.norm(centre_camera - mid) > 0.006:
        raise ValueError("face_centre_outside_depth_support")
    point = transform[:3, :3] @ centre_camera + transform[:3, 3]
    n = transform[:3, :3] @ normal
    return {"point": point.tolist(), "normal": n.tolist(), "uv": centre_uv,
            "depth_m": depth_m, "support_pixels": len(pts),
            "support_fraction": float(len(pts) / support.sum()),
            "rms_mm": float(np.sqrt(np.mean(((pts - mid) @ normal)**2)) * 1000),
            "inscribed_radius_px": radius}


def observe(bgr, depth_mm, K, D, T_base_camera, target_uv=None):
    """Return the cap centre (base frame, metres) and a unit normal facing the camera.

    Expects registered, millimetre depth in colour optical geometry and OpenCV
    pinhole distortion coefficients. Ambiguity or insufficient data raises ValueError.
    """
    bgr, depth = np.asarray(bgr), np.asarray(depth_mm)
    k = np.asarray(K, dtype=float).reshape(3, 3)
    d = None if D is None else np.asarray(D, dtype=float).ravel()
    transform = np.asarray(T_base_camera, dtype=float).reshape(4, 4)
    rot = transform[:3, :3]
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or depth.shape != bgr.shape[:2]:
        raise ValueError("unaligned_bgr_and_depth")
    if not np.all(np.isfinite(k)) or min(k[0, 0], k[1, 1]) <= 0 or (d is not None and (d.size not in (0,4,5,8,12,14) or not np.all(np.isfinite(d)))):
        raise ValueError("invalid_camera_intrinsics")
    if not (np.all(np.isfinite(transform)) and np.allclose(transform[3], [0,0,0,1]) and
            np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) and abs(np.linalg.det(rot)-1) < 1e-4):
        raise ValueError("invalid_optical_to_base_transform")
    low_green, high_green = (39, 55, 30), (90, 255, 255)
    mask = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), low_green, high_green)
    candidates = _faces(mask)
    if target_uv is not None:
        candidates = [c for c in candidates if np.linalg.norm(np.asarray(c[:2])-target_uv) <= 24]
    if not candidates:
        # Stabilize thin colour-mask edges on the 640x480 head image.
        # Keep the original pixels for the depth-plane and support checks below.
        filtered = cv2.medianBlur(bgr, 3)
        candidates = _faces(cv2.inRange(cv2.cvtColor(filtered, cv2.COLOR_BGR2HSV),
                                       low_green, high_green))
        if target_uv is not None:
            candidates = [c for c in candidates if np.linalg.norm(np.asarray(c[:2])-target_uv) <= 24]
    good, errors = [], []
    for green in candidates:
        try:
            observed = _geometry(green, mask, depth, k, d, transform)
            good.append(observed)
        except ValueError as exc:
            errors.append(str(exc))
    if len(good) != 1:
        raise ValueError(f"verified_green_faces={len(good)}, candidates={len(candidates)}, rejected={errors[:10]}")
    good[0]["green_candidates"] = len(candidates)
    return good[0]
