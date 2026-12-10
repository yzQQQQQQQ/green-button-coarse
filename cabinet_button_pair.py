"""Offline B1/B2 verification for the contest panel, using original BGR pixels."""
import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np


def components(mask, round_face):
    height, width = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < max(6, min(height, width) * 0.008):
            continue
        if max(w, h) > min(height, width) * 0.17:
            continue
        area = cv2.contourArea(contour)
        if area < w * h * (0.53 if round_face else 0.68):
            continue
        if round_face:
            if not 0.53 <= w / h <= 1.55:
                continue
            perimeter = cv2.arcLength(contour, True)
            if 4 * np.pi * area < 0.52 * perimeter**2:
                continue
        elif not 0.40 <= w / h <= 1.05:
            continue
        yield (x, y, w, h)


def center(box):
    x, y, w, h = box
    return np.array((x + (w - 1) / 2, y + (h - 1) / 2))


def has_button_box(point, detections):
    for obj in detections:
        x1, y1, x2, y2 = obj["xyxy"]
        if obj["label"] in ("pushbutton_b1_red", "pushbutton_b2_green"):
            if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
                return True
    return False


def has_r2_anchor(red, green, detections):
    delta = green - red
    for obj in detections:
        if obj["label"] != "rotary_r2":
            continue
        x1, y1, x2, y2 = obj["xyxy"]
        anchor = np.array(((x1 + x2) / 2, (y1 + y2) / 2))
        gap = (red[0] - anchor[0]) / delta[0]
        if 1.7 <= gap <= 6 and abs(red[1] - gap * delta[1] - anchor[1]) < (y2 - y1) * 0.65:
            return True
    return False


def has_rockers(red, green, face_height, rockers):
    # Two distinct dark switches continue the same row to the right of B2.
    dx, dy = green - red
    positions = []
    for box in rockers:
        pos = center(box)
        t = (pos[0] - green[0]) / dx
        if 0.40 <= t <= 3.0 and 0.65 <= box[3] / face_height <= 2.8:
            if abs(pos[1] - green[1] - t * dy) <= 0.55 * face_height:
                positions.append(t)
    return any(0.45 <= b - a <= 1.6 for a, b in itertools.combinations(sorted(positions), 2))


def locate_pair(image, detections):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 70, 36), (12, 255, 255)) | cv2.inRange(hsv, (165, 70, 36), (179, 255, 255))
    green = cv2.inRange(hsv, (39, 60, 32), (93, 255, 255))
    dark = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 0, 62)
    rockers = list(components(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), False))
    pairs = []
    for r, g in itertools.product(components(red, True), components(green, True)):
        a, b = center(r), center(g)
        dx, dy = b - a
        if not (0.6 <= r[3] / g[3] <= 1.7 and 0.55 <= r[2] / g[2] <= 1.8):
            continue
        if not (1.3 <= dx / ((r[2] + g[2]) / 2) <= 4.4 and abs(dy) <= 0.45 * dx):
            continue
        evidence = []
        if has_rockers(a, b, (r[3] + g[3]) / 2, rockers):
            evidence.append("two_rockers")
        if has_r2_anchor(a, b, detections) and (has_button_box(a, detections) or has_button_box(b, detections)):
            evidence.append("yolo_r2_and_button")
        if evidence:
            pairs.append({"B1": r, "B2": g, "row_evidence": evidence})
    return pairs[0] if len(pairs) == 1 else None


def draw_pair(image, pair):
    out = image.copy()
    if pair:
        for key, color in (("B1", (30, 40, 245)), ("B2", (30, 210, 50))):
            x, y, w, h = pair[key]
            cv2.rectangle(out, (x-2, y-2), (x+w+1, y+h+1), color, 3)
            cv2.putText(out, key, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error("Cannot decode input image")
    result = YOLO(str(args.weights)).predict(frame, imgsz=args.imgsz, conf=0.25, device="cpu", verbose=False)[0]
    boxes = [{"label": result.names[int(b.cls.item())], "xyxy": b.xyxy[0].tolist()} for b in result.boxes]
    pair = locate_pair(frame, boxes)
    cv2.imencode(args.output.suffix, draw_pair(frame, pair))[1].tofile(args.output)
    print(pair if pair else "No unique verified B1/B2 pair")
