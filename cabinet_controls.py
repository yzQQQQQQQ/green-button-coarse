"""Offline recognizer for the nine controls on the contest XL-21 cabinet."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from cabinet_button_pair import center, locate_pair


def contours(mask):
    return [cv2.boundingRect(c) for c in cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]


def yolo_boxes(detections, labels, min_conf):
    for det in detections:
        if det["label"] in labels and det["conf"] >= min_conf:
            x, y, xx, yy = map(round, det["xyxy"])
            yield (x, y, xx-x, yy-y)


def yellow_selectors(hsv, red, x_b1, y_b1, scale):
    yellow = cv2.inRange(hsv, (12, 70, 70), (40, 255, 255))
    options = {"R1": [], "R2": []}
    for box in contours(yellow):
        x, y, w, h = box
        cx, cy = center(box)
        if not (0.65 < w/h < 1.5 and 0.65*scale < w < 2.8*scale
                and 2.0 < (x_b1-cx)/scale < 5.5):
            continue
        face = red[y+h//5:y+h-h//5, x+w//5:x+w-w//5]
        if cv2.countNonZero(face) < face.size * 0.12:
            continue
        offset = (cy-y_b1)/scale
        if -0.95 < offset < 0.65:
            options["R2"].append(box)
        elif -4 < offset < -1.15:
            options["R1"].append(box)
    return {name: items[0] for name, items in options.items() if len(items) == 1}


def lower_selectors(image, hsv, detections, red_pt, green_pt):
    scale = green_pt[0] - red_pt[0]
    dim = max(3, int(scale*0.08)//2*2+1)
    dark = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 0, 65)
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dim, dim)))
    proposals = list(yolo_boxes(detections, {"rotary_selector_a", "rotary_selector_b"}, 0.20))
    proposals.extend(contours(opened))
    candidates = []
    for box in proposals:
        x, y, w, h = box
        cx, cy = center(box)
        if not (-5.6 < (cx-red_pt[0])/scale < 3.8 and 1.6 < (cy-red_pt[1])/scale < 6.4
                and 0.19*scale < w < scale and 0.19*scale < h < 1.15*scale):
            continue
        face = hsv[y+h//4:y+h-h//4, x+w//4:x+w-w//4]
        if np.mean((face[:,:,1] > 75) & (face[:,:,2] > 65)) > 0.4:
            continue
        if all(np.linalg.norm(center(b)-center(box)) > 0.48*scale for b in candidates):
            candidates.append(box)
    rows = []
    for row in itertools.combinations(sorted(candidates, key=lambda b: center(b)[0]), 4):
        pts = np.array([center(b) for b in row])
        gaps = np.diff(pts[:,0])/scale
        if min(gaps) < 1.15 or max(gaps) > 3.5 or max(gaps)/min(gaps) > 1.85:
            continue
        slope = (pts[-1,1]-pts[0,1])/(pts[-1,0]-pts[0,0])
        residual = abs(pts[:,1] - pts[0,1] - slope*(pts[:,0]-pts[0,0]))
        if abs(slope) <= 0.27 and max(residual) < 0.23*scale:
            rows.append(row)
    if len(rows) != 1:
        return {}
    return dict(zip(("R3","R4","R5","R6"), rows[0]))


def recognize(image, detections):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv,(0,65,35),(12,255,255)) | cv2.inRange(hsv,(165,65,35),(179,255,255))
    pair = locate_pair(image, detections)
    if not pair:
        # A cropped/occluded button row does not invalidate independently
        # visible yellow-backed switches. Require the two to confirm order.
        yellow = cv2.inRange(hsv,(12,70,70),(40,255,255))
        switches = {}
        for name,label in (("R1","rotary_r1"),("R2","rotary_r2")):
            verified = []
            for box in yolo_boxes(detections,{label},0.30):
                x,y,w,h = box
                if (np.mean(yellow[y:y+h,x:x+w] > 0) >= 0.08 and
                        np.mean(red[y:y+h,x:x+w] > 0) >= 0.08):
                    verified.append(box)
            if len(verified) == 1:
                switches[name] = verified[0]
        if len(switches) < 2:
            return {}
        p, q = center(switches["R1"]), center(switches["R2"])
        gap = q[1]-p[1]
        if gap <= 0 or abs(p[0]-q[0]) > 0.45*gap:
            return {}
        stops = []
        for box in yolo_boxes(detections,{"emergency_stop_e1"},0.40):
            x,y,w,h = box
            cx,cy = center(box)
            if 1.5*gap < cx-q[0] < 5*gap and p[1]-0.4*gap < cy < q[1]:
                if np.mean(red[y:y+h,x:x+w] > 0) > 0.12:
                    stops.append(box)
        if len(stops) == 1:
            switches["E1"] = stops[0]
        return switches
    out = {k: pair[k] for k in ("B1","B2")}
    a, b = center(out["B1"]), center(out["B2"])
    scale = b[0]-a[0]
    out.update(yellow_selectors(hsv, red, *a, scale))
    emergency = []
    for box in yolo_boxes(detections, {"emergency_stop_e1"}, 0.25):
        x,y,w,h = box
        cx,cy = center(box)
        if 1.6 < (cx-b[0])/scale < 5.5 and -3 < (cy-b[1])/scale < -0.35:
            if np.mean(red[y:y+h,x:x+w] > 0) > 0.12:
                emergency.append(box)
    if len(emergency) == 1:
        out["E1"] = emergency[0]
    out.update(lower_selectors(image, hsv, detections, a, b))
    return out


def annotate(image, controls):
    out = image.copy()
    for name,(x,y,w,h) in controls.items():
        color = (0,195,255) if name.startswith("R") else (255,180,15)
        cv2.rectangle(out,(x,y),(x+w-1,y+h-1),color,2)
        cv2.putText(out,name,(x,max(18,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.68,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(out,name,(x,max(18,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.68,color,2,cv2.LINE_AA)
    return out


if __name__ == "__main__":
    from ultralytics import YOLO
    cli = argparse.ArgumentParser()
    cli.add_argument("image",type=Path)
    cli.add_argument("--weights",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    frame = cv2.imdecode(np.fromfile(args.image,dtype=np.uint8),1)
    if frame is None:
        cli.error("Cannot decode input")
    r = YOLO(str(args.weights)).predict(frame,imgsz=960,conf=.16,device="cpu",verbose=False)[0]
    dets = [dict(label=r.names[int(v.cls.item())], xyxy=v.xyxy[0].tolist(), conf=v.conf.item()) for v in r.boxes]
    found = recognize(frame,dets)
    cv2.imencode(args.output.suffix,annotate(frame,found))[1].tofile(args.output)
    print(json.dumps(found))
