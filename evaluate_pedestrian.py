"""Measure the "pedestrian on road" rule on one fixed junction (Bandung, Indonesia).

    python3 evaluate_pedestrian.py --dataset datasets/cctv

--dataset is the unzipped "Riders without Helmet (CCTV) v2" YOLOv8 export.
The dataset has no "pedestrian" label, so the true pedestrians are worked out from it:
a Person box standing in the road area, at least 1.3 times taller than wide, with no more
than 25% of it covered by a Motorcycle box. A detection is correct at IoU >= 0.40.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from saferide.detector import analyse_frame, load_model

ZONE = [[0, 0.46], [1, 0.46], [1, 1], [0, 1]]


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def iou(a, b):
    i = intersection(a, b)
    return i / (area(a) + area(b) - i)


def read_boxes(label, w, h, mirrored):
    people, bikes = [], []
    for line in label.read_text().splitlines():
        v = [float(x) for x in line.split()]
        if len(v) < 5:
            continue
        if len(v) > 5:  # polygon label
            x1, y1, x2, y2 = min(v[1::2]), min(v[2::2]), max(v[1::2]), max(v[2::2])
        else:
            x1, y1, x2, y2 = v[1] - v[3] / 2, v[2] - v[4] / 2, v[1] + v[3] / 2, v[2] + v[4] / 2
        if mirrored:
            x1, x2 = 1 - x2, 1 - x1
        box = [x1 * w, y1 * h, x2 * w, y2 * h]
        if int(v[0]) == 1:
            people.append(box)
        elif int(v[0]) == 0:
            bikes.append(box)
    return people, bikes


def load_frames(dataset):
    """One unmirrored copy of each wide frame (the export holds mirrored copies)."""
    ref, best = None, {}
    for p in sorted(q for s in ("train", "valid", "test") for q in (Path(dataset) / s / "images").glob("*frame*.jpg")):
        top = cv2.resize(cv2.imread(str(p), 0), (160, 160))[:55].astype(float)
        if ref is None:
            ref = top
        d = np.corrcoef(ref.ravel(), top.ravel())[0, 1] - np.corrcoef(ref.ravel(), top[:, ::-1].ravel())[0, 1]
        key = p.name.split("_jpg")[0]
        if key not in best or (d, str(p)) > best[key][:2]:
            best[key] = (d, str(p), p)
    for key, (d, _, p) in sorted(best.items()):
        img, mirrored = cv2.imread(str(p)), d < 0
        if mirrored:
            img = img[:, ::-1].copy()
        h, w = img.shape[:2]
        people, bikes = read_boxes(Path(str(p.with_suffix(".txt")).replace("images", "labels")), w, h, mirrored)
        poly = np.array([[x * w, y * h] for x, y in ZONE], np.float32)
        truth = [b for b in people
                 if cv2.pointPolygonTest(poly, ((b[0] + b[2]) / 2, b[3]), False) >= 0
                 and (b[3] - b[1]) / (b[2] - b[0]) >= 1.3
                 and all(intersection(b, m) / area(b) <= 0.25 for m in bikes)]
        yield key, img, truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    model = load_model("yolov8n.pt")
    rider = load_model(Path(__file__).parent / "models" / "aicity_person_best.pt")
    n = total = tp = fp = 0
    for _, img, truth in load_frames(args.dataset):
        n, total, used = n + 1, total + len(truth), set()
        for d in analyse_frame(img, model, rider, ZONE)["pedestrians_on_road"]:
            hits = [(iou(d["bbox"], t), i) for i, t in enumerate(truth) if i not in used]
            if hits and max(hits)[0] >= 0.40:
                used.add(max(hits)[1])
                tp += 1
            else:
                fp += 1
    print(f"frames={n} true pedestrians={total} found={tp} wrong alerts={fp} missed={total - tp}")
    print(f"precision={tp / max(1, tp + fp):.2f} recall={tp / max(1, total):.2f}")
