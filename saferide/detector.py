"""Finds riders and pedestrians in one frame.

Two models run on every frame:
  * yolov8n.pt (pretrained on COCO): person, bicycle, motorcycle.
  * models/aicity_person_best.pt (our fine-tuned model): one box around a rider
    together with the two-wheeler. Its class is called "person" in the dataset
    export, so its boxes are never counted as pedestrians.

A pedestrian is counted "on the road" only when the user has marked the road area.
"""

import cv2
import numpy as np

from .quality import check_quality

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False


HINT_CONF = 0.10


def load_model(weights):
    if not HAS_YOLO:
        raise SystemExit("ultralytics is not installed. Run: pip install -r requirements.txt")
    return YOLO(str(weights))


def _boxes(model, img, conf, imgsz):
    out = []
    for r in model.predict(img, conf=conf, imgsz=imgsz, verbose=False):
        for b in r.boxes:
            out.append({
                "name": str(r.names[int(b.cls[0])]).lower(),
                "confidence": round(float(b.conf[0]), 3),
                "bbox": [int(v) for v in b.xyxy[0].tolist()],
            })
    return out


def match_riders(persons, bikes):
    """Give each person to at most one bike. Returns {person index: bike index}.

    The feet must be level with the bike, and the person must overlap it sideways.
    This stops a rider on the vehicle behind from being counted on this one.
    """
    match = {}
    for pi, p in enumerate(persons):
        px1, py1, px2, py2 = p["bbox"]
        cx, ph, pw = (px1 + px2) / 2, py2 - py1, max(1, px2 - px1)
        best = None
        for bi, b in enumerate(bikes):
            x1, y1, x2, y2 = b["bbox"]
            w, h = max(1, x2 - x1), max(1, y2 - y1)
            overlap = max(0, min(px2, x2) - max(px1, x1)) / pw
            fits = (
                x1 - 0.15 * w <= cx <= x2 + 0.15 * w
                and y1 + 0.40 * h <= py2 <= y2 + 0.20 * h
                and py1 <= y1 + 0.35 * h
                and 0.45 * h <= ph <= 2.6 * h
                and overlap >= 0.40
            )
            if not fits:
                continue
            score = overlap - 0.3 * abs(cx - (x1 + x2) / 2) / w - 0.3 * abs(py2 - y2) / h
            if best is None or score > best[0]:
                best = (score, bi)
        if best is not None:
            match[pi] = best[1]
    return match


def _centre_inside(inner, outer):
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] - 0.1 * (outer[3] - outer[1]) <= cy <= outer[3]


def analyse_frame(img, model, rider_model, road_zone=None, conf=0.35, imgsz=640):
    h, w = img.shape[:2]
    # Weak bike and rider boxes (0.10 to conf) are never shown or counted. They are used
    # only to avoid calling someone on a bike a pedestrian.
    found = _boxes(model, img, HINT_CONF, imgsz)
    persons = [d for d in found if d["name"] == "person" and d["confidence"] >= conf]
    all_bikes = [d for d in found if d["name"] in ("motorcycle", "bicycle")]
    motorcycles = [d for d in found if d["name"] == "motorcycle" and d["confidence"] >= conf]
    # The rider model was trained and tested at 640, so it always runs at 640.
    all_riders = _boxes(rider_model, img, HINT_CONF, 640) if rider_model is not None else []
    riders = [r for r in all_riders if r["confidence"] >= conf]

    on_bike = match_riders(persons, all_bikes)
    pedestrians = [
        p for i, p in enumerate(persons)
        if i not in on_bike and not any(_centre_inside(p["bbox"], r["bbox"]) for r in all_riders)
    ]
    match = match_riders(persons, motorcycles)

    on_road = []
    if road_zone:
        poly = np.array([[x * w, y * h] for x, y in road_zone], dtype=np.float32)
        for p in pedestrians:
            x1, _, x2, y2 = p["bbox"]
            if cv2.pointPolygonTest(poly, ((x1 + x2) / 2.0, float(y2)), False) >= 0:
                on_road.append(p)

    triple = [
        dict(m, people=sum(1 for b in match.values() if b == i))
        for i, m in enumerate(motorcycles)
        if sum(1 for b in match.values() if b == i) >= 3
    ]

    return {
        "quality": check_quality(img),
        "riders": riders,
        "motorcycles": motorcycles,
        "pedestrians": pedestrians,
        "pedestrians_on_road": on_road,
        "possible_triple_riding": triple,
    }


def draw(img, res, road_zone=None, show_triple=False):
    out = img.copy()
    h, w = out.shape[:2]
    t = max(1, round(w / 640))
    fs = max(0.5, w / 1600)

    def box(d, label, colour):
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, t)
        cv2.putText(out, label, (x1, max(int(60 * fs) + 14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, colour, t, cv2.LINE_AA)

    if road_zone:
        poly = np.array([[int(x * w), int(y * h)] for x, y in road_zone], dtype=np.int32)
        cv2.polylines(out, [poly], True, (255, 200, 0), t)
    for r in res["riders"]:
        box(r, f"rider {r['confidence']:.2f}", (255, 90, 40))
    on_road = [p["bbox"] for p in res["pedestrians_on_road"]]
    for p in res["pedestrians"]:
        if p["bbox"] in on_road:
            box(p, f"ON ROAD {p['confidence']:.2f}", (0, 60, 240))
        else:
            box(p, f"person {p['confidence']:.2f}", (60, 180, 60))
    if show_triple:
        for m in res["possible_triple_riding"]:
            box(m, f"check: {m['people']} people?", (200, 0, 200))

    bar = int(60 * fs)
    cv2.rectangle(out, (0, 0), (w, bar), (35, 25, 15), -1)
    q = res["quality"]
    text = (f"Riders {len(res['riders'])} | Pedestrians on road "
            f"{len(on_road) if road_zone else 'zone not set'} | Image: {q['status']}")
    cv2.putText(out, text, (8, int(bar * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)
    return out
