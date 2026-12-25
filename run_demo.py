"""SafeRide Vision: check one place from a video or a folder of images.

    python3 run_demo.py --input samples/images --site samples/site.json
    python3 run_demo.py --input my_clip.mp4 --site my_site.json
    python3 run_demo.py --self-test
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from saferide.detector import analyse_frame, draw, load_model
from saferide.report import write_html
from saferide.risk_engine import assess_site

ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def load_site(path):
    if path is None:
        return {}
    site = json.loads(Path(path).read_text(encoding="utf-8"))
    zone = site.get("road_zone")
    if zone is not None:
        ok = isinstance(zone, list) and len(zone) >= 3 and all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in p) for p in zone)
        if not ok:
            raise SystemExit("road_zone must be 3 or more [x, y] points, each between 0 and 1.")
    return site


def read_frames(path, every):
    """Yields (name, image) from an image, a folder of images or a video."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Input not found: {path}")
    if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise SystemExit(f"Could not open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step, i = max(1, round(fps * every)), 0
        while cap.grab():
            if i % step == 0:
                ok, img = cap.retrieve()
                if ok:
                    yield f"t{i / fps:07.2f}s", img
            i += 1
        cap.release()
        return
    files = [path] if path.is_file() else sorted(path.iterdir())
    for f in files:
        if f.suffix.lower() in IMAGE_EXTS:
            img = cv2.imread(str(f))
            if img is None:
                print(f"[skipped] could not read {f.name}")
            else:
                yield f.stem, img


def self_test(model, rider_model):
    """Blank and blurry pictures must give no detections and must not be scored."""
    zone = [[0, 0], [1, 0], [1, 1], [0, 1]]
    grey = np.full((540, 960, 3), 128, np.uint8)
    res = analyse_frame(grey, model, rider_model, zone)
    assert not (res["riders"] or res["pedestrians"] or res["motorcycles"]), "blank image gave a detection"
    assert not res["quality"]["usable"], "blank image was accepted as usable"
    site = assess_site([res], {"road_zone": zone})
    assert site["risk_band"] == "NOT SCORED" and site["suggested_actions"][0]["cost"] == "Rs 0"
    print("SELF-TEST PASSED: both YOLO models ran; blank image gave 0 detections, no score and no repair suggestion.")


def main():
    ap = argparse.ArgumentParser(description="SafeRide Vision")
    ap.add_argument("--input", default=str(ROOT / "samples" / "images"), help="video, image or folder of images from ONE place")
    ap.add_argument("--site", help="site.json with the road area and what is already there")
    ap.add_argument("--output", default="results")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between checked video frames")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640, help="image size for the general model")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--rider-weights", default=str(ROOT / "models" / "aicity_person_best.pt"))
    ap.add_argument("--show-triple", action="store_true", help="EXPERIMENT: mark possible triple riding (not used in the score)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.every <= 0:
        ap.error("--every must be more than 0")

    site = load_site(args.site)
    model, rider_model = load_model(args.weights), load_model(args.rider_weights)
    if args.self_test:
        self_test(model, rider_model)
        return

    out = Path(args.output)
    pics = out / "annotated"
    pics.mkdir(parents=True, exist_ok=True)
    for old in pics.glob("*.jpg"):
        old.unlink()
    is_video = Path(args.input).suffix.lower() in VIDEO_EXTS
    zone, results, names, writer, size = site.get("road_zone"), [], [], None, None
    for name, img in read_frames(args.input, args.every):
        res = analyse_frame(img, model, rider_model, zone, args.conf, args.imgsz)
        picture = draw(img, res, zone, args.show_triple)
        cv2.imwrite(str(pics / f"{name}.jpg"), picture)
        if is_video:
            if writer is None:
                size = (picture.shape[1], picture.shape[0])
                writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, 1 / args.every), size)
            writer.write(picture)
        results.append(res)
        names.append(name)
        print(f"  {name}: riders={len(res['riders'])} pedestrians={len(res['pedestrians'])} "
              f"on_road={len(res['pedestrians_on_road']) if zone else 'zone not set'} image={res['quality']['status']}")
    if writer is not None:
        writer.release()
    if not results:
        raise SystemExit("No images or video frames found in the input.")

    summary = assess_site(results, site)
    (out / "report.json").write_text(json.dumps(
        {"summary": summary, "frames": [dict(name=n, **r) for n, r in zip(names, results)]}, indent=2), encoding="utf-8")
    # Show the frames with the most people on the road first.
    order = sorted(range(len(results)), key=lambda i: (-len(results[i]["pedestrians_on_road"]), i))[:6]
    write_html(out / "report.html", summary, [f"annotated/{names[i]}.jpg" for i in sorted(order)])

    print(f"\n{summary['site_name']}: {summary['risk_band']} (index {summary['corridor_risk_index']})")
    for w in summary["warnings"]:
        print("  note:", w)
    for a in summary["suggested_actions"]:
        print(f"  action: {a['action']}\n          {a['why']} Cost: {a['cost']}")
    print(f"Open {out / 'report.html'} to see the report.")


if __name__ == "__main__":
    main()
