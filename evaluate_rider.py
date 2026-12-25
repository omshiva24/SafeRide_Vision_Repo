"""Repeat the rider-model result on the held-out videos.

    python3 evaluate_rider.py --dataset datasets/ai_city        (test split)
    python3 evaluate_rider.py --dataset datasets/ai_city --split val

--dataset is the unzipped "AI city Challenge v2" YOLOv8 export from Roboflow.
Split rule: sort the video numbers, then use position % 5
(0, 1, 2 = train, 3 = validation, 4 = test). No video is in two splits.
"""

import argparse
from pathlib import Path

GROUPS = {"train": (0, 1, 2), "val": (3,), "test": (4,)}


def video_number(path):
    return int(path.name.split("_")[0])


def split_by_video(dataset):
    images = sorted(p for s in ("train", "valid", "test") for p in (Path(dataset) / s / "images").glob("*.jpg"))
    if not images:
        raise SystemExit(f"No images found in {dataset}/train|valid|test/images")
    place = {v: i % 5 for i, v in enumerate(sorted({video_number(p) for p in images}))}
    return {name: [p.resolve() for p in images if place[video_number(p)] in g] for name, g in GROUPS.items()}


def write_split(dataset, out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    parts = split_by_video(dataset)
    for name, files in parts.items():
        (out / f"{name}.txt").write_text("\n".join(map(str, files)))
        print(f"{name}: {len(files)} images, {len({video_number(p) for p in files})} videos")
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: person\n")
    return yaml


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--weights", default=str(Path(__file__).parent / "models" / "aicity_person_best.pt"))
    ap.add_argument("--split", choices=["val", "test"], default="test")
    args = ap.parse_args()
    from ultralytics import YOLO
    data = write_split(args.dataset, "results/video_split")
    r = YOLO(args.weights).val(data=str(data), split=args.split, imgsz=640, batch=8, workers=2, plots=False)
    print(f"{args.split}: precision={r.box.mp:.3f} recall={r.box.mr:.3f} mAP50={r.box.map50:.3f} mAP50-95={r.box.map:.3f}")
