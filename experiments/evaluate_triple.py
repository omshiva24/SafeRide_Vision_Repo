"""Test the triple-riding rule. Result: it misses almost every case, so it is not in the score.

    python3 experiments/evaluate_triple.py --triples datasets/three_person --others datasets/bikers

--triples: "3-person detection on 2-wheeler v11" (valid + test images, all with 3+ people on a bike)
--others:  "bikers with and without helmet v1" (valid + test images). We looked at every picture
           flagged by the old or new rule; none showed 3 people riding one bike.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from saferide.detector import analyse_frame, load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--triples", required=True)
ap.add_argument("--others", required=True)
args = ap.parse_args()
model = load_model("yolov8n.pt")
for name, folder in (("pictures with 3+ riders", args.triples), ("other pictures", args.others)):
    files = [p for s in ("valid", "test") for p in sorted((Path(folder) / s / "images").glob("*.jpg"))]
    flagged = sum(bool(analyse_frame(cv2.imread(str(p)), model, None)["possible_triple_riding"]) for p in files)
    print(f"{name}: flagged {flagged} of {len(files)}")
