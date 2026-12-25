"""Make the clips used in the demo video from the AI City Challenge v2 Roboflow export.

    python3 make_demo_clip.py --dataset datasets/ai_city

The dataset holds separate frames, so each frame is shown for 0.5 seconds.
"""

import argparse
from pathlib import Path

import cv2

CLIPS = {"junction": 26, "riders": 5, "fog": 21}
FPS = 10


def frames(dataset, video):
    files = [p for s in ("train", "valid", "test") for p in (Path(dataset) / s / "images").glob(f"{video:03d}_*.jpg")]
    return sorted(files, key=lambda p: int(p.name.split("_")[1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    out = Path("demo")
    out.mkdir(exist_ok=True)
    for name, video in CLIPS.items():
        files = frames(args.dataset, video)
        if not files:
            raise SystemExit(f"No frames of video {video} found in {args.dataset}")
        first = cv2.imread(str(files[0]))
        writer = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (first.shape[1], first.shape[0]))
        for f in files:
            img = cv2.imread(str(f))
            for _ in range(FPS // 2):
                writer.write(img)
        writer.release()
        print(f"demo/{name}.mp4: {len(files)} frames")
        if name == "fog":
            cv2.imwrite(str(out / "blur.png"), cv2.GaussianBlur(first, (0, 0), 14))
