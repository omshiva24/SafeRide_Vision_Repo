"""Reproduce the offline OpenCV diagnostic baselines on Riders without Helmet (CCTV) v2.

Usage:
    python3 experiments/evaluate_cctv_baseline.py --dataset "Riders without Helmet -CCTV-.v2i.yolov8.zip"

Dataset download (CC BY 4.0):
    https://universe.roboflow.com/bismillah-ta-kq8wo/riders-without-helmet-cctv/dataset/2
    Export format: YOLOv8 (zip)

Outputs honest diagnostic metrics:
  1. Full-frame OpenCV HOG person detection vs. ground-truth `Person` boxes (class_id=1).
  2. Head-crop OpenCV HOG + HSV Logistic Regression vs. majority-class baseline (always WithoutHelmet).
"""
import argparse, os, tempfile, zipfile, cv2, numpy as np


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def resolve_dataset_dir(path):
    if os.path.isdir(path):
        return path
    tmp = tempfile.mkdtemp(prefix="saferide_cctv_")
    with zipfile.ZipFile(path) as zf:
        zf.extractall(tmp)
    return tmp


def eval_hog_person(ds_dir):
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    img_dir = os.path.join(ds_dir, "test", "images")
    lbl_dir = os.path.join(ds_dir, "test", "labels")
    gt_total = pred_total = tp = fp = fn = 0
    for fn_img in sorted(os.listdir(img_dir)):
        if not fn_img.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        im = cv2.imread(os.path.join(img_dir, fn_img))
        h, w = im.shape[:2]
        lp = os.path.join(lbl_dir, os.path.splitext(fn_img)[0] + ".txt")
        gt = []
        if os.path.exists(lp):
            for line in open(lp):
                p = line.strip().split()
                if len(p) >= 5 and int(p[0]) == 1:
                    cx, cy, bw, bh = map(float, p[1:5])
                    gt.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        rects, _ = hog.detectMultiScale(im, winStride=(8, 8), padding=(8, 8), scale=1.05)
        preds = [[x, y, x + rw, y + rh] for (x, y, rw, rh) in rects]
        matched, img_tp = set(), 0
        for pb in preds:
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gt):
                if j in matched:
                    continue
                v = box_iou(pb, gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= 0.30 and best_j >= 0:
                matched.add(best_j)
                img_tp += 1
        gt_total += len(gt)
        pred_total += len(preds)
        tp += img_tp
        fp += len(preds) - img_tp
        fn += len(gt) - img_tp
    print(f"[HOG Person Baseline] GT={gt_total} Pred={pred_total} TP={tp} FP={fp} FN={fn} "
          f"Recall={tp/max(gt_total,1)*100:.1f}% Precision={tp/max(tp+fp,1)*100:.1f}%")


def eval_helmet_crops(ds_dir):
    from helmet_classifier import extract_head_features
    def load(split):
        img_dir = os.path.join(ds_dir, split, "images")
        lbl_dir = os.path.join(ds_dir, split, "labels")
        X, y = [], []
        for fn_img in sorted(os.listdir(img_dir)):
            if not fn_img.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            im = cv2.imread(os.path.join(img_dir, fn_img))
            if im is None:
                continue
            h, w = im.shape[:2]
            lp = os.path.join(lbl_dir, os.path.splitext(fn_img)[0] + ".txt")
            if not os.path.exists(lp):
                continue
            for line in open(lp):
                p = line.strip().split()
                if len(p) >= 5 and int(p[0]) in (2, 3):
                    cx, cy, bw, bh = map(float, p[1:5])
                    x1, y1 = max(0, int((cx - bw / 2) * w)), max(0, int((cy - bh / 2) * h))
                    x2, y2 = min(w, int((cx + bw / 2) * w)), min(h, int((cy + bh / 2) * h))
                    if (x2 - x1) >= 10 and (y2 - y1) >= 10:
                        X.append(extract_head_features(im[y1:y2, x1:x2]))
                        y.append(1 if int(p[0]) == 3 else 0)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    X_tr, y_tr = load("train")
    X_te, y_te = load("test")
    mu, sd = X_tr.mean(axis=0, keepdims=True), X_tr.std(axis=0, keepdims=True) + 1e-5
    Xtr_n, Xte_n = (X_tr - mu) / sd, (X_te - mu) / sd
    pos_w = len(y_tr) / (2.0 * max(y_tr.sum(), 1))
    neg_w = len(y_tr) / (2.0 * max((y_tr == 0).sum(), 1))
    sw = np.where(y_tr == 1, pos_w, neg_w).astype(np.float32)
    w, b = np.zeros(Xtr_n.shape[1], dtype=np.float32), 0.0
    for _ in range(250):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xtr_n @ w + b, -20, 20)))
        diff = (p - y_tr) * sw
        w -= 0.05 * ((Xtr_n.T @ diff) / len(y_tr) + 0.5 * w / len(y_tr))
        b -= 0.05 * diff.mean()
    preds = (1.0 / (1.0 + np.exp(-np.clip(Xte_n @ w + b, -20, 20))) >= 0.5).astype(np.int32)
    tp = int(((preds == 1) & (y_te == 1)).sum())
    tn = int(((preds == 0) & (y_te == 0)).sum())
    fp = int(((preds == 1) & (y_te == 0)).sum())
    fn = int(((preds == 0) & (y_te == 1)).sum())
    maj = max(int((y_te == 0).sum()), int((y_te == 1).sum())) / max(len(y_te), 1)
    print(f"[HOG+HSV Helmet Baseline] Train={len(y_tr)} Test={len(y_te)} "
          f"Acc={(tp+tn)/len(y_te)*100:.1f}% (Majority baseline={maj*100:.1f}%) "
          f"TP={tp} TN={tn} FP={fp} FN={fn}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to CCTV Roboflow zip or extracted folder")
    args = ap.parse_args()
    ds = resolve_dataset_dir(args.dataset)
    eval_hog_person(ds)
    eval_helmet_crops(ds)
