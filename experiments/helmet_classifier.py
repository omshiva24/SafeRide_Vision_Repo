"""Feature extractor for the helmet-crop baseline (HOG + colour histogram).

This baseline did not beat always guessing the larger class, so it is not used
in the main tool. It is kept only so the reported failure can be repeated.
"""
import cv2
import numpy as np

_HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def extract_head_features(bgr_crop: np.ndarray) -> np.ndarray:
    crop = cv2.resize(bgr_crop, (64, 64))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hfeat = _HOG.compute(gray).flatten()
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    chist = np.concatenate([h_hist, s_hist, v_hist])
    chist = chist / (chist.sum() + 1e-6)
    return np.concatenate([hfeat, chist]).astype(np.float32)
