"""Image quality check. Decides whether a frame is good enough to count from."""

import cv2
import numpy as np

# Measured on frames resized to 960 px wide, so the limits do not depend on camera size.
# On 400 AI City frames the lowest sharpness was about 20; the same frames
# with a strong blur added were all below 5.
MIN_SHARPNESS = 12.0
MIN_CONTRAST = 14.0
MIN_BRIGHTNESS = 45.0     # below this: too dark to trust the counts
DARK_BRIGHTNESS = 75.0    # below this: dark, but still usable
HAZE_CONTRAST = 20.0


def check_quality(img_bgr):
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (960, max(1, int(960 * h / w))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    problems = []
    if contrast < MIN_CONTRAST:
        problems.append("almost no contrast")
    if sharpness < MIN_SHARPNESS:
        problems.append("blurry")
    if brightness < MIN_BRIGHTNESS:
        problems.append("too dark")

    notes = []
    if not problems and brightness < DARK_BRIGHTNESS:
        notes.append("dark")
    if not problems and contrast < HAZE_CONTRAST:
        notes.append("hazy")

    return {
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "sharpness": round(sharpness, 1),
        "is_dark": bool(brightness < DARK_BRIGHTNESS and contrast >= 3.0),
        "usable": not problems,
        "status": "MANUAL REVIEW" if problems else ("CHECK" if notes else "GOOD"),
        "reasons": problems or notes,
    }
