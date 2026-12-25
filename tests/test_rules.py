"""Run with: python3 -m pytest -q"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from saferide.detector import match_riders  # noqa: E402
from saferide.quality import check_quality  # noqa: E402
from saferide.risk_engine import assess_site  # noqa: E402

ZONE = [[0, 0], [1, 0], [1, 1], [0, 1]]


def frame(peds=0, usable=True, dark=False):
    return {"quality": {"usable": usable, "is_dark": dark}, "riders": [], "pedestrians_on_road": [{}] * peds}


def names(summary):
    return " ".join(a["action"] for a in summary["suggested_actions"])


def test_rider_on_the_vehicle_behind_is_not_counted():
    # Real case: 2 people on this bike, a third on a scooter behind it.
    bike = {"bbox": [579, 773, 817, 975]}
    people = [{"bbox": b} for b in ([635, 673, 745, 915], [584, 687, 649, 886], [543, 671, 592, 808])]
    assert set(match_riders(people, [bike])) == {0, 1}


def test_zebra_not_suggested_when_present():
    s = assess_site([frame(1)] * 20, {"road_zone": ZONE, "existing": ["zebra"]})
    assert "Zebra crossing with" not in names(s) and "refuge" in names(s)


def test_zebra_suggested_when_missing():
    assert "Zebra crossing" in names(assess_site([frame(1)] * 20, {"road_zone": ZONE}))


def test_no_zone_means_no_score():
    s = assess_site([frame(0)] * 20, {})
    assert s["corridor_risk_index"] is None and s["warnings"]


def test_poor_frames_are_not_counted():
    s = assess_site([frame(3, usable=False)] * 5 + [frame(0)] * 15, {"road_zone": ZONE})
    assert s["corridor_risk_index"] == 0 and s["frames_for_manual_review"] == 5


def test_light_suggested_only_for_dark_places():
    assert "Street light" in names(assess_site([frame(dark=True)] * 20, {"road_zone": ZONE}))
    assert "Street light" not in names(assess_site([frame(usable=False)] * 20, {"road_zone": ZONE}))


def test_blurry_and_blank_images_are_rejected():
    img = np.random.default_rng(0).integers(40, 220, (540, 960, 3), np.uint8)
    assert check_quality(img)["usable"]
    assert not check_quality(cv2.GaussianBlur(img, (0, 0), 9))["usable"]
    assert not check_quality(np.full((540, 960, 3), 128, np.uint8))["usable"]


def test_score_and_action_agree():
    s = assess_site([frame(1)] * 2 + [frame(0)] * 18, {"road_zone": ZONE})
    assert s["risk_band"] == "MEDIUM" and "Zebra crossing" in names(s)
    s = assess_site([frame(1)] * 1 + [frame(0)] * 19, {"road_zone": ZONE})
    assert s["risk_band"] == "LOW" and "No action" in names(s)


def test_signal_not_suggested_when_present():
    s = assess_site([frame(1)] * 20, {"road_zone": ZONE, "existing": ["zebra", "signal"]})
    assert "signal" not in names(s) and "raised crossing" in names(s)
