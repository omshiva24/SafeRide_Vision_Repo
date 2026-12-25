"""Turns the counts from many frames of ONE place into a score and suggested actions.

The weights are our own starting assumptions. They are not learned from crash
data and do not predict crashes. They must be checked against local crash records.
"""

WEIGHTS = {
    "pedestrians_on_road": 80.0,  # full marks when people are on the road in half of the frames
    "dark": 20.0,                 # full marks when half of the frames are dark
}
FULL_MARKS_SHARE = 0.50
PEDESTRIAN_SHARE = 0.10           # people on the road in 10% of frames suggests an action
DARK_SHARE = 0.30                 # 30% dark frames suggests an action
MIN_USABLE_FRAMES = 10            # fewer than this: the score is marked "low evidence"
MEDIUM_FROM = WEIGHTS["pedestrians_on_road"] * PEDESTRIAN_SHARE / FULL_MARKS_SHARE  # = 16, so MEDIUM starts where the action does
HIGH_FROM = 60.0

ESTIMATE = "our planning estimate, not a quotation"


def risk_index(pedestrian_share, dark_share):
    return round(
        WEIGHTS["pedestrians_on_road"] * min(1.0, pedestrian_share / FULL_MARKS_SHARE)
        + WEIGHTS["dark"] * min(1.0, dark_share / FULL_MARKS_SHARE), 1)


def band(score):
    if score >= HIGH_FROM:
        return "HIGH"
    if score >= MEDIUM_FROM:
        return "MEDIUM"
    return "LOW"


def _action(name, why, cost):
    return {"action": name, "why": why, "cost": cost}


def assess_site(frames, site):
    """frames: list of analyse_frame results. site: dict from site.json."""
    existing = {str(x).lower() for x in site.get("existing", [])}
    zone = bool(site.get("road_zone"))
    usable = [f for f in frames if f["quality"]["usable"]]
    review = len(frames) - len(usable)
    n = len(usable)

    # Blurry frames say nothing about street lighting, so only dark frames count here.
    dark = sum(f["quality"]["is_dark"] for f in frames)
    dark_share = dark / len(frames) if frames else 0.0
    ped_frames = sum(bool(f["pedestrians_on_road"]) for f in usable)
    ped_share = ped_frames / n if n else 0.0

    summary = {
        "site_name": site.get("site_name", "Unnamed site"),
        "frames_checked": len(frames),
        "frames_usable": n,
        "frames_for_manual_review": review,
        "road_zone_set": zone,
        "existing_features": sorted(existing),
        "average_riders_per_frame": round(sum(len(f["riders"]) for f in usable) / n, 2) if n else None,
        "frames_with_pedestrians_on_road": ped_frames if zone else None,
        "share_with_pedestrians_on_road": round(ped_share, 3) if zone and n else None,
        "share_dark": round(dark_share, 3),
        "weights": WEIGHTS,
        "warnings": [],
    }

    if not zone:
        summary["warnings"].append("Road area not marked, so no risk score is given. Mark it with tools/mark_zone.html.")
    if n == 0:
        summary["warnings"].append("No usable frames. A person must check this footage.")
    elif n < MIN_USABLE_FRAMES:
        summary["warnings"].append(f"Only {n} usable frames: low evidence. Use a longer clip before acting.")
    if review:
        summary["warnings"].append(f"{review} of {len(frames)} frames were left out of the counts because the image was poor.")

    if zone and n:
        score = risk_index(ped_share, dark_share)
        summary["corridor_risk_index"], summary["risk_band"] = score, band(score)
    else:
        summary["corridor_risk_index"], summary["risk_band"] = None, "NOT SCORED"

    options = {"refuge": "refuge island", "raised_crossing": "raised crossing", "signal": "traffic signal"}
    missing = [text for key, text in options.items() if key not in existing]

    actions = []
    if zone and ped_share >= PEDESTRIAN_SHARE:
        why = f"People were on the road in {ped_frames} of {n} usable frames."
        if "zebra" not in existing:
            actions.append(_action("Zebra crossing with rumble strips", why, f"Rs 18,000 - 35,000 per junction ({ESTIMATE})"))
        elif missing:
            choice = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " or " + missing[-1]
            actions.append(_action(
                f"Engineer visit: check if a {choice} is needed",
                why + " A zebra crossing is already there, so another one is not suggested.",
                "Needs a local quotation"))
        else:
            actions.append(_action("Engineer visit: review signal timing and vehicle speed",
                                   why + " The main crossing features are already there.", "Needs a local quotation"))

    if dark_share >= DARK_SHARE or site.get("night_unlit"):
        why = ("The site file says this place is unlit at night." if site.get("night_unlit")
               else f"{dark} of {len(frames)} frames were dark.")
        if "streetlight" not in existing:
            actions.append(_action("Street light and solar road studs", why, f"Rs 12,000 - 28,000 per crossing ({ESTIMATE})"))
        elif "studs" not in existing:
            actions.append(_action("Solar road studs; also check that the street light works", why, "Needs a local quotation"))
        else:
            actions.append(_action("Check that the existing lights and studs work", why, "Inspection only"))

    if not actions:
        actions.append(_action("No action suggested from this footage", "No rule was triggered. Check again at busy hours and at night.", "Rs 0"))
    summary["suggested_actions"] = actions
    return summary
