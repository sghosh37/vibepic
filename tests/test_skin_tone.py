# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np

from backend.engine import skin_analysis
from backend.api.state import Session


TEST_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(TEST_DIR, exist_ok=True)


def make_portrait_rgb(w: int = 240, h: int = 260) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = (0.62, 0.66, 0.70)

    skin = (0.82, 0.58, 0.42)
    lip = (0.72, 0.18, 0.24)
    cv2.ellipse(img, (80, 112), (38, 52), 0, 0, 360, skin, -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (80, 138), (16, 6), 0, 0, 360, lip, -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (164, 118), (34, 48), 0, 0, 360, skin, -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (164, 142), (14, 5), 0, 0, 360, lip, -1, lineType=cv2.LINE_AA)
    return np.clip(img, 0.0, 1.0)


def save_rgb(path: str, img: np.ndarray) -> None:
    bgr = cv2.cvtColor(np.clip(img * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def check_detection_regions():
    img = make_portrait_rgb()
    regions, masks = skin_analysis.detect_skin_regions(img)
    ids = {r["id"] for r in regions}
    assert "all_skin" in ids, f"expected all_skin, got {ids}"
    assert "all_lips" in ids, f"expected all_lips, got {ids}"
    assert any(r["id"].endswith("_skin") and r["group"] == "person" for r in regions)
    assert any(r["id"].endswith("_lips") and r["group"] == "person" for r in regions)
    assert masks["all_skin"].shape == img.shape[:2]
    assert masks["all_lips"].shape == img.shape[:2]
    assert float(masks["all_skin"].max()) > 0.8
    assert float(masks["all_lips"].max()) > 0.5
    print(f"[1] Skin/lip detector found {len(regions)} regions with grouped masks")


def check_session_adjust_and_export():
    src_path = os.path.join(TEST_DIR, "skin_tone_source.jpg")
    out_path = os.path.join(TEST_DIR, "skin_tone_export.jpg")
    sidecar = src_path + ".editstack.json"
    for path in (src_path, out_path, sidecar):
        if os.path.exists(path):
            os.remove(path)

    source_rgb = make_portrait_rgb()
    save_rgb(src_path, source_rgb)

    session = Session()
    session.load(src_path)
    regions = session.get_skin_regions()["regions"]
    assert any(r["id"] == "all_skin" for r in regions)

    data = session.adjust_skin_region("all_skin", {
        "warmth": 30,
        "tint": 8,
        "brightness": 12,
        "saturation_delta": 10,
        "strength": 80,
    })
    assert any(o["type"] == "skin_tone_adjust" for o in data["ops"])
    session.export(out_path)
    assert os.path.exists(out_path)

    exported_bgr = cv2.imread(out_path, cv2.IMREAD_COLOR)
    exported_rgb = cv2.cvtColor(exported_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask = session._skin_masks["all_skin"]
    skin_delta = np.abs(exported_rgb[mask > 0.5] - source_rgb[mask > 0.5]).mean()
    bg_delta = np.abs(exported_rgb[mask < 0.05] - source_rgb[mask < 0.05]).mean()
    assert skin_delta > bg_delta * 2, f"expected masked edit to affect skin more than background ({skin_delta} vs {bg_delta})"
    print("[2] Session skin adjustment persists through full-resolution export")


def make_shadow_split_face(gap_thickness: int, w: int = 500, h: int = 600) -> np.ndarray:
    """One face-sized skin region cut by two dark diagonal bands, simulating
    strong directional side-lighting - the shape of the reported bug (a
    single-subject portrait with dramatic lighting was detected as 3 separate
    'people' because the lit/shadowed parts of the same face weren't
    connected in the raw color-threshold mask)."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = (0.55, 0.5, 0.48)
    skin = (0.82, 0.6, 0.45)
    cv2.ellipse(img, (w // 2, h // 2), (140, 190), 0, 0, 360, skin, -1, lineType=cv2.LINE_AA)
    dark = (0.03, 0.03, 0.04)
    cv2.line(img, (w // 2 - 90, h // 2 - 200), (w // 2 - 40, h // 2 + 200), dark, thickness=gap_thickness)
    cv2.line(img, (w // 2 + 20, h // 2 - 200), (w // 2 + 70, h // 2 + 200), dark, thickness=gap_thickness)
    return np.clip(img, 0.0, 1.0)


def make_two_people(gap_px: int, w: int = 900, h: int = 600) -> np.ndarray:
    """Two clearly separate face-sized skin regions, gap_px apart."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = (0.55, 0.5, 0.48)
    skin = (0.82, 0.6, 0.45)
    r = 110
    cx1 = w // 2 - r - gap_px // 2
    cx2 = w // 2 + r + gap_px // 2
    cv2.ellipse(img, (cx1, h // 2), (r, 150), 0, 0, 360, skin, -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (cx2, h // 2), (r, 150), 0, 0, 360, skin, -1, lineType=cv2.LINE_AA)
    return np.clip(img, 0.0, 1.0)


def _person_skin_count(img: np.ndarray) -> int:
    regions, _masks = skin_analysis.detect_skin_regions(img)
    return len([r for r in regions if r["group"] == "person" and r["kind"] == "skin"])


def check_shadow_split_face_counts_as_one_person():
    for gap_thickness in (15, 25, 35):
        n = _person_skin_count(make_shadow_split_face(gap_thickness))
        assert n == 1, f"a single shadow-fragmented face (gap={gap_thickness}px) " \
                        f"should count as 1 person, got {n}"
    print("[3] A single face fragmented by directional-lighting shadow bands "
          "correctly counts as 1 person, not several")


def check_separate_people_stay_separate():
    for gap_px in (60, 150):
        n = _person_skin_count(make_two_people(gap_px))
        assert n == 2, f"two genuinely separate people ({gap_px}px apart) should stay " \
                        f"2 distinct regions, got {n}"
    print("[4] Two genuinely separate people are still detected as 2 distinct regions "
          "(the shadow-merging fix doesn't over-merge real people)")


def check_brightness_recovers_crushed_skin():
    """Regression: a flat additive brightness offset (old formula) could only
    lift a near-black face to ~0.39 even at max strength - not enough to look
    like a real recovered face when other edits (exposure/contrast/shadows
    applied earlier in the stack) crush it toward black. The new formula lifts
    toward a natural well-lit-skin ceiling: much stronger absolute boost for
    near-black pixels, and it must never brighten skin that's already at or
    above that ceiling (no blowing out well-lit skin)."""
    from backend.engine.ops import skin_tone_adjust
    mask = np.ones((10, 10), dtype=np.float32)

    crushed = np.full((10, 10, 3), 0.04, dtype=np.float32)
    recovered = skin_tone_adjust(crushed, mask, brightness=100, strength=100)
    recovered_value = float(recovered[0, 0, 0])
    assert recovered_value > 0.5, \
        f"a near-black face at max brightness should recover to a visible mid-tone, got {recovered_value:.3f}"

    already_bright = np.full((10, 10, 3), 0.9, dtype=np.float32)
    unchanged = skin_tone_adjust(already_bright, mask, brightness=100, strength=100)
    assert abs(float(unchanged[0, 0, 0]) - 0.9) < 1e-6, \
        "skin already brighter than the recovery ceiling must not be pushed further (no blowout)"

    print(f"[5] Brightness recovery: near-black skin (0.04) lifts to {recovered_value:.3f} at max "
          f"strength (previously capped ~0.39); already-bright skin (0.9) stays untouched")


def main():
    check_detection_regions()
    check_session_adjust_and_export()
    check_shadow_split_face_counts_as_one_person()
    check_separate_people_stay_separate()
    check_brightness_recovers_crushed_skin()
    print("\n✅ ALL SKIN TONE CHECKS PASSED")


if __name__ == "__main__":
    main()
