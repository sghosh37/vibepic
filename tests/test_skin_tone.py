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


def main():
    check_detection_regions()
    check_session_adjust_and_export()
    print("\n✅ ALL SKIN TONE CHECKS PASSED")


if __name__ == "__main__":
    main()
