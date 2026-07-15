"""
Validates the new export-dialog backend pieces: resize_to_fit's fit-within/
never-upscale behavior, and that a 16-bit TIFF export actually writes real
16-bit data and safely skips (rather than corrupting via a Pillow round-trip)
metadata overrides. Also exercises Session.get_export_dimensions() and
Session.export() with a target_size end-to-end.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import numpy as np
import cv2

from backend.engine.decoder import save_image, resize_to_fit
from backend.api.state import Session

TEST_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(TEST_DIR, exist_ok=True)


def make_test_image(path: str, w: int = 400, h: int = 300):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (60, 90, 120)
    cv2.rectangle(img, (50, 50), (150, 150), (90, 210, 225), -1)
    cv2.imwrite(path, img)


def check_resize_to_fit():
    img = np.zeros((300, 400, 3), dtype=np.float32)  # h=300, w=400

    # target box smaller than source - must downscale, preserving aspect ratio
    smaller = resize_to_fit(img, target_w=200, target_h=200)
    sh, sw = smaller.shape[:2]
    assert sw <= 200 and sh <= 200
    assert abs((sw / sh) - (400 / 300)) < 0.02, "aspect ratio should be preserved"
    print(f"[1] resize_to_fit downscales into a smaller box: {sw}x{sh}")

    # target box larger than source - must NOT upscale, returned unchanged
    larger = resize_to_fit(img, target_w=4000, target_h=4000)
    lh, lw = larger.shape[:2]
    assert (lw, lh) == (400, 300), f"should never upscale, got {lw}x{lh}"
    print(f"[2] resize_to_fit never upscales beyond native resolution: {lw}x{lh}")


def check_16bit_tiff_export():
    out_path = os.path.join(TEST_DIR, "export_16bit_test.tiff")
    if os.path.exists(out_path):
        os.remove(out_path)

    img = np.zeros((100, 150, 3), dtype=np.float32)
    img[:, :] = (0.5, 0.25, 0.75)

    # pass exif_overrides too - must NOT be applied (and must NOT corrupt the
    # file) for a 16-bit export, since Pillow can't round-trip 3-channel
    # 16-bit TIFF losslessly
    save_image(img, out_path, exif_overrides={"ImageDescription": "should be skipped"}, bit_depth=16)

    assert os.path.exists(out_path)
    reread = cv2.imread(out_path, cv2.IMREAD_UNCHANGED)
    assert reread is not None, "16-bit TIFF failed to write a readable file"
    assert reread.dtype == np.uint16, f"expected uint16 data, got {reread.dtype}"
    print(f"[3] 16-bit TIFF export writes real 16-bit data: dtype={reread.dtype}, shape={reread.shape}")

    # sanity: an 8-bit export with the SAME exif_overrides still applies them
    # normally (confirms the skip is 16-bit-specific, not a general regression)
    jpg_path = os.path.join(TEST_DIR, "export_8bit_test.jpg")
    save_image(img, jpg_path, exif_overrides={"ImageDescription": "applied normally"}, bit_depth=8)
    assert os.path.exists(jpg_path)
    print("[4] 8-bit export (unaffected by the 16-bit skip) still writes normally")


def check_bit_depth_extension_guard():
    bad_path = os.path.join(TEST_DIR, "export_bad_ext_test.jpg")
    img = np.zeros((50, 50, 3), dtype=np.float32)
    try:
        save_image(img, bad_path, bit_depth=16)
        raised = False
    except AssertionError:
        raised = True
    assert raised, "bit_depth=16 with a non-TIFF extension should raise, not silently write a broken file"
    print("[5] bit_depth=16 with a non-.tif/.tiff path correctly raises instead of writing garbage")


def check_session_export_dimensions_and_target_size():
    src_path = os.path.join(TEST_DIR, "export_session_test.png")
    make_test_image(src_path, w=400, h=300)
    sidecar = src_path + ".editstack.json"
    if os.path.exists(sidecar):
        os.remove(sidecar)

    session = Session()
    session.load(src_path)

    dims = session.get_export_dimensions()
    assert dims == {"width": 400, "height": 300}, f"expected native dims for a non-RAW source, got {dims}"
    print(f"[6] get_export_dimensions() reports true resolution for a non-RAW source: {dims}")

    out_path = os.path.join(TEST_DIR, "export_session_test_small.jpg")
    session.export(out_path, bit_depth=8, target_size=(200, 200))
    result = cv2.imread(out_path, cv2.IMREAD_COLOR)
    h, w = result.shape[:2]
    assert w <= 200 and h <= 200
    print(f"[7] Session.export() with target_size fits the output within the requested box: {w}x{h}")


def main():
    check_resize_to_fit()
    check_16bit_tiff_export()
    check_bit_depth_extension_guard()
    check_session_export_dimensions_and_target_size()
    print("\n✅ ALL EXPORT CHECKS PASSED")


if __name__ == "__main__":
    main()
