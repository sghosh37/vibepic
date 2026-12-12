# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Range masks (brightness / colour selection). Temp folder only - never app state."""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import base64
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np

from backend.api.state import Session
from backend.engine.edit_stack import EditStack, EditOp
from backend.engine.ops import range_adjust, range_mask

# Four flat quadrants: dark grey, bright grey, green, red.
img = np.zeros((200, 200, 3), np.float32)
img[:100, :100] = 0.1
img[:100, 100:] = 0.9
img[100:, :100] = (0.1, 0.6, 0.15)
img[100:, 100:] = (0.7, 0.1, 0.1)
dark, bright, green, red = (50, 50), (50, 150), (150, 50), (150, 150)

m = range_mask(img, lum_min=70, lum_max=100, softness=10)
assert m[bright] > 0.99 and m[dark] == 0 and m[green] < 0.01 and m[red] == 0
print("1. brightness range selects only the bright area: OK")

m = range_mask(img, hue_deg=128, hue_width=40)
assert m[green] > 0.99 and m[red] == 0 and m[dark] == 0 and m[bright] == 0
m = range_mask(img, hue_deg=0, hue_width=40)
assert m[red] > 0.99 and m[green] == 0, "hue must wrap around 0/360"
print("2. colour range selects that hue only, ignores greys, wraps at 0: OK")

assert range_mask(img, lum_min=70, invert=True)[dark] > 0.99
print("3. invert: OK")

out = range_adjust(img, lum_min=70, exposure_stops=-1.0)
assert abs(out[bright][0] - 0.45) < 0.01 and np.allclose(out[dark], 0.1)
assert range_adjust(img, lum_min=70) is img, "no tone change, no work"
print("4. adjustment is limited to the selection: OK")

session = Session()
with tempfile.TemporaryDirectory() as tmp:
    session.stack = EditStack(os.path.join(tmp, "x.png"))
    session._decoded_full = img
    crop = EditOp.new("crop", {"left": 0, "right": 0, "top": 0, "bottom": 45})
    mask_op = EditOp.new("range_adjust", {"lum_min": 70, "lum_max": 100, "softness": 10, "hue_deg": None,
                                          "exposure_stops": -2.0})
    # A crop added before the mask must still line up in the overlay.
    session.stack.ops = [crop, mask_op]

    def overlay_alpha():
        data = np.frombuffer(base64.b64decode(session.get_mask_overlay_b64(mask_op.id)), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)[..., 3]

    a = overlay_alpha()
    assert a.shape == (110, 200) and a[50, 150] > 160 and a[50, 50] == 0, a.shape
    # ...and one added after it.
    session.stack.ops = [mask_op, crop]
    a = overlay_alpha()
    assert a.shape == (110, 200) and a[50, 150] > 160, "own adjustment must not change the selection"
    print("5. overlay matches the preview with crop before or after: OK")

    bands = session.get_mask_color_bands(mask_op.id)
    assert "bands" in bands
    print("6. per-mask Color Mixer works for range masks: OK")

print("All range mask tests passed.")
