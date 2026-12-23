"""Minimal generic RGB image helpers for the public observability harness.

Replace or extend these with your own preprocessing/encoding inside your Agent
(see PLUG_IN_YOUR_AGENT.md).
"""
from __future__ import annotations

import io
import cv2
import numpy as np
from PIL import Image


def decode_rgb(image_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes into an HxWx3 uint8 RGB numpy array."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def encode_rgb_jpeg(
    rgb: np.ndarray,
    *,
    max_image_dim: int = 768,
    quality: int = 85,
) -> tuple[bytes, tuple[int, int]]:
    """Resize preserving aspect ratio (if larger than max_image_dim) and encode RGB JPEG."""
    h, w = rgb.shape[:2]
    max_side = max(h, w)
    if max_image_dim > 0 and max_side > max_image_dim:
        scale = float(max_image_dim) / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = rgb
        new_w, new_h = w, h

    buf = io.BytesIO()
    Image.fromarray(resized, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), (new_w, new_h)


def frame_diff(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    pixel_thresh: int = 20,
) -> tuple[float, float]:
    """Return (mean_abs_diff_0_to_1, changed_pixel_fraction) between two RGB images."""
    if img_a.shape != img_b.shape:
        h = min(img_a.shape[0], img_b.shape[0])
        w = min(img_a.shape[1], img_b.shape[1])
        a = cv2.resize(img_a, (w, h), interpolation=cv2.INTER_AREA)
        b = cv2.resize(img_b, (w, h), interpolation=cv2.INTER_AREA)
    else:
        a = img_a
        b = img_b

    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.int16)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.int16)
    delta = np.abs(ga - gb)
    return float(np.mean(delta) / 255.0), float(np.mean(delta > pixel_thresh))
