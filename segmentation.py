import cv2
import numpy as np

"""Character segmentation module (simplified ratio-based approach).
Given a rectified plate image (H=100,W=300) and plate color, split characters.
"""

SPLIT_CONFIG = {
    "blue": [
        (0.02, 0.15), (0.15, 0.28), (0.34, 0.47), (0.47, 0.60), (0.60, 0.73), (0.73, 0.86), (0.86, 0.99)
    ],
    "green": [
        (0.011, 0.124), (0.124, 0.238), (0.320, 0.433), (0.433, 0.547), (0.547, 0.660), (0.660, 0.773), (0.773, 0.887), (0.887, 0.999)
    ],
    "yellow": [
        (0.02, 0.15), (0.15, 0.28), (0.34, 0.47), (0.47, 0.60), (0.60, 0.73), (0.73, 0.86), (0.86, 0.99)
    ]
}


def _binarize(gray):
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def _maybe_invert(binary):
    white = np.sum(binary == 255)
    black = np.sum(binary == 0)
    # Characters often dark (blue/green background). If white dominates heavily invert.
    if white > black:
        return cv2.bitwise_not(binary)
    return binary


def segment_characters(plate_img_bgr, plate_color: str):
    """Return list of character image arrays (grayscale 48x32)."""
    h_img, w_img, _ = plate_img_bgr.shape
    gray = cv2.cvtColor(plate_img_bgr, cv2.COLOR_BGR2GRAY)
    binary = _maybe_invert(_binarize(gray))

    ratios = SPLIT_CONFIG.get(plate_color, SPLIT_CONFIG['blue'])
    chars = []
    for (r0, r1) in ratios:
        c0 = max(0, int(r0 * w_img))
        c1 = min(w_img, int(r1 * w_img))
        seg = binary[:, c0:c1]
        # Remove empty borders
        if seg.size == 0:
            continue
        # Simple vertical trim
        row_sum = np.sum(seg == 255, axis=1)
        nonzero_rows = np.where(row_sum > 0)[0]
        if nonzero_rows.size > 0:
            top, bottom = nonzero_rows[0], nonzero_rows[-1]
            seg = seg[top:bottom+1, :]
        # Resize to classifier expected size (32x32 to match training)
        seg_resized = cv2.resize(seg, (32, 32), interpolation=cv2.INTER_AREA)
        chars.append(seg_resized)
    return chars
