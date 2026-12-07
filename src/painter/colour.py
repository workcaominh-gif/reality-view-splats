"""Colour matching of the 5 non-front nuScenes cameras to the FRONT camera at the same timestamp (the 6 cameras auto-expose independently: side / back targets have another gain and white balance
than the front frame, and a painter trained on them learns to change the look when it turns).

Per image, per channel affine map in a linear-ish space (lin = (u8 / 255) ** 2.2):  lin' = g * lin + o,  image' = clip(lin') ** (1 / 2.2).
Statistics: a horizontal band of rows (default 60 % .. 92 % of the image height = the lower 40 % without the bottom 8 %, where the ego vehicle sits in the side / back cameras: road dominates in every camera),
per channel TRIMMED mean / std (5th .. 95th percentile of the band, so lane paint, shadows and highlights do not drive the fit).
g = sqrt(mean ratio * std ratio) (reference / camera; both ratios equal a pure gain, geometric mean = robust to content differences), o = mean_ref - g * mean_cam, g clipped to [0.6, 1.6], o to [-0.15, 0.15].
The front camera is the reference: g = 1, o = 0, never touched. Used by precompute --only colour (re-encodes the corrected images) and by data.py / evaluate.py (the SAME function applied to the RGB that metrics compare against)."""
import numpy as np

GAMMA = 2.2
ROWS = (0.60, 0.92)
G_MIN, G_MAX, O_MAX = 0.6, 1.6, 0.15
TRIM = (5.0, 95.0)


def to_lin(img_u8):
    return (np.asarray(img_u8, np.float32) / 255.0) ** GAMMA


def trimmed_stats(x):
    """x [N,3] linear values -> per-channel trimmed mean, std"""
    lo, hi = np.percentile(x, TRIM, axis=0)
    m = (x >= lo) & (x <= hi)
    n = np.maximum(m.sum(0), 1)
    mean = (x * m).sum(0) / n
    var = (((x - mean) ** 2) * m).sum(0) / n
    return mean, np.sqrt(var)


def band_pixels(img_u8, rows=ROWS):
    h = img_u8.shape[0]
    return to_lin(img_u8[int(rows[0] * h):int(rows[1] * h)]).reshape(-1, 3)


def colour_params(img_u8, ref_u8, rows=ROWS):
    """-> g [3], o [3] float32 that map `img` towards `ref` (same timestamp, front camera)"""
    mc, sc = trimmed_stats(band_pixels(img_u8, rows))
    mr, sr = trimmed_stats(band_pixels(ref_u8, rows))
    g = np.sqrt((mr / np.maximum(mc, 1e-4)) * (sr / np.maximum(sc, 1e-4)))
    g = np.clip(g, G_MIN, G_MAX)
    o = np.clip(mr - g * mc, -O_MAX, O_MAX)
    return g.astype(np.float32), o.astype(np.float32)


def apply_colour(img_u8, g, o):
    """uint8 [H,W,3] -> uint8 [H,W,3]; g = 1, o = 0 returns the input unchanged"""
    if np.all(np.asarray(g) == 1.0) and np.all(np.asarray(o) == 0.0):
        return img_u8
    y = np.clip(to_lin(img_u8) * np.asarray(g, np.float32) + np.asarray(o, np.float32), 0.0, 1.0) ** (1.0 / GAMMA)
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)
