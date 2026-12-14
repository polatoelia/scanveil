"""
Removing what gives a site away: real-world coordinates, north orientation, outliers, painted markings.

All functions work in local world axes: x and y in plan (metres), z up.
"""

from __future__ import annotations

import numpy as np

from .format import world_to_viewer


def inlier_mask(xyz: np.ndarray, percent: float = 0.2) -> np.ndarray:
    """Points inside the [percent, 100 - percent] percentile range on every axis (drops stray points)."""
    keep = np.ones(len(xyz), dtype=bool)
    for a in range(3):
        lo, hi = np.percentile(xyz[:, a], [percent, 100 - percent])
        keep &= (xyz[:, a] >= lo) & (xyz[:, a] <= hi)
    return keep


def principal_angle(xy: np.ndarray) -> float:
    """Plan rotation (radians) that brings the long side of the cloud along x."""
    cov = np.cov((xy - xy.mean(0)).T)
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, np.argmax(values)]
    return float(-np.arctan2(axis[1], axis[0]))


def veil(xyz: np.ndarray, viewpoint=None, rotate: str | float = "auto"):
    """
    Centre the cloud on (0, 0, 0) and optionally rotate it in plan, so that neither the position nor the
    north direction of the site can be read back from the output.

    ``rotate``: "auto" (long side along x), "none" (keep north along the viewer's depth axis), or degrees.
    Returns (positions in viewer axes, viewpoint in viewer axes or None).
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    centre = (xyz.min(0) + xyz.max(0)) / 2
    p = xyz - centre
    v = None if viewpoint is None else np.asarray(viewpoint, dtype=np.float64) - centre

    if rotate == "auto":
        angle = principal_angle(p[:: max(1, len(p) // 2_000_000), :2])
    elif rotate == "none":
        angle = 0.0
    else:
        angle = np.radians(float(rotate))
    if angle:
        ca, sa = np.cos(angle), np.sin(angle)
        rot = np.array([[ca, -sa], [sa, ca]])
        p[:, :2] = p[:, :2] @ rot.T
        if v is not None:
            v[:2] = rot @ v[:2]
        # re-centre the plan after the rotation
        shift = (p[:, :2].min(0) + p[:, :2].max(0)) / 2
        p[:, :2] -= shift
        if v is not None:
            v[:2] -= shift

    pos = world_to_viewer(p)
    vp = None if v is None else world_to_viewer(v[None, :])[0]
    return pos, vp


def mask_markings(xyz: np.ndarray, rgb: np.ndarray, lo, hi, rng: np.random.Generator | None = None,
                  threshold: float = 0.8) -> tuple[np.ndarray, int]:
    """
    Paint over markings (tank numbers, signs, logos) inside the axis-aligned box [lo, hi].

    Points in the box darker than ``threshold`` x the median brightness get the colour of random brighter
    points of the same box, so the surface keeps its grain and the text disappears.
    Returns (new colours, number of recoloured points). Works for dark text on a light surface.
    """
    rng = rng or np.random.default_rng(7)
    rgb = np.array(rgb, copy=True)
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    box = np.flatnonzero(np.all((xyz >= lo) & (xyz <= hi), axis=1))
    if len(box) == 0:
        return rgb, 0
    lum = rgb[box].astype(np.float64) @ np.array([0.3, 0.59, 0.11])
    dark = lum < threshold * np.median(lum)
    light = box[~dark]
    if not dark.any() or len(light) == 0:
        return rgb, 0
    rgb[box[dark]] = rgb[rng.choice(light, int(dark.sum()))]
    return rgb, int(dark.sum())


def colours_from_intensity(intensity: np.ndarray) -> np.ndarray:
    """Grey-scale colours from laser intensity, stretched between the 2nd and 98th percentile."""
    v = np.asarray(intensity, dtype=np.float64)
    if len(v) == 0:
        return np.zeros((0, 3))
    lo, hi = np.percentile(v, [2, 98])
    v = np.clip((v - lo) / max(hi - lo, 1e-9) * 255.0, 0, 255)
    return np.stack([v, v, v], 1)


def to_8bit(rgb: np.ndarray) -> np.ndarray:
    """LAS/E57 colours may be 16-bit: bring them to 0-255."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if len(rgb) and rgb.max() > 255:
        rgb = rgb / 256.0
    return np.clip(np.round(rgb), 0, 255)
