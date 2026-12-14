"""LAS / LAZ point clouds -> scanveil layered format."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .anonymize import colours_from_intensity, inlier_mask, to_8bit, veil
from .format import uniform_sample, write_layers


def read_las_sample(src: Path | str, wanted: int, rng: np.random.Generator, chunk: int = 2_000_000):
    """
    Read about ``wanted`` random points from a LAS/LAZ file, chunk by chunk (fine for multi-GB files).
    Returns (xyz in metres, colours 0-255, total points in the file, True if the file had RGB).
    """
    import laspy

    with laspy.open(src) as f:
        total = int(f.header.point_count)
        dims = set(f.header.point_format.dimension_names)
        has_rgb = {"red", "green", "blue"} <= dims
        share = min(1.0, wanted / max(total, 1))
        xs, cs = [], []
        for block in f.chunk_iterator(chunk):
            m = rng.random(len(block)) < share
            if not m.any():
                continue
            xs.append(np.stack([np.asarray(block.x, dtype=np.float64)[m],
                                np.asarray(block.y, dtype=np.float64)[m],
                                np.asarray(block.z, dtype=np.float64)[m]], 1))
            if has_rgb:
                cs.append(np.stack([np.asarray(block.red)[m], np.asarray(block.green)[m],
                                    np.asarray(block.blue)[m]], 1).astype(np.float64))
            else:
                cs.append(np.asarray(block.intensity, dtype=np.float64)[m])
    if not xs:
        raise ValueError(f"{src}: no points")
    xyz = np.concatenate(xs)
    col = to_8bit(np.concatenate(cs)) if has_rgb else colours_from_intensity(np.concatenate(cs))
    return xyz, col, total, has_rgb


def prepare_las(src: Path | str, out_dir: Path | str, name: str, layers: list[int],
                rotate: str | float = "auto", seed: int = 7) -> Path:
    """
    Prepare a LAS/LAZ cloud for the web:
    - reads a random share of the file (6x the points needed, to sample well), chunk by chunk;
    - drops the most extreme 0.2 % on every axis (stray points);
    - keeps points spread evenly in space;
    - removes real-world coordinates (centred on 0, 0, 0) and, by default, the north orientation;
    - keeps the true colours, or uses grey-scale intensity when the file has none.
    The source file is never modified. Returns the path of the JSON description.
    """
    src = Path(src)
    if not src.is_file():
        raise FileNotFoundError(src)
    rng = np.random.default_rng(seed)
    budget = sum(layers)
    xyz, col, total, has_rgb = read_las_sample(src, budget * 6, rng)
    print(f"{src.name}: {total:,} points, {len(xyz):,} read")

    keep = inlier_mask(xyz)
    xyz, col = xyz[keep], col[keep]
    chosen = uniform_sample(xyz, budget, rng)
    xyz, col = xyz[chosen], col[chosen]

    pos, _ = veil(xyz, rotate=rotate)
    return write_layers(out_dir, name, pos, col, layers,
                        extra={"colors": "rgb" if has_rgb else "intensity"})
