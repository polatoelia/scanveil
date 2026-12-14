"""
The scanveil layered format: a point cloud split into gzip-compressed layers that a browser streams one by one.

A cloud called ``<name>`` becomes:

    <name>.json        description: bounding box, layers, optional viewpoint
    <name>-<k>.pnz     layer k, gzip-compressed

The first layer is small and shows up quickly; the next ones add detail while the page is open. Every layer is
a random subset of the selected points, so each new layer densifies the cloud evenly.

Layer content before compression, little-endian:

    n x uint32    position, quantised inside the bounding box: x 11 bit | y 10 bit << 11 | z 11 bit << 21
    n x 3 uint8   colour r, g, b

Axes (viewer axes): x to the right, y up, z away from the viewer at zero rotation. Coordinates are always
relative to the centre of the cloud: real-world coordinates never reach these files.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

FORMAT_NAME = "scanveil"
FORMAT_VERSION = 1
BITS = np.array([11, 10, 11])
MAX = (1 << BITS) - 1


def _morton(q: np.ndarray) -> np.ndarray:
    """Spatial order (Morton curve): points close in space stay close in the file and compress better."""

    def spread(v):
        v = v.astype(np.uint64) & 0x7FF
        v = (v | (v << 16)) & 0x30000FF
        v = (v | (v << 8)) & 0x300F00F
        v = (v | (v << 4)) & 0x30C30C3
        v = (v | (v << 2)) & 0x9249249
        return v

    return spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2)


def uniform_sample(xyz: np.ndarray, count: int, rng: np.random.Generator, viewpoint=None,
                   sparse_ground: bool = False, verbose: bool = True) -> np.ndarray:
    """
    Pick ``count`` points spread evenly in space (one point per cell of a 3D grid) instead of at random:
    no clumps where the scan is already dense, no holes on thin pipes and beams.

    - ``viewpoint``: smaller cells close to the viewer, larger far away;
    - ``sparse_ground``: larger cells on the ground, so the budget goes to the structures.

    ``xyz`` is in metres with the height on the third axis. Returns the chosen indices in random order.
    """
    n = len(xyz)
    if n <= count:
        return rng.permutation(n)
    order = rng.permutation(n)  # within a cell, a random point wins
    p = xyz[order] - xyz.min(0)

    factor = np.ones(n)
    if viewpoint is not None:
        d = np.linalg.norm(xyz[order] - np.asarray(viewpoint), axis=1)
        factor = np.clip(np.floor(d / 6.0), 0, 4) + 1.0  # 1x within 6 m, up to 5x beyond 24 m
    if sparse_ground:
        cell = np.floor(p[:, :2]).astype(np.int64)
        key = cell[:, 0] * 100_003 + cell[:, 1]
        u, inv = np.unique(key, return_inverse=True)
        ground = np.full(len(u), np.inf)
        np.minimum.at(ground, inv, p[:, 2])
        on_ground = p[:, 2] < ground[inv] + 0.3
        factor = np.where(on_ground, factor * 2.0, factor)
    classes = np.unique(factor)

    def pick(v0: float) -> np.ndarray:
        chosen = []
        for f in classes:
            m = np.nonzero(factor == f)[0]
            q = np.floor(p[m] / (v0 * f)).astype(np.int64)
            key = (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]
            _, first = np.unique(key, return_index=True)
            chosen.append(m[first])
        return np.concatenate(chosen)

    # bisection on the cell size until the number of occupied cells matches the budget
    lo, hi = 0.002, 1.0
    best = None
    for _ in range(14):
        v0 = (lo * hi) ** 0.5
        s = pick(v0)
        if len(s) > count:
            lo = v0
            best = s
        else:
            hi = v0
    if best is None:
        best = pick(lo)
    if len(best) > count:
        best = rng.choice(best, count, replace=False)
    if verbose:
        print(f"    uniform sampling: base cell {lo * 100:.1f} cm, {len(best):,} points")
    return order[rng.permutation(best)]


def write_layers(out_dir: Path | str, name: str, pos: np.ndarray, rgb: np.ndarray, layers: list[int],
                 viewpoint=None, extra: dict | None = None, verbose: bool = True) -> Path:
    """
    Write ``<name>.json`` and its layers.

    ``pos``: (N, 3) metres in viewer axes, already centred. ``rgb``: (N, 3) 0-255.
    Points must already be in random (or weighted) order: the first layer takes the first ones.
    Returns the path of the JSON description.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob(f"{name}-*.pnz")):
        # remove only the layers of this same cloud (name-0.pnz, name-1.pnz, ...)
        if old.stem[len(name) + 1:].isdigit():
            old.unlink()

    pos = np.asarray(pos, dtype=np.float64)
    mn = pos.min(0)
    size = np.maximum(pos.max(0) - mn, 1e-6)
    q = np.clip(np.round((pos - mn) / size * MAX), 0, MAX).astype(np.uint32)
    c8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)

    described = []
    start = 0
    total_kb = 0.0
    for k, n in enumerate(layers):
        end = min(len(q), start + n)
        if end <= start:
            break
        qs, cs = q[start:end], c8[start:end]
        order = np.argsort(_morton(qs), kind="stable")
        qs, cs = qs[order], cs[order]
        packed = (qs[:, 0] | (qs[:, 1] << 11) | (qs[:, 2] << 21)).astype("<u4")
        data = gzip.compress(packed.tobytes() + cs.tobytes(), compresslevel=9, mtime=0)
        file = f"{name}-{k}.pnz"
        (out_dir / file).write_bytes(data)
        kb = len(data) / 1024
        total_kb += kb
        described.append({"file": file, "count": int(end - start), "kb": round(kb)})
        if verbose:
            print(f"    layer {k}: {end - start:,} points, {kb:,.0f} KB")
        start = end

    info = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "count": int(start),
        "min": [round(float(v), 4) for v in mn],
        "size": [round(float(v), 4) for v in size],
        "colors": "rgb",
        "layers": described,
    }
    if viewpoint is not None:
        info["viewpoint"] = [round(float(v), 3) for v in viewpoint]
    if extra:
        info.update(extra)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    if verbose:
        print(f"Done: {name}  {start:,} points in {len(described)} layers, {total_kb:,.0f} KB in total  "
              f"(footprint {size[0]:.1f} x {size[2]:.1f} m, height {size[1]:.1f} m)")
    return path


def read_info(json_path: Path | str) -> dict:
    """Read and check a cloud description."""
    info = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if info.get("format") != FORMAT_NAME or info.get("version") != FORMAT_VERSION:
        raise ValueError(f"{json_path}: not a scanveil v{FORMAT_VERSION} cloud")
    return info


def read_layers(json_path: Path | str, max_layers: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Decode a cloud back into positions (N, 3, metres, viewer axes) and colours (N, 3, uint8).
    The positions are the quantised ones: error up to half a step (size / 2047 or size / 1023 on y).
    """
    json_path = Path(json_path)
    info = read_info(json_path)
    mn = np.asarray(info["min"], dtype=np.float64)
    size = np.asarray(info["size"], dtype=np.float64)
    pos, col = [], []
    for layer in info["layers"][:max_layers]:
        raw = gzip.decompress((json_path.parent / layer["file"]).read_bytes())
        n = layer["count"]
        if len(raw) < n * 7:
            raise ValueError(f"{layer['file']}: truncated layer")
        v = np.frombuffer(raw[: 4 * n], "<u4")
        q = np.stack([v & 0x7FF, (v >> 11) & 0x3FF, (v >> 21) & 0x7FF], 1).astype(np.float64)
        pos.append(mn + q / MAX * size)
        col.append(np.frombuffer(raw[4 * n: 7 * n], np.uint8).reshape(-1, 3))
    return np.concatenate(pos), np.concatenate(col)


def viewer_to_world(pos: np.ndarray) -> np.ndarray:
    """Viewer axes (x right, y up, z depth) -> local world axes (x, y in plan, z up)."""
    return np.stack([pos[:, 0], pos[:, 2], pos[:, 1]], 1)


def world_to_viewer(xyz: np.ndarray) -> np.ndarray:
    """Local world axes (x, y in plan, z up) -> viewer axes (x right, y up, z depth)."""
    return np.stack([xyz[:, 0], xyz[:, 2], xyz[:, 1]], 1)


def parse_layers(text: str) -> list[int]:
    """'250000,750000,1000000' -> [250000, 750000, 1000000]."""
    layers = [int(v) for v in text.split(",") if v.strip()]
    if not layers or any(v <= 0 for v in layers):
        raise ValueError("layers must be positive point counts separated by commas")
    return layers
