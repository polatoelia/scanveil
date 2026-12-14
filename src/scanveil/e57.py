"""
E57 files with several registered scans -> scanveil layered format.

Besides the points, an E57 file knows where each scan station stood. scanveil uses that to pick a natural
viewpoint: the browser can then show the scene "from the inside", like someone standing at the station and
turning around.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from .anonymize import colours_from_intensity, inlier_mask, to_8bit, veil
from .format import uniform_sample, write_layers

ANALYSIS_POINTS = 4_000_000  # points read in total to find the zones
ZONE_CELL = 2.0  # metres, plan grid used to split disconnected zones


def read_e57_sample(src: Path | str, share: float, rng: np.random.Generator, verbose: bool = True):
    """
    Read a random ``share`` of the points of every scan, already registered (transformed) as in the file.
    Returns (xyz, colours 0-255, station positions).
    """
    import pye57

    e = pye57.E57(str(src))
    xs, cs, stations = [], [], []
    for i in range(e.scan_count):
        h = e.get_header(i)
        stations.append(np.array(h.translation, dtype=np.float64))
        d = e.read_scan(i, colors=True, intensity=True, ignore_missing_fields=True, transform=True)
        n = len(d["cartesianX"])
        m = rng.random(n) < share
        xyz = np.stack([d["cartesianX"][m], d["cartesianY"][m], d["cartesianZ"][m]], 1).astype(np.float64)
        if "colorRed" in d:
            col = to_8bit(np.stack([d["colorRed"][m], d["colorGreen"][m], d["colorBlue"][m]], 1))
        else:
            col = colours_from_intensity(np.asarray(d["intensity"][m], dtype=np.float64))
        xs.append(xyz)
        cs.append(col)
        if verbose:
            print(f"  scan {i + 1}/{e.scan_count}: {n:,} points", flush=True)
    return np.concatenate(xs), np.concatenate(cs), np.array(stations)


def find_zones(xyz: np.ndarray, cell: float = ZONE_CELL, min_share: float = 0.05):
    """
    Split the cloud into zones that are disconnected in plan (e.g. two separate stretches of pipe rack).
    Connected components on a plan grid, 8-neighbourhood. Zones are numbered from the largest; zones with
    less than ``min_share`` of the points get -1. Returns (label per point, number of zones).
    """
    ij = np.floor(xyz[:, :2] / cell).astype(np.int64)
    ij -= ij.min(0)
    width = 1_000_003
    key = ij[:, 0] * width + ij[:, 1]
    cells, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    occupied = {int(k): idx for idx, k in enumerate(cells)}
    label = np.full(len(cells), -1, dtype=np.int64)
    sizes = []
    for start in range(len(cells)):
        if label[start] >= 0:
            continue
        g = len(sizes)
        label[start] = g
        queue = deque([start])
        total = 0
        while queue:
            c = queue.popleft()
            total += counts[c]
            ci, cj = divmod(int(cells[c]), width)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    v = occupied.get((ci + di) * width + (cj + dj))
                    if v is not None and label[v] < 0:
                        label[v] = g
                        queue.append(v)
        sizes.append(total)
    per_point = label[inverse.ravel()]
    renumber = np.full(len(sizes), -1, dtype=np.int64)
    k = 0
    for g in np.argsort(sizes)[::-1]:
        if sizes[g] >= min_share * len(xyz):
            renumber[g] = k
            k += 1
    return renumber[per_point], k


def ground_height(xyz: np.ndarray, xy, radii=(1.5, 3.0, 6.0), percentile: float = 4) -> float:
    """Ground height around a plan position: a low percentile of the nearby points."""
    for r in radii:
        near = np.hypot(xyz[:, 0] - xy[0], xyz[:, 1] - xy[1]) < r
        if np.count_nonzero(near) > 200:
            return float(np.percentile(xyz[near, 2], percentile))
    return float(np.percentile(xyz[:, 2], 3))


def viewpoint_at(xyz: np.ndarray, xy, eye_height: float = 1.7) -> np.ndarray:
    """Viewpoint at a plan position, with the eyes ``eye_height`` metres above the local ground."""
    xy = np.asarray(xy, dtype=np.float64)
    return np.array([xy[0], xy[1], ground_height(xyz, xy) + eye_height])


def viewpoint_centre(xyz: np.ndarray, eye_height: float = 1.7) -> np.ndarray:
    """Viewpoint at the median plan position (stays inside the scanned area even for L-shaped zones)."""
    c = np.median(xyz[:, :2], axis=0)
    ground = ground_height(xyz, c, radii=(2.0, 4.0, 8.0, 16.0), percentile=3)
    return np.array([c[0], c[1], ground + eye_height])


def best_station(xyz: np.ndarray, stations: np.ndarray, rng: np.random.Generator, verbose: bool = True):
    """
    The station to "look around" from: structures in every direction (8 sectors, 3 to 25 m away) and no
    obstacle right against the eyes. Score = second-poorest sector / (1 + close obstacles / 200).
    """
    sample = xyz[rng.choice(len(xyz), min(len(xyz), 1_000_000), replace=False)]
    best, best_score = stations[0], -1.0
    scores = []
    for s in stations:
        d = sample - s
        horiz = np.hypot(d[:, 0], d[:, 1])
        close = np.count_nonzero((horiz < 1.2) & (np.abs(d[:, 2]) < 1.0))
        m = (horiz > 3) & (horiz < 25)
        sector = ((np.arctan2(d[m, 1], d[m, 0]) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
        count = np.bincount(sector, minlength=8).astype(float)
        score = float(np.sort(count)[1]) / (1.0 + close / 200.0)
        scores.append((score, close, s))
        if score > best_score:
            best, best_score = s, score
    if verbose:
        for score, close, _ in sorted(scores, key=lambda t: -t[0])[:3]:
            print(f"    station score {score:.0f}, close obstacles {close}")
    return best


def prepare_e57(src: Path | str, out_dir: Path | str, name: str, layers: list[int], zone: int | None = None,
                read_points: int = ANALYSIS_POINTS, view: str = "station", view_xy=None,
                eye_height: float = 1.7, dense_near_view: bool = False, rotate: str | float = "auto",
                seed: int = 7) -> list[Path]:
    """
    Prepare a multi-scan E57 for the web. One output cloud per disconnected zone (``<name>-1``, ``<name>-2``,
    ...), or only ``zone`` (1 = the largest), written as ``<name>``.

    ``view``: "station" (best scan station of the zone, or the one closest to ``view_xy``), "centre" (middle
    of the zone at eye height) or "point" (``view_xy`` at eye height). ``view_xy`` is in the file's
    coordinates; it is only used to choose, and is never written out.
    """
    import pye57

    src = Path(src)
    if not src.is_file():
        raise FileNotFoundError(src)
    rng = np.random.default_rng(seed)
    e = pye57.E57(str(src))
    total = sum(e.get_header(i).point_count for i in range(e.scan_count))
    print(f"{src.name}: {e.scan_count} scans, {total:,} points")
    share = min(1.0, max(read_points, sum(layers) * 4) / max(total, 1))
    xyz, col, stations = read_e57_sample(src, share, rng)

    labels, n_zones = find_zones(xyz)
    print(f"Zones found: {n_zones}")
    written = []
    for k in range(n_zones):
        if zone is not None and k + 1 != zone:
            continue
        m = labels == k
        z_xyz, z_col = xyz[m], col[m]
        mn, mx = z_xyz.min(0), z_xyz.max(0)
        inside = np.all((stations[:, :2] >= mn[:2]) & (stations[:, :2] <= mx[:2]), axis=1)
        candidates = stations[inside] if inside.any() else stations
        if view == "point":
            vp = viewpoint_at(z_xyz, view_xy, eye_height)
        elif view == "centre":
            vp = viewpoint_centre(z_xyz, eye_height)
        elif view_xy is not None:
            vp = candidates[np.argmin(np.linalg.norm(candidates[:, :2] - np.asarray(view_xy), axis=1))]
        else:
            vp = best_station(z_xyz, candidates, rng)
        print(f"Zone {k + 1}: {m.sum():,} points read, {int(inside.sum())} stations")

        keep = inlier_mask(z_xyz)
        z_xyz, z_col = z_xyz[keep], z_col[keep]
        chosen = uniform_sample(z_xyz, sum(layers), rng, viewpoint=vp if dense_near_view else None,
                                sparse_ground=dense_near_view)
        z_xyz, z_col = z_xyz[chosen], z_col[chosen]
        pos, vp_viewer = veil(z_xyz, viewpoint=vp, rotate=rotate)
        out_name = name if zone is not None else f"{name}-{k + 1}"
        written.append(write_layers(out_dir, out_name, pos, z_col, layers, viewpoint=vp_viewer))
    return written
