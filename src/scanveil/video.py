"""
Fly-through videos and still frames rendered from a prepared cloud, on the CPU (no GPU, no 3D software).

Each frame: perspective projection with a depth buffer (near points hide far ones), point splats that grow
when the camera gets close, edge shading on depth (in the spirit of Eye-Dome Lighting) and a light fog in the
distance. The camera follows key positions ("eye") and key aim points ("target"), joined by a smooth curve.
Videos are encoded with the ffmpeg binary bundled in imageio-ffmpeg: nothing else to install.

Coordinates used by camera paths: metres, x and y in plan from the centre of the cloud, z above the ground.
Use ``scanveil plan`` to get a top view with a 10 m grid and pick positions on it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .format import read_info, read_layers, viewer_to_world

BACKGROUND = np.array([14, 17, 22], dtype=np.float32)


def _pillow():
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("Rendering needs Pillow:  pip install scanveil[video]") from exc
    return Image, ImageDraw


# ───────────────────────────── cloud ─────────────────────────────


def load_cloud(json_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """A prepared cloud in world axes (float32 metres, z = 0 on the ground) and its colours (uint8)."""
    pos, col = read_layers(json_path)
    xyz = viewer_to_world(pos)
    xyz[:, 2] -= np.percentile(xyz[:, 2], 2)
    return xyz.astype(np.float32), np.ascontiguousarray(col, dtype=np.uint8)


# ───────────────────────────── rendering ─────────────────────────────


def render_frame(xyz, col, eye, target, W, H, fov=70.0, supersample=2, spacing=0.03, fog=180.0, light=1.0,
                 background=BACKGROUND):
    """
    One frame seen from ``eye`` towards ``target``; ``fov`` = horizontal field of view in degrees.
    ``supersample``: draw larger and shrink (no flickering points). ``spacing``: typical distance between
    points (m), so points near the camera become larger splats instead of leaving holes.
    Returns a Pillow image.
    """
    Image, _ = _pillow()
    Wg, Hg = W * supersample, H * supersample
    eye = np.asarray(eye, np.float32)
    f = np.asarray(target, np.float32) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, np.array([0, 0, 1], np.float32))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    focal = (Wg / 2) / np.tan(np.radians(fov) / 2)

    q = xyz - eye
    zc = q @ f
    ok = zc > 0.3
    # quick rejection of everything outside the frame (with a margin)
    xr = q[ok] @ r
    yu = q[ok] @ u
    z_ = zc[ok]
    inside = (np.abs(xr) < z_ * (Wg / 2 + 4) / focal) & (np.abs(yu) < z_ * (Hg / 2 + 4) / focal)
    idx = np.flatnonzero(ok)[inside]
    xr, yu, z_ = xr[inside], yu[inside], z_[inside]
    c = np.asarray(col[idx], np.float32)

    px = Wg / 2 + focal * xr / z_
    py = Hg / 2 - focal * yu / z_
    side = np.clip(np.ceil(focal * spacing / z_), 1, 6).astype(np.int8)

    zbuf = np.full(Wg * Hg, np.inf, np.float32)
    cand_i, cand_z, cand_k = [], [], []
    for s in np.unique(side):
        m = np.flatnonzero(side == s)
        u0 = (px[m] - (s - 1) / 2).astype(np.int32)
        v0 = (py[m] - (s - 1) / 2).astype(np.int32)
        for du in range(s):
            for dv in range(s):
                uu, vv = u0 + du, v0 + dv
                k = (uu >= 0) & (uu < Wg) & (vv >= 0) & (vv < Hg)
                cand_i.append(vv[k] * Wg + uu[k])
                cand_z.append(z_[m][k])
                cand_k.append(m[k])
    rgb = np.zeros((Wg * Hg, 3), np.float32)
    if cand_i:
        ci, cz, ck = np.concatenate(cand_i), np.concatenate(cand_z), np.concatenate(cand_k)
        np.minimum.at(zbuf, ci, cz)
        wins = cz <= zbuf[ci]
        rgb[ci[wins]] = c[ck[wins]]
    depth = zbuf.reshape(Hg, Wg)
    rgb = rgb.reshape(Hg, Wg, 3)

    # edge shading on log-depth: darkens outlines where an object stands in front of another
    full = np.isfinite(depth)
    ld = np.where(full, np.log2(np.maximum(depth, 0.1)), 0.0)
    shade = np.zeros_like(ld)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        nb = np.roll(np.roll(ld, dy * supersample, 0), dx * supersample, 1)
        nb_full = np.roll(np.roll(full, dy * supersample, 0), dx * supersample, 1)
        shade += np.where(nb_full, np.maximum(0, ld - nb), 1.0)
    edge = np.exp(-4.0 * shade / 8)
    haze = np.exp(-np.where(full, depth, 1e9) / fog)
    k = np.where(full, (0.62 + 0.38 * edge) * (0.55 + 0.45 * haze), 0.0)[..., None]
    bright = 255.0 * np.clip(rgb / 255.0, 0, 1) ** 0.8 * 1.08 * light
    bg = np.asarray(background, np.float32)
    img = bg * (1 - np.minimum(1, k * 1.4)) + bright * k
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    return im.reduce(supersample) if supersample > 1 else im


def plan_image(xyz, col, out: Path | str, px_per_m: int = 4, background=BACKGROUND) -> Path:
    """Top view (highest point wins) with a 10 m grid, labelled every 50 m: to choose camera paths."""
    Image, ImageDraw = _pillow()
    step = max(1, len(xyz) // 6_000_000)
    p, c = np.asarray(xyz[::step]), np.asarray(col[::step])
    mn, mx = p.min(0), p.max(0)
    W, H = int((mx[0] - mn[0]) * px_per_m) + 1, int((mx[1] - mn[1]) * px_per_m) + 1
    u = ((p[:, 0] - mn[0]) * px_per_m).astype(int)
    v = ((mx[1] - p[:, 1]) * px_per_m).astype(int)
    o = np.argsort(p[:, 2])  # higher points drawn last
    img = np.tile(np.asarray(background, np.float32), (H, W, 1))
    img[v[o], u[o]] = c[o]
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    minor, major = (70, 80, 95), (235, 200, 80)
    for x in range(int(np.ceil(mn[0] / 10)) * 10, int(mx[0]) + 1, 10):
        X = (x - mn[0]) * px_per_m
        d.line([(X, 0), (X, H)], fill=major if x % 50 == 0 else minor, width=1)
        d.text((X + 3, 3), f"x {x}", fill=major)
    for y in range(int(np.ceil(mn[1] / 10)) * 10, int(mx[1]) + 1, 10):
        Y = (mx[1] - y) * px_per_m
        d.line([(0, Y), (W, Y)], fill=major if y % 50 == 0 else minor, width=1)
        d.text((3, Y + 3), f"y {y}", fill=major)
    out = Path(out)
    im.save(out)
    print(f"{out}  ({W} x {H} px), x {mn[0]:.0f}..{mx[0]:.0f}, y {mn[1]:.0f}..{mx[1]:.0f}, "
          f"z {mn[2]:.0f}..{mx[2]:.0f} m")
    return out


# ───────────────────────────── camera paths ─────────────────────────────


def smoothstep(t: float) -> float:
    return t * t * (3 - 2 * t)


def catmull_rom(P, t: float) -> np.ndarray:
    """Smooth curve through the points P (k x 3); t from 0 to 1 along the whole path."""
    P = np.asarray(P, float)
    if len(P) == 1:
        return P[0]
    n = len(P) - 1
    s = min(t * n, n - 1e-9)
    i = int(s)
    a = s - i
    p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, n)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * a + (2 * p0 - 5 * p1 + 4 * p2 - p3) * a * a
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * a ** 3)


def camera(path: dict, t: float):
    """Eye and target at time t (0-1), with gentle start and stop unless ``"smooth": false``."""
    tt = smoothstep(t) if path.get("smooth", True) else t
    return catmull_rom(path["eye"], tt), catmull_rom(path["target"], tt)


def load_path(path_file: Path | str) -> dict:
    path = json.loads(Path(path_file).read_text(encoding="utf-8"))
    for key in ("eye", "target"):
        if not path.get(key):
            raise ValueError(f"{path_file}: '{key}' needs at least one [x, y, z] position")
    return path


def _render_options(path: dict) -> dict:
    return {"fov": path.get("fov", 70), "spacing": path.get("spacing", 0.03), "fog": path.get("fog", 180),
            "light": path.get("light", 1.0)}


# ───────────────────────────── video ─────────────────────────────

_CACHE: dict = {}


def _render_one(args):
    cache_dir, path, i, n, W, H, ss, frames_dir = args
    if cache_dir not in _CACHE:
        _CACHE[cache_dir] = (np.load(Path(cache_dir) / "xyz.npy"), np.load(Path(cache_dir) / "col.npy"))
    xyz, col = _CACHE[cache_dir]
    eye, target = camera(path, i / max(1, n - 1))
    im = render_frame(xyz, col, eye, target, W, H, supersample=ss, **_render_options(path))
    im.save(Path(frames_dir) / f"f{i:04d}.png")
    return i


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("Videos need imageio-ffmpeg:  pip install scanveil[video]") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def render_video(cloud_json: Path | str, path: dict, out: Path | str, W: int = 1920, H: int = 1080,
                 fps: int = 30, seconds: float | None = None, supersample: int = 2, crf: int = 20,
                 workers: int | None = None, keep_frames: bool = False) -> Path:
    """Render every frame in parallel, then encode an H.264 MP4 without audio and without metadata."""
    out = Path(out)
    work = out.parent / f".{out.stem}-frames"
    cache = work / "cloud"
    cache.mkdir(parents=True, exist_ok=True)
    xyz, col = load_cloud(cloud_json)
    np.save(cache / "xyz.npy", xyz)
    np.save(cache / "col.npy", col)
    for old in work.glob("f*.png"):
        old.unlink()

    n = int(round(fps * (seconds or path.get("seconds", 12))))
    workers = workers or max(1, min(8, (os.cpu_count() or 4) - 2))
    t0 = time.time()
    args = [(str(cache), path, i, n, W, H, supersample, str(work)) for i in range(n)]
    with ProcessPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(_render_one, args, chunksize=max(1, n // (workers * 4)))):
            if k % 20 == 0:
                print(f"  frame {k + 1}/{n}  ({time.time() - t0:.0f} s)", flush=True)
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(work / "f%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow",
           "-map_metadata", "-1", "-movflags", "+faststart", "-an", str(out)]
    subprocess.run(cmd, check=True)
    if not keep_frames:
        shutil.rmtree(work, ignore_errors=True)
    print(f"Done: {out}  ({out.stat().st_size // 1024:,} KB, {time.time() - t0:.0f} s)")
    return out


def default_path(cloud_json: Path | str) -> dict:
    """A simple orbit-like path around the cloud, when no camera path is given."""
    info = read_info(cloud_json)
    sx, sh, sy = info["size"]
    r = 0.75 * max(sx, sy)
    h = max(4.0, 0.9 * sh)
    eye = [[r * np.cos(a), r * np.sin(a), h] for a in np.radians([-110, -80, -50, -20])]
    target = [[0.0, 0.0, 0.3 * sh]] * 2
    return {"eye": eye, "target": target, "fov": 60, "seconds": 10}
