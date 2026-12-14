"""Command line: ``scanveil <command> ...`` (run ``scanveil <command> --help`` for the options)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .format import parse_layers


def _xy(text: str | None):
    if text is None:
        return None
    x, y = (float(v) for v in text.split(","))
    return (x, y)


def _rotate(text: str):
    return text if text in ("auto", "none") else float(text)


def _size(text: str) -> tuple[int, int]:
    w, h = (int(v) for v in text.lower().split("x"))
    return w, h


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scanveil",
        description="Publish laser-scan point clouds on the web without revealing where they were taken.")
    ap.add_argument("--version", action="version", version=f"scanveil {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    rot_help = "plan rotation: auto (long side along x, hides north), none, or degrees"

    p = sub.add_parser("las", help="LAS/LAZ file -> web layers")
    p.add_argument("source", help=".las or .laz file (never modified)")
    p.add_argument("name", help="output name, e.g. bridge")
    p.add_argument("-o", "--out", default=".", help="output folder (default: current folder)")
    p.add_argument("--layers", default="250000,750000,1000000",
                   help="points per layer, comma separated; the first one loads first (default: %(default)s)")
    p.add_argument("--rotate", default="auto", type=_rotate, help=rot_help)
    p.add_argument("--seed", type=int, default=7, help="random seed: same input, same output")

    p = sub.add_parser("e57", help="multi-scan E57 file -> web layers, one cloud per disconnected zone")
    p.add_argument("source", help=".e57 file (never modified)")
    p.add_argument("name", help="output name; zones become <name>-1, <name>-2, ...")
    p.add_argument("-o", "--out", default=".", help="output folder (default: current folder)")
    p.add_argument("--layers", default="300000,700000,1000000", help="points per layer (default: %(default)s)")
    p.add_argument("--zone", type=int, default=None, help="only this zone (1 = the largest), written as <name>")
    p.add_argument("--read", type=int, default=4_000_000, help="points read from the file before choosing")
    p.add_argument("--view", choices=["station", "centre", "point"], default="station",
                   help="viewpoint: best scan station (default), centre of the zone, or --at position")
    p.add_argument("--at", default=None,
                   help="X,Y in the file's coordinates: with --view station the closest station, with "
                        "--view point the position itself (used to choose, never written out)")
    p.add_argument("--eye-height", type=float, default=1.7, help="eye height above ground for centre/point")
    p.add_argument("--dense-near-view", action="store_true",
                   help="more points close to the viewpoint, fewer on the ground")
    p.add_argument("--rotate", default="auto", type=_rotate, help=rot_help)
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("demo", help="synthetic process plant, scanned by simulated stations")
    p.add_argument("name", nargs="?", default="plant")
    p.add_argument("-o", "--out", default=".", help="output folder (default: current folder)")
    p.add_argument("--layers", default="300000,700000,1000000", help="points per layer (default: %(default)s)")
    p.add_argument("--density", type=float, default=6000, help="surface points per m² before visibility")
    p.add_argument("--step", type=float, default=0.06, help="angular step of the simulated scan, degrees")
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("plan", help="top view with a 10 m grid, to choose camera positions")
    p.add_argument("cloud", help="<name>.json written by las / e57 / demo")
    p.add_argument("image", help="output .png")
    p.add_argument("--px-per-m", type=int, default=4)

    p = sub.add_parser("frame", help="one still image from a camera path (or a default view)")
    p.add_argument("cloud", help="<name>.json")
    p.add_argument("image", help="output .png or .jpg")
    p.add_argument("--path", default=None, help="camera path .json (see examples/)")
    p.add_argument("--t", type=float, default=0.0, help="time along the path, 0 to 1")
    p.add_argument("--size", default="1600x900", type=_size, help="WxH in pixels (default: %(default)s)")

    p = sub.add_parser("video", help="fly-through MP4 along a camera path")
    p.add_argument("cloud", help="<name>.json")
    p.add_argument("video", help="output .mp4")
    p.add_argument("--path", default=None, help="camera path .json (default: a simple arc around the cloud)")
    p.add_argument("--size", default="1920x1080", type=_size, help="WxH, e.g. 1080x1920 for vertical")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=None, help="overrides the path's duration")
    p.add_argument("--crf", type=int, default=20, help="H.264 quality, lower = better and larger")
    p.add_argument("--workers", type=int, default=None, help="frames rendered in parallel (memory!)")
    p.add_argument("--keep-frames", action="store_true", help="keep the PNG frames")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.command == "las":
            from .las import prepare_las
            prepare_las(a.source, a.out, a.name, parse_layers(a.layers), rotate=a.rotate, seed=a.seed)
        elif a.command == "e57":
            try:
                from .e57 import prepare_e57
                import pye57  # noqa: F401
            except ImportError:
                raise SystemExit("E57 support needs pye57:  pip install scanveil[e57]")
            prepare_e57(a.source, a.out, a.name, parse_layers(a.layers), zone=a.zone, read_points=a.read,
                        view=a.view, view_xy=_xy(a.at), eye_height=a.eye_height,
                        dense_near_view=a.dense_near_view, rotate=a.rotate, seed=a.seed)
        elif a.command == "demo":
            from .synthetic import generate_plant
            generate_plant(a.out, a.name, parse_layers(a.layers), density=a.density, step_deg=a.step,
                           seed=a.seed)
        elif a.command == "plan":
            from .video import load_cloud, plan_image
            plan_image(*load_cloud(a.cloud), a.image, px_per_m=a.px_per_m)
        elif a.command == "frame":
            from .video import _render_options, camera, default_path, load_cloud, load_path, render_frame
            path = load_path(a.path) if a.path else default_path(a.cloud)
            xyz, col = load_cloud(a.cloud)
            eye, target = camera(path, a.t)
            W, H = a.size
            render_frame(xyz, col, eye, target, W, H, **_render_options(path)).save(a.image)
            print(f"Done: {a.image}")
        elif a.command == "video":
            from .video import default_path, load_path, render_video
            path = load_path(a.path) if a.path else default_path(a.cloud)
            W, H = a.size
            render_video(a.cloud, path, a.video, W, H, fps=a.fps, seconds=a.seconds, crf=a.crf,
                         workers=a.workers, keep_frames=a.keep_frames)
    except (FileNotFoundError, ValueError) as exc:
        print(f"scanveil: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
