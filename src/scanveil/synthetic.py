"""
A synthetic process plant, "scanned" by simulated laser stations. No real survey data involved.

Useful as demo content and as test data: a header pipe with valves, pumps, a two-level pipe rack, a walkway
with stairs, a vertical tank with a caged ladder, light poles.

To look like a real terrestrial laser scan:
- surfaces are sampled densely, then "seen" from 18 simulated stations: only points visible from at least one
  station survive (shadows behind pipes and beams, a blind cone under each tripod);
- 2 mm noise and a circular crop, like real registered scans.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .format import uniform_sample, world_to_viewer, write_layers

BASE_COLOUR = np.array([196, 212, 226], dtype=np.float64)  # light steel
Z = np.array([0.0, 0.0, 1.0])


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def perpendicular_basis(a):
    a = unit(a)
    ref = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
    u = unit(np.cross(a, ref))
    return u, np.cross(a, u)


class Plant:
    """Collects surface points; ``density`` = points per m² before the visibility check."""

    def __init__(self, rng: np.random.Generator, density: float):
        self.rng = rng
        self.density = density
        self.parts = []

    def n(self, area):
        return max(6, int(area * self.density))

    def add(self, pts):
        self.parts.append(np.asarray(pts, dtype=np.float64))

    def points(self):
        return np.concatenate(self.parts)

    # ------------------------------------------------------------------ primitives
    def cylinder(self, p0, p1, r, caps=False):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        length = np.linalg.norm(p1 - p0)
        if length < 1e-6:
            return
        a = (p1 - p0) / length
        u, v = perpendicular_basis(a)
        n = self.n(2 * np.pi * r * length)
        t = self.rng.random(n) * length
        th = self.rng.random(n) * 2 * np.pi
        self.add(p0 + t[:, None] * a + r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v))
        if caps:
            self.disc(p0, a, r)
            self.disc(p1, a, r)

    def disc(self, c, normal, r1, r0=0.0):
        u, v = perpendicular_basis(normal)
        n = self.n(np.pi * (r1**2 - r0**2))
        rr = np.sqrt(self.rng.uniform(r0**2, r1**2, n))
        th = self.rng.random(n) * 2 * np.pi
        self.add(np.asarray(c, float) + rr[:, None] * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v))

    def torus(self, c, normal, R, r, phi0=0.0, phi1=2 * np.pi, u=None):
        w = unit(normal)
        if u is None:
            u, v = perpendicular_basis(w)
        else:
            u = unit(u)
            v = np.cross(w, u)
        n = self.n(2 * np.pi * r * R * (phi1 - phi0))
        phi = phi0 + self.rng.random(n) * (phi1 - phi0)
        psi = self.rng.random(n) * 2 * np.pi
        rad = np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v
        self.add(np.asarray(c, float) + (R + r * np.cos(psi))[:, None] * rad + (r * np.sin(psi))[:, None] * w)

    def cuboid(self, c, e1, e2, e3):
        """Surface of a box given its centre and three half-axis vectors."""
        c = np.asarray(c, float)
        E = [np.asarray(e, float) for e in (e1, e2, e3)]
        for i in range(3):
            j, k = [x for x in range(3) if x != i]
            area = 4 * np.linalg.norm(E[j]) * np.linalg.norm(E[k])
            for s in (-1, 1):
                n = self.n(area)
                a = self.rng.uniform(-1, 1, n)
                b = self.rng.uniform(-1, 1, n)
                self.add(c + s * E[i] + a[:, None] * E[j] + b[:, None] * E[k])

    def box(self, x0, x1, y0, y1, z0, z1):
        self.cuboid([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
                    [(x1 - x0) / 2, 0, 0], [0, (y1 - y0) / 2, 0], [0, 0, (z1 - z0) / 2])

    def ground(self, x0, x1, y0, y1, z, roughness=0.0):
        n = self.n((x1 - x0) * (y1 - y0))
        x = self.rng.uniform(x0, x1, n)
        y = self.rng.uniform(y0, y1, n)
        zz = z + (self.rng.normal(0, roughness, n) if roughness else 0.0)
        self.add(np.stack([x, y, np.broadcast_to(zz, (n,))], 1))

    # ------------------------------------------------------------------ components
    def h_beam(self, p0, p1, h=0.3, b=0.3, up=(0, 0, 1)):
        """H-section beam between two points; ``up`` = direction of the web."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        length = np.linalg.norm(p1 - p0)
        a = (p1 - p0) / length
        s = np.asarray(up, float)
        s = unit(s - a * np.dot(s, a))
        side = np.cross(a, s)
        c, ea = (p0 + p1) / 2, a * length / 2
        tf, tw = 0.016, 0.01
        for sign in (-1, 1):
            self.cuboid(c + s * sign * (h / 2 - tf / 2), ea, side * b / 2, s * tf / 2)
        self.cuboid(c, ea, side * tw / 2, s * (h / 2 - tf))

    def elbow(self, P, a, b, R, r):
        th = np.arccos(np.clip(np.dot(a, b), -1, 1))
        tl = R * np.tan(th / 2)
        nrm = unit(b - np.dot(a, b) * a)
        C = P - a * tl + nrm * R
        bi = np.cross(a, nrm)
        n = self.n(2 * np.pi * r * R * th)
        phi = self.rng.random(n) * th
        psi = self.rng.random(n) * 2 * np.pi
        n1 = -np.cos(phi)[:, None] * nrm + np.sin(phi)[:, None] * a
        self.add(C + R * n1 + r * (np.cos(psi)[:, None] * n1 + np.sin(psi)[:, None] * bi))

    def pipe(self, points, r, bend_radius=None):
        """Pipe along a polyline, with long-radius elbows at the corners."""
        P = [np.asarray(p, float) for p in points]
        R = bend_radius or max(3 * r, 0.15)
        for i in range(len(P) - 1):
            if np.linalg.norm(P[i + 1] - P[i]) < 1e-6:
                raise ValueError(f"pipe: points {i} and {i + 1} coincide")
        tl = [0.0] * len(P)
        for i in range(1, len(P) - 1):
            a, b = unit(P[i] - P[i - 1]), unit(P[i + 1] - P[i])
            th = np.arccos(np.clip(np.dot(a, b), -1, 1))
            tl[i] = R * np.tan(th / 2) if th > 1e-3 else 0.0
        for i in range(len(P) - 1):
            if np.linalg.norm(P[i + 1] - P[i]) < tl[i] + tl[i + 1]:
                raise ValueError(f"pipe: segment {i} too short for its two elbows")
            a = unit(P[i + 1] - P[i])
            self.cylinder(P[i] + a * tl[i], P[i + 1] - a * tl[i + 1], r)
        for i in range(1, len(P) - 1):
            if tl[i] > 0:
                self.elbow(P[i], unit(P[i] - P[i - 1]), unit(P[i + 1] - P[i]), R, r)

    def flange(self, c, axis, r):
        a = unit(axis)
        rf, s = r + max(0.05, 0.6 * r), max(0.03, 0.25 * r)
        c = np.asarray(c, float)
        self.cylinder(c - a * s / 2, c + a * s / 2, rf)
        self.disc(c - a * s / 2, a, rf, r)
        self.disc(c + a * s / 2, a, rf, r)

    def gate_valve(self, c, axis, r, up=(0, 0, 1)):
        """Flanged body, bonnet, stem and a three-spoke handwheel."""
        a = unit(axis)
        w = np.asarray(up, float)
        w = unit(w - a * np.dot(w, a))
        c = np.asarray(c, float)
        length = max(0.3, 3.2 * r)
        self.flange(c - a * length / 2, a, r)
        self.flange(c + a * length / 2, a, r)
        self.cylinder(c - a * length / 2, c + a * length / 2, r * 1.25)
        rc, hb = max(0.06, 0.75 * r), max(0.35, 4.5 * r)
        self.cylinder(c, c + w * hb, rc)
        self.flange(c + w * hb * 0.45, w, rc)
        self.disc(c + w * hb, w, rc)
        hs = max(0.15, 1.2 * r)
        self.cylinder(c + w * hb, c + w * (hb + hs), 0.02)
        cv, Rv = c + w * (hb + hs), max(0.15, 1.6 * r)
        self.torus(cv, w, Rv, 0.016)
        u, v = perpendicular_basis(w)
        for k in range(3):
            ang = 2 * np.pi * k / 3
            self.cylinder(cv, cv + (np.cos(ang) * u + np.sin(ang) * v) * Rv, 0.01)

    def check_valve(self, c, axis, r):
        a = unit(axis)
        c = np.asarray(c, float)
        length = max(0.3, 2.6 * r)
        self.flange(c - a * length / 2, a, r)
        self.flange(c + a * length / 2, a, r)
        self.cylinder(c - a * length / 2, c + a * length / 2, r * 1.5)
        u, _ = perpendicular_basis(a)
        self.cylinder(c, c + u * r * 1.9, r * 0.7, caps=True)

    def railing(self, p0, p1, h=1.1, spacing=1.5, toe_board=True):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        length = np.linalg.norm(p1 - p0)
        n = max(1, int(np.ceil(length / spacing)))
        for i in range(n + 1):
            q = p0 + (p1 - p0) * i / n
            self.cylinder(q, q + Z * h, 0.024)
        self.cylinder(p0 + Z * h, p1 + Z * h, 0.024)
        self.cylinder(p0 + Z * h * 0.5, p1 + Z * h * 0.5, 0.017)
        if toe_board:
            a = unit(p1 - p0)
            self.cuboid((p0 + p1) / 2 + Z * 0.05, a * length / 2, np.cross(Z, a) * 0.003, Z * 0.05)

    def stairs(self, base, direction, width, rise):
        """Stairs from ``base`` (on the ground, centred) climbing towards ``direction``."""
        d = unit([direction[0], direction[1], 0])
        side = np.cross(Z, d)
        base = np.asarray(base, float)
        steps = int(round(rise / 0.2))
        riser, tread = rise / steps, 0.25
        run = tread * steps
        for s in (-1, 1):
            q0 = base + side * s * (width / 2)
            q1 = q0 + d * run + Z * rise
            perp = unit(np.cross(side, q1 - q0))
            self.cuboid((q0 + q1) / 2 - perp * 0.1, (q1 - q0) / 2, side * 0.005, perp * 0.1)
            self.railing(q0, q1, spacing=1.3, toe_board=False)
        for i in range(1, steps + 1):
            c = base + d * (tread * (i - 0.5)) + Z * (riser * i - 0.015)
            self.cuboid(c, d * tread / 2, side * width / 2, Z * 0.015)

    def caged_ladder(self, base, out, h):
        """Vertical ladder with safety cage; ``out`` = direction from the wall towards the climber."""
        base = np.asarray(base, float)
        out = unit(out)
        side = np.cross(Z, out)
        for s in (-1, 1):
            self.cylinder(base + side * s * 0.225, base + side * s * 0.225 + Z * h, 0.025)
        for k in range(1, int(h / 0.3) + 1):
            q = base + Z * 0.3 * k
            self.cylinder(q - side * 0.225, q + side * 0.225, 0.012)
        cc = base + out * 0.36
        zz = 2.3
        while zz <= h + 1e-6:
            self.torus(cc + Z * zz, Z, 0.36, 0.012, -1.95, 1.95, u=out)
            zz += 0.9
        for ang in (-1.6, -0.8, 0.0, 0.8, 1.6):
            q = cc + (np.cos(ang) * out + np.sin(ang) * side) * 0.36
            self.cylinder(q + Z * 2.3, q + Z * h, 0.01)

    def tank(self, c, R, H):
        c = np.asarray(c, float)
        self.cylinder(c + Z * 0.3, c + Z * H, R)
        self.cylinder(c, c + Z * 0.3, R + 0.25)
        self.disc(c + Z * 0.3, Z, R + 0.25, R)
        n = self.n(1.084 * np.pi * R * R)  # 2:1 elliptical head
        zz = self.rng.random(n)
        th = self.rng.random(n) * 2 * np.pi
        rr = np.sqrt(1 - zz**2)
        self.add(c + np.stack([R * rr * np.cos(th), R * rr * np.sin(th), H + 0.5 * R * zz], 1))
        for zr in np.arange(1.5, H, 1.5):  # stiffening rings, visible as slight ridges
            self.torus(c + Z * zr, Z, R + 0.01, 0.015)

    def pump(self, x, y, z_axis=0.85):
        """Horizontal centrifugal pump with motor, shaft along -y, suction on the +y side."""
        self.box(x - 0.6, x + 0.6, y - 2.9, y + 0.1, 0.0, 0.3)  # concrete plinth
        self.box(x - 0.45, x + 0.45, y - 2.8, y, 0.3, 0.42)  # baseplate
        c = np.array([x, y - 0.35, z_axis])
        self.cylinder(c + [0, 0.175, 0], c - [0, 0.175, 0], 0.38, caps=True)  # volute
        self.cylinder(c - [0, 0.175, 0], c - [0, 0.65, 0], 0.12)  # bearing housing
        self.box(x - 0.15, x + 0.15, y - 1.45, y - 1.0, z_axis - 0.15, z_axis + 0.15)  # coupling guard
        m0, m1 = np.array([x, y - 1.45, z_axis]), np.array([x, y - 2.45, z_axis])
        self.cylinder(m0, m1, 0.3, caps=True)  # motor
        for k in range(10):  # cooling fins
            ang = 2 * np.pi * k / 10
            off = np.array([np.cos(ang), 0, np.sin(ang)]) * 0.31
            self.cylinder(m0 + off, m1 + off, 0.012)
        self.cylinder(m1, m1 - [0, 0.2, 0], 0.27, caps=True)  # fan cover
        self.box(x - 0.14, x + 0.14, y - 2.1, y - 1.75, z_axis + 0.3, z_axis + 0.5)  # terminal box
        self.box(x - 0.3, x + 0.3, y - 2.4, y - 1.5, 0.42, z_axis - 0.25)  # motor feet
        return c

    def light_pole(self, x, y, towards, h=9.0):
        b = np.array([x, y, 0.1])
        self.box(x - 0.25, x + 0.25, y - 0.25, y + 0.25, 0.1, 0.25)
        self.cylinder(b + Z * 0.25, b + Z * h, 0.085)
        d = unit([towards[0], towards[1], 0])
        top = b + Z * h
        self.cylinder(top, top + d * 1.3 + Z * 0.2, 0.04)
        lc = top + d * 1.55 + Z * 0.2
        self.cuboid(lc, d * 0.3, np.cross(Z, d) * 0.15, Z * 0.06)


def build_plant(rng: np.random.Generator, density: float) -> np.ndarray:
    """Sample the surfaces of the whole plant. Metres, z up, origin near the middle of the bund."""
    m = Plant(rng, density)
    crop = 17.6

    # ---- ground: concrete bund and the yard around it
    m.ground(-11, 11, -10, 3.5, 0.0, roughness=0.002)
    for (x0, x1, y0, y1) in ((-crop, crop, 3.5, crop), (-crop, crop, -crop, -10),
                             (-crop, -11, -10, 3.5), (11, crop, -10, 3.5)):
        m.ground(x0, x1, y0, y1, 0.1, roughness=0.008)
    for (x0, x1, y0, y1) in ((-11.2, 11.2, 3.5, 3.7), (-11.2, 11.2, -10.2, -10.0),
                             (-11.2, -11.0, -10.0, 3.5), (11.0, 11.2, -10.0, 3.5)):
        m.box(x0, x1, y0, y1, 0.0, 0.35)  # kerb
    m.box(-10.6, 10.6, -9.75, -9.45, -0.12, 0.0)  # drain channel
    m.ground(-10.6, 10.6, -9.75, -9.45, -0.12)

    # ---- main header (DN700) on saddles and sleepers
    yc, zc, rc = -2.0, 1.1, 0.35
    m.cylinder([-9.6, yc, zc], [9.6, yc, zc], rc)
    for xe, s in ((-9.6, -1), (9.6, 1)):
        m.flange([xe, yc, zc], [1, 0, 0], rc)
        m.disc([xe + s * 0.04, yc, zc], [1, 0, 0], rc + 0.21)
    for xs in (-8, -4, 0, 4, 8):
        m.box(xs - 0.25, xs + 0.25, yc - 0.7, yc + 0.7, 0.0, 0.55)
        m.box(xs - 0.12, xs + 0.12, yc - 0.32, yc + 0.32, 0.55, zc - rc + 0.04)

    # ---- two-level pipe rack along x (runs on beyond the crop, as in real scans)
    columns_x = (-15, -9, -3, 3, 9, 15)
    y_s, y_n = 5.0, 11.0
    for xc in columns_x:
        for yr in (y_s, y_n):
            m.box(xc - 0.35, xc + 0.35, yr - 0.35, yr + 0.35, 0.0, 0.4)
            m.h_beam([xc, yr, 0.4], [xc, yr, 7.0], up=(0, 1, 0))
        for zb in (3.85, 6.35):
            m.h_beam([xc, y_s, zb], [xc, y_n, zb])
    for yr in (y_s, y_n):
        for zb in (3.85, 6.35):
            m.h_beam([-17.5, yr, zb], [17.5, yr, zb], h=0.2, b=0.15)
        for (xa, xb) in ((-3, 3), (3, -3)):  # cross bracing in the middle bay
            p0, p1 = np.array([xa, yr, 0.5]), np.array([xb, yr, 3.7])
            a = unit(p1 - p0)
            m.cuboid((p0 + p1) / 2, (p1 - p0) / 2, np.array([0, 0.06, 0]), unit(np.cross(a, [0, 1, 0])) * 0.006)
    level1 = [(5.5, 0.30), (6.2, 0.20), (6.9, 0.15), (7.6, 0.15), (8.3, 0.12), (9.0, 0.10), (9.7, 0.08), (10.4, 0.08)]
    level2 = [(5.6, 0.20), (6.4, 0.15), (7.2, 0.12), (8.0, 0.10)]
    for (yp, r), zb in [(p, 4.0) for p in level1] + [(p, 6.5) for p in level2]:
        zp = zb + 0.1 + r
        m.cylinder([-17.5, yp, zp], [17.5, yp, zp], r)
        for xc in columns_x:  # pipe shoes
            m.box(xc - 0.12, xc + 0.12, yp - 0.05, yp + 0.05, zb, zb + 0.1 + 0.02)
        for xf in (-12.0, 6.0):  # flange pairs along the lines
            m.flange([xf + yp * 0.3, yp, zp], [1, 0, 0], r)
    m.box(-17.5, 17.5, 9.4, 10.4, 6.5, 6.52)  # cable tray on the upper level
    for yw in (9.4, 10.4):
        m.box(-17.5, 17.5, yw - 0.005, yw + 0.005, 6.5, 6.62)

    # ---- risers from the header to the rack, each with a gate valve facing the walkway
    for xs, k in [(-7.5, 0), (-4.5, 1), (-1.5, 2), (1.5, 3), (4.5, 4), (7.5, 5)]:
        yk, _ = level1[k]
        r = 0.15
        m.flange([xs, yc, 1.75], Z, r)
        m.gate_valve([xs, yc, 2.15], Z, r, up=(0, -1, 0))
        m.pipe([[xs, yc, zc + rc - 0.02], [xs, yc, 2.9], [xs, yk, 2.9], [xs, yk, 4.1 - 0.01]], r)

    # ---- portal frames for the overhead lines
    for yp in (-5.2, 1.0, 3.2):
        for xp in (-9.3, 9.3):
            m.h_beam([xp, yp, 0.0], [xp, yp, 3.45], h=0.2, b=0.2, up=(0, 1, 0))
        m.h_beam([-9.3, yp, 2.675], [9.3, yp, 2.675], h=0.15, b=0.15)
        m.h_beam([-9.3, yp, 3.225], [9.3, yp, 3.225], h=0.15, b=0.15)

    # ---- three pumps on the south side: suction from the header, discharge up to the rack
    for xp, k in ((-6.0, 6), (0.0, 7), (6.0, 2)):
        c = m.pump(xp, -6.9)
        r = 0.12
        m.pipe([[xp, yc - rc + 0.02, 0.85], [xp, c[1] + 0.175, 0.85]], r)
        m.gate_valve([xp, -5.4, 0.85], [0, -1, 0], r)
        m.flange([xp, c[1] + 0.2, 0.85], [0, 1, 0], r)
        yk, _ = level1[k]
        rd = 0.1
        m.check_valve([xp, c[1], 1.55], Z, rd)
        m.gate_valve([xp, c[1], 2.05], Z, rd, up=(-1, 0, 0))
        m.pipe([[xp, c[1], c[2] + 0.38], [xp, c[1], 3.4], [xp, yk, 3.4], [xp, yk, 4.1 - 0.01]], rd)

    # ---- walkway above the valves, with railings and two stairs
    zw = 1.45
    m.box(-8.5, 8.5, -4.6, -3.0, zw - 0.04, zw)
    for yb in (-4.6, -3.0):
        m.box(-8.5, 8.5, yb - 0.005, yb + 0.005, zw - 0.2, zw)
        for xb in (-8.5, -3.0, 3.0, 8.5):  # posts kept clear of the pump suction lines (x = -6, 0, 6)
            m.box(xb - 0.075, xb + 0.075, yb - 0.075, yb + 0.075, 0.0, zw - 0.2)
        m.railing([-8.5, yb, zw], [8.5, yb, zw])
    m.stairs([-10.25, -3.8, 0.0], (1, 0), 0.8, zw)
    m.stairs([10.25, -3.8, 0.0], (-1, 0), 0.8, zw)

    # ---- vertical tank to the west, connected to the header, with a caged ladder
    ct, Rt, Ht = np.array([-13.6, -4.6, 0.1]), 1.8, 6.2
    m.tank(ct, Rt, Ht)
    m.caged_ladder(ct + [Rt + 0.2, 0, 0.0] + [0, -0.9, 0], [1, 0, 0], Ht + 0.6)
    m.pipe([[ct[0] + Rt, -3.3, 1.0], [-11.3, -3.3, 1.0], [-11.3, yc, 1.0], [-9.64, yc, 1.0]], 0.15)
    m.flange([ct[0] + Rt + 0.05, -3.3, 1.0], [1, 0, 0], 0.15)
    m.gate_valve([-12.1, -3.3, 1.0], [1, 0, 0], 0.15)
    m.pipe([[ct[0], ct[1], Ht + 0.9], [ct[0], ct[1], Ht + 1.3], [ct[0] + 1.2, ct[1], Ht + 1.3]], 0.08)  # vent

    # ---- electrical panel, hydrant and light poles
    m.box(12.4, 14.4, -7.4, -6.8, 0.1, 0.3)
    m.box(12.5, 14.3, -7.3, -6.9, 0.3, 2.3)
    m.cylinder([13.4, -6.9, 2.3], [13.4, -6.9, 6.35], 0.05)
    m.cylinder([11.8, -0.8, 0.1], [11.8, -0.8, 0.9], 0.1, caps=True)
    for ang in (0, np.pi):
        m.cylinder([11.8, -0.8, 0.65], [11.8 + 0.22 * np.cos(ang), -0.8 + 0.22 * np.sin(ang), 0.65], 0.04)
    m.light_pole(10.6, 4.3, (-1, -1))
    m.light_pole(-10.9, -11.0, (1, 1))
    return m.points()


def stations() -> np.ndarray:
    """Simulated scan stations (instrument height 1.55 m above the floor they stand on)."""
    s = [(-6, -6.5, 0), (0, -6.0, 0), (6, -6.5, 0), (-9.6, -0.8, 0), (9.6, -0.8, 0), (-3, 0.4, 0), (3, 0.4, 0),
         (-4, -3.8, 1.45), (4, -3.8, 1.45), (0, 8.0, 0.1), (-8, 8.0, 0.1), (8, 8.0, 0.1), (-12.5, 1.0, 0.1),
         (-12.0, -9.5, 0.1), (13.0, -2.5, 0.1), (0, -12.5, 0.1), (-5, 13.5, 0.1), (6, 13.5, 0.1)]
    return np.array([[x, y, z + 1.55] for x, y, z in s])


def visible(xyz: np.ndarray, station_xyz: np.ndarray, step_deg: float = 0.06, verbose: bool = True) -> np.ndarray:
    """
    Points seen by at least one station: one panoramic depth map per station, with a small tolerance.
    ``step_deg`` = angular resolution of the simulated scan.
    """
    W, H = int(360 / step_deg), int(180 / step_deg)
    seen = np.zeros(len(xyz), bool)
    for i, s in enumerate(station_xyz):
        q = xyz - s
        d = np.linalg.norm(q, axis=1)
        az = np.arctan2(q[:, 1], q[:, 0])
        el = np.arcsin(np.clip(q[:, 2] / np.maximum(d, 1e-6), -1, 1))
        u = ((az + np.pi) / (2 * np.pi) * W).astype(np.int64) % W
        v = np.clip(((el + np.pi / 2) / np.pi * H).astype(np.int64), 0, H - 1)
        idx = v * W + u
        zb = np.full(W * H, np.inf, np.float32)
        np.minimum.at(zb, idx, d.astype(np.float32))
        zb = zb.reshape(H, W)
        eroded = zb.copy()  # closes the gaps between far points (minimum over the neighbours)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    eroded = np.minimum(eroded, np.roll(np.roll(zb, dy, 0), dx, 1))
        ok = d <= eroded.ravel()[idx] + 0.03 + 0.025 * d
        ok &= el > np.radians(-60)  # blind cone under the instrument
        ok &= (d > 0.6) & (d < 60)
        seen |= ok
        if verbose:
            print(f"  station {i + 1}/{len(station_xyz)}: {ok.sum():,} seen  (total {seen.sum():,})", flush=True)
    return seen


def colours(xyz: np.ndarray, rng: np.random.Generator, base=BASE_COLOUR) -> np.ndarray:
    """Dark ground, light structures: brightness from the height above the local ground (2 m cells)."""
    cell = np.floor((xyz[:, :2] - xyz[:, :2].min(0)) / 2.0).astype(np.int64)
    key = cell[:, 0] * 100_003 + cell[:, 1]
    u, inv = np.unique(key, return_inverse=True)
    ground = np.full(len(u), np.inf)
    np.minimum.at(ground, inv, xyz[:, 2])
    h = xyz[:, 2] - ground[inv]
    k = 0.38 + 0.62 * np.clip(h / 3.0, 0, 1) ** 0.7
    k *= rng.uniform(0.9, 1.0, len(k))
    return np.asarray(base, dtype=np.float64)[None, :] * k[:, None]


def synthetic_plant(rng: np.random.Generator, density: float = 6000, step_deg: float = 0.06,
                    verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The scanned plant as (xyz in metres, z up; station positions)."""
    xyz = build_plant(rng, density)
    if verbose:
        print(f"Surfaces sampled: {len(xyz):,} points")
    xyz = xyz[np.hypot(xyz[:, 0], xyz[:, 1]) < 17.0]  # circular crop, like real scans
    st = stations()
    xyz = xyz[visible(xyz, st, step_deg, verbose)]
    xyz += rng.normal(0, 0.002, xyz.shape)  # instrument noise
    if verbose:
        print(f"After visibility and crop: {len(xyz):,} points")
    return xyz, st


def generate_plant(out_dir: Path | str, name: str = "plant", layers=(300_000, 700_000, 1_000_000),
                   density: float = 6000, step_deg: float = 0.06, seed: int = 7) -> Path:
    """Build, scan and write the synthetic plant. Marked ``"synthetic": true`` in the JSON."""
    rng = np.random.default_rng(seed)
    layers = list(layers)
    xyz, st = synthetic_plant(rng, density, step_deg)
    viewpoint = st[1]
    chosen = uniform_sample(xyz, sum(layers), rng, viewpoint=viewpoint, sparse_ground=True)
    xyz = xyz[chosen]
    col = colours(xyz, rng)
    centre = (xyz.min(0) + xyz.max(0)) / 2
    pos = world_to_viewer(xyz - centre)
    vp = world_to_viewer((viewpoint - centre)[None, :])[0]
    return write_layers(out_dir, name, pos, col, layers, viewpoint=vp, extra={"synthetic": True})
