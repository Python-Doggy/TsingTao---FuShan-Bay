"""Small procedural geometry toolkit (Y-up) used by the scene builder.

The mesh builders duplicate vertices per face and supply explicit UVs.  That
keeps glTF shading crisp and lets every façade have a correctly aligned window
grid without needing Blender's UV editor.
"""

from __future__ import annotations

import math
import random
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial


Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _v3(p) -> Tuple[float, float, float]:
    return (float(p[0]), float(p[1]), float(p[2]))


def _normal(a, b, c) -> np.ndarray:
    n = np.cross(np.asarray(b, dtype=float) - np.asarray(a, dtype=float),
                 np.asarray(c, dtype=float) - np.asarray(a, dtype=float))
    ln = np.linalg.norm(n)
    return n / ln if ln > 1e-10 else np.array([0.0, 1.0, 0.0])


def signed_area_xz(poly: Sequence[Vec2]) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, z0 = poly[i]
        x1, z1 = poly[(i + 1) % n]
        s += x0 * z1 - x1 * z0
    return s * 0.5


def orient_clockwise_xz(poly: Sequence[Vec2]) -> List[Vec2]:
    """Clockwise when viewed from +Y, so fan caps have +Y normals."""
    poly = [(float(x), float(z)) for x, z in poly]
    if signed_area_xz(poly) > 0:
        poly = list(reversed(poly))
    return poly


def rect_poly(cx: float, cz: float, w: float, d: float) -> List[Vec2]:
    """Rectangle with a deterministic clockwise winding for top caps."""
    return [
        (cx - w / 2, cz - d / 2),
        (cx - w / 2, cz + d / 2),
        (cx + w / 2, cz + d / 2),
        (cx + w / 2, cz - d / 2),
    ]


def chamfer_rect(cx: float, cz: float, w: float, d: float, c: float) -> List[Vec2]:
    c = min(c, w * 0.45, d * 0.45)
    return [
        (cx - w / 2 + c, cz - d / 2),
        (cx + w / 2 - c, cz - d / 2),
        (cx + w / 2, cz - d / 2 + c),
        (cx + w / 2, cz + d / 2 - c),
        (cx + w / 2 - c, cz + d / 2),
        (cx - w / 2 + c, cz + d / 2),
        (cx - w / 2, cz + d / 2 - c),
        (cx - w / 2, cz - d / 2 + c),
    ]


def oval_poly(cx: float, cz: float, w: float, d: float, n: int = 28) -> List[Vec2]:
    pts = []
    for i in range(n):
        a = math.tau * i / n
        pts.append((cx + w / 2 * math.cos(a), cz + d / 2 * math.sin(a)))
    return pts


def rotate_poly(poly: Sequence[Vec2], angle: float, cx: float = 0.0, cz: float = 0.0) -> List[Vec2]:
    ca, sa = math.cos(angle), math.sin(angle)
    out = []
    for x, z in poly:
        dx, dz = x - cx, z - cz
        out.append((cx + dx * ca - dz * sa, cz + dx * sa + dz * ca))
    return out


def scale_poly(poly: Sequence[Vec2], sx: float, sz: float | None = None,
               cx: float | None = None, cz: float | None = None) -> List[Vec2]:
    if sz is None:
        sz = sx
    if cx is None:
        cx = sum(p[0] for p in poly) / len(poly)
    if cz is None:
        cz = sum(p[1] for p in poly) / len(poly)
    return [(cx + (x - cx) * sx, cz + (z - cz) * sz) for x, z in poly]


def offset_poly(poly: Sequence[Vec2], off: float) -> List[Vec2]:
    """Simple outward offset for convex polygons (centroid scaled)."""
    cx = sum(p[0] for p in poly) / len(poly)
    cz = sum(p[1] for p in poly) / len(poly)
    out = []
    for x, z in poly:
        dx, dz = x - cx, z - cz
        ln = math.hypot(dx, dz) or 1.0
        out.append((x + dx / ln * off, z + dz / ln * off))
    return out


# ---------------------------------------------------------------------------
# mesh builder
# ---------------------------------------------------------------------------

class MeshBuilder:
    def __init__(self):
        self.vertices: List[Tuple[float, float, float]] = []
        self.faces: List[Tuple[int, int, int]] = []
        self.uvs: List[Tuple[float, float]] = []

    def __len__(self):
        return len(self.faces)

    def add_tri(self, p0, p1, p2, uv0=(0.0, 0.0), uv1=(1.0, 0.0), uv2=(0.0, 1.0)):
        i = len(self.vertices)
        self.vertices.extend([_v3(p0), _v3(p1), _v3(p2)])
        self.uvs.extend([tuple(uv0), tuple(uv1), tuple(uv2)])
        self.faces.append((i, i + 1, i + 2))

    def add_quad(self, p0, p1, p2, p3, uv0=(0.0, 0.0), uv1=(1.0, 0.0),
                 uv2=(1.0, 1.0), uv3=(0.0, 1.0)):
        """Quad p0->p1->p2->p3, split into two triangles."""
        i = len(self.vertices)
        self.vertices.extend([_v3(p0), _v3(p1), _v3(p2), _v3(p3)])
        self.uvs.extend([tuple(uv0), tuple(uv1), tuple(uv2), tuple(uv3)])
        self.faces.append((i, i + 1, i + 2))
        self.faces.append((i, i + 2, i + 3))

    def add_mesh(self, vertices, faces, uv=None):
        base = len(self.vertices)
        vs = np.asarray(vertices, dtype=float)
        self.vertices.extend([tuple(p) for p in vs])
        if uv is None:
            self.uvs.extend([(0.0, 0.0)] * len(vs))
        else:
            self.uvs.extend([tuple(p) for p in np.asarray(uv, dtype=float)])
        for f in np.asarray(faces):
            self.faces.append((int(f[0]) + base, int(f[1]) + base, int(f[2]) + base))

    # ---- cylinders ---------------------------------------------------------
    def cylinder(self, center_xz: Vec2, y0: float, y1: float, radius: float,
                 radius_top: float | None = None, sections: int = 12,
                 cap: bool = True, uv_scale=(4.0, 4.0)):
        cx, cz = center_xz
        r1 = radius if radius_top is None else radius_top
        angles = np.linspace(0, math.tau, sections, endpoint=False)
        tw, th = uv_scale
        for i in range(sections):
            a0 = angles[i]
            a1 = angles[(i + 1) % sections]
            b0 = (cx + radius * math.cos(a0), y0, cz + radius * math.sin(a0))
            b1 = (cx + radius * math.cos(a1), y0, cz + radius * math.sin(a1))
            t1 = (cx + r1 * math.cos(a1), y1, cz + r1 * math.sin(a1))
            t0 = (cx + r1 * math.cos(a0), y1, cz + r1 * math.sin(a0))
            u0 = a0 / math.tau / tw * 6.0
            u1 = a1 / math.tau / tw * 6.0
            self.add_quad(b0, t0, t1, b1,
                          (u0, 1), (u0, 0), (u1, 0), (u1, 1))
        if cap:
            for i in range(sections):
                a0 = angles[i]
                a1 = angles[(i + 1) % sections]
                t0 = (cx + r1 * math.cos(a0), y1, cz + r1 * math.sin(a0))
                t1 = (cx + r1 * math.cos(a1), y1, cz + r1 * math.sin(a1))
                self.add_tri((cx, y1, cz), t1, t0,
                             (0.5, 0.5), (0.5, 0.5), (0.5, 0.5))

    # ---- box ---------------------------------------------------------------
    def box(self, x0, x1, y0, y1, z0, z1, tile=(4.0, 4.0), uv_offset=(0.0, 0.0),
            sides=True, top=True, bottom=False, uv_top=None):
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        if z1 < z0:
            z0, z1 = z1, z0
        tw, th = tile
        ou, ov = uv_offset
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        if sides:
            # +X
            u = (ou, ou + dz / tw)
            self.add_quad(
                (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1),
                (u[0], ov + dy / th), (u[1], ov + dy / th),
                (u[1], ov), (u[0], ov))
            # -X
            self.add_quad(
                (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0),
                (ou, ov + dy / th), (ou + dz / tw, ov + dy / th),
                (ou + dz / tw, ov), (ou, ov))
            # +Z
            self.add_quad(
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
                (ou, ov + dy / th), (ou + dx / tw, ov + dy / th),
                (ou + dx / tw, ov), (ou, ov))
            # -Z
            self.add_quad(
                (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0),
                (ou, ov + dy / th), (ou + dx / tw, ov + dy / th),
                (ou + dx / tw, ov), (ou, ov))
        if top:
            tu = uv_top or tile
            twt, tht = tu
            self.add_quad(
                (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0),
                (ou + x0 / twt, ov + z1 / tht),
                (ou + x1 / twt, ov + z1 / tht),
                (ou + x1 / twt, ov + z0 / tht),
                (ou + x0 / twt, ov + z0 / tht))
        if bottom:
            self.add_quad(
                (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
                (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))

    # ---- prisms ------------------------------------------------------------
    def prism(self, poly: Sequence[Vec2], y0: float, y1: float, tile=(4.0, 4.0),
              uv_offset=(0.0, 0.0), cap_top=True, cap_bottom=False,
              top_uv=None, side_uv=True, uv_scale_u=1.0):
        poly = orient_clockwise_xz(poly)
        n = len(poly)
        tw, th = tile
        ou, ov = uv_offset
        # cumulative perimeter distances
        cum = [0.0]
        for i in range(n):
            x0, z0 = poly[i]
            x1, z1 = poly[(i + 1) % n]
            cum.append(cum[-1] + math.hypot(x1 - x0, z1 - z0))
        hv = (y1 - y0) / th
        for i in range(n):
            j = (i + 1) % n
            x0, z0 = poly[i]
            x1, z1 = poly[j]
            u0 = ou + cum[i] / tw
            u1 = ou + cum[j] / tw
            if side_uv:
                self.add_quad(
                    (x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0),
                    (u0, ov + hv), (u1, ov + hv), (u1, ov), (u0, ov))
            else:
                self.add_quad(
                    (x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0),
                    (0, 1), (1, 1), (1, 0), (0, 0))
        cx = sum(p[0] for p in poly) / n
        cz = sum(p[1] for p in poly) / n
        tu = top_uv or tile
        twt, tht = tu
        if cap_top:
            for i in range(n):
                j = (i + 1) % n
                x0, z0 = poly[i]
                x1, z1 = poly[j]
                self.add_tri(
                    (cx, y1, cz), (x0, y1, z0), (x1, y1, z1),
                    (ou + cx / twt, ov + cz / tht),
                    (ou + x0 / twt, ov + z0 / tht),
                    (ou + x1 / twt, ov + z1 / tht))
        if cap_bottom:
            for i in range(n):
                j = (i + 1) % n
                x0, z0 = poly[i]
                x1, z1 = poly[j]
                self.add_tri(
                    (cx, y0, cz), (x1, y0, z1), (x0, y0, z0),
                    (0.5, 0.5), (0.5, 0.5), (0.5, 0.5))

    def tapered_prism(self, bottom: Sequence[Vec2], top: Sequence[Vec2],
                      y0: float, y1: float, tile=(4.0, 4.0), uv_offset=(0.0, 0.0),
                      cap_top=True, cap_bottom=False):
        bottom = orient_clockwise_xz(bottom)
        # keep top in the same topology, but it may have been reversed
        top = list(top)
        if signed_area_xz(top) > 0:
            top = list(reversed(top))
        n = len(bottom)
        assert len(top) == n
        tw, th = tile
        ou, ov = uv_offset
        cum = [0.0]
        for i in range(n):
            x0, z0 = bottom[i]
            x1, z1 = bottom[(i + 1) % n]
            cum.append(cum[-1] + math.hypot(x1 - x0, z1 - z0))
        hv = (y1 - y0) / th
        for i in range(n):
            j = (i + 1) % n
            x0, z0 = bottom[i]
            x1, z1 = bottom[j]
            xt0, zt0 = top[i]
            xt1, zt1 = top[j]
            self.add_quad(
                (x0, y0, z0), (x1, y0, z1), (xt1, y1, zt1), (xt0, y1, zt0),
                (ou + cum[i] / tw, ov + hv), (ou + cum[j] / tw, ov + hv),
                (ou + cum[j] / tw, ov), (ou + cum[i] / tw, ov))
        cx = sum(p[0] for p in top) / n
        cz = sum(p[1] for p in top) / n
        if cap_top:
            for i in range(n):
                j = (i + 1) % n
                x0, z0 = top[i]
                x1, z1 = top[j]
                self.add_tri(
                    (cx, y1, cz), (x0, y1, z0), (x1, y1, z1),
                    (0.5, 0.5), (0.5, 0.5), (0.5, 0.5))
        if cap_bottom:
            cx = sum(p[0] for p in bottom) / n
            cz = sum(p[1] for p in bottom) / n
            for i in range(n):
                j = (i + 1) % n
                x0, z0 = bottom[i]
                x1, z1 = bottom[j]
                self.add_tri((cx, y0, cz), (x1, y0, z1), (x0, y0, z0))

    # ---- top surface grid --------------------------------------------------
    def height_surface(self, xs, zs, hfun, uv_scale=(8.0, 8.0), flip=False):
        """Add a grid surface with +Y normals unless flip=True."""
        tw, th = uv_scale
        nx, nz = len(xs), len(zs)
        hs = np.array([[float(hfun(x, z)) for z in zs] for x in xs])
        for i in range(nx - 1):
            for j in range(nz - 1):
                x0, x1 = xs[i], xs[i + 1]
                z0, z1 = zs[j], zs[j + 1]
                p00 = (x0, hs[i, j], z0)
                p10 = (x1, hs[i + 1, j], z0)
                p11 = (x1, hs[i + 1, j + 1], z1)
                p01 = (x0, hs[i, j + 1], z1)
                u0, u1 = x0 / tw, x1 / tw
                v0, v1 = z0 / th, z1 / th
                if not flip:
                    self.add_quad(p00, p01, p11, p10,
                                  (u0, v0), (u0, v1), (u1, v1), (u1, v0))
                else:
                    self.add_quad(p00, p10, p11, p01,
                                  (u0, v0), (u1, v0), (u1, v1), (u0, v1))

    # ---- ribbons / tubes ---------------------------------------------------
    def ribbon_top(self, left_pts, right_pts, ys, tile=(4.0, 4.0),
                   uv_offset=(0.0, 0.0), add_sides=False, thickness=0.35):
        tw, th = tile
        ou, ov = uv_offset
        length = 0.0
        for i in range(len(left_pts) - 1):
            l0 = (left_pts[i][0], ys[i], left_pts[i][1])
            r0 = (right_pts[i][0], ys[i], right_pts[i][1])
            l1 = (left_pts[i + 1][0], ys[i + 1], left_pts[i + 1][1])
            r1 = (right_pts[i + 1][0], ys[i + 1], right_pts[i + 1][1])
            seg = math.hypot(left_pts[i + 1][0] - left_pts[i][0],
                             left_pts[i + 1][1] - left_pts[i][1])
            width = math.hypot(right_pts[i][0] - left_pts[i][0],
                               right_pts[i][1] - left_pts[i][1])
            u0 = ou + length / tw
            u1 = ou + (length + seg) / tw
            v1 = ov + width / th
            self.add_quad(l0, r0, r1, l1,
                          (u0, ov), (u0, v1), (u1, v1), (u1, ov))
            if add_sides:
                dl = thickness
                # left side (outward on the left of travel)
                self.add_quad(
                    (l0[0], l0[1], l0[2]), (l1[0], l1[1], l1[2]),
                    (l1[0], l1[1] - dl, l1[2]), (l0[0], l0[1] - dl, l0[2]),
                    (u0, 0), (u1, 0), (u1, 1), (u0, 1))
                # right side
                self.add_quad(
                    (r0[0], r0[1], r0[2]), (r0[0], r0[1] - dl, r0[2]),
                    (r1[0], r1[1] - dl, r1[2]), (r1[0], r1[1], r1[2]),
                    (u0, 0), (u0, 1), (u1, 1), (u1, 0))
            length += seg


def build_mesh(name: str, builder: MeshBuilder, material: PBRMaterial,
               process=False) -> trimesh.Trimesh | None:
    if builder is None or len(builder.faces) == 0:
        return None
    mesh = trimesh.Trimesh(
        vertices=np.asarray(builder.vertices, dtype=np.float32),
        faces=np.asarray(builder.faces, dtype=np.int32),
        visual=TextureVisuals(uv=np.asarray(builder.uvs, dtype=np.float32), material=material),
        process=process,
        validate=False,
    )
    mesh.metadata["name"] = name
    return mesh


def concatenate_meshes(meshes: Iterable[trimesh.Trimesh]) -> trimesh.Trimesh:
    meshes = [m for m in meshes if m is not None]
    if not meshes:
        return None
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


def transform(mesh: trimesh.Trimesh, matrix: np.ndarray) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_transform(matrix)
    return m


def translation(x, y, z) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return m


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=float)


def scale_matrix(sx, sy, sz) -> np.ndarray:
    return np.diag([sx, sy, sz, 1.0])


# ---------------------------------------------------------------------------
# smooth primitives (using trimesh creation where it helps)
# ---------------------------------------------------------------------------

def cylinder(radius: float, height: float, center_xz: Vec2, y0: float,
             sections: int = 24, radius_top: float | None = None,
             cap: bool = True) -> trimesh.Trimesh:
    if radius_top is None:
        mesh = trimesh.creation.cylinder(radius=radius, height=height,
                                         sections=sections, cap=cap)
    else:
        # build tapered cylinder with shared rings for smooth shading
        angles = np.linspace(0, math.tau, sections, endpoint=False)
        vs = []
        fs = []
        for y, r in ((0.0, radius), (height, radius_top)):
            for a in angles:
                vs.append((r * math.cos(a), y, r * math.sin(a)))
        for i in range(sections):
            j = (i + 1) % sections
            fs.append((i, sections + i, sections + j))
            fs.append((i, sections + j, j))
        if cap:
            c0 = len(vs); vs.append((0, 0, 0))
            c1 = len(vs); vs.append((0, height, 0))
            for i in range(sections):
                j = (i + 1) % sections
                fs.append((c0, j, i))
                fs.append((c1, sections + i, sections + j))
        mesh = trimesh.Trimesh(vertices=np.array(vs), faces=np.array(fs), process=False)
    return transform(mesh, translation(center_xz[0], y0, center_xz[1]))


def ico_blob(center: Vec3, scale: Vec3, seed: int, subdiv: int = 2,
             noise: float = 0.12) -> trimesh.Trimesh:
    m = trimesh.creation.icosphere(subdivisions=subdiv, radius=1.0)
    v = np.asarray(m.vertices, dtype=float)
    rng = np.random.default_rng(seed)
    # low-frequency lumpy displacement
    dirs = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    bump = (np.sin(dirs[:, 0] * 3.1 + seed) * np.cos(dirs[:, 2] * 2.7 - seed) * 0.5
            + rng.normal(0, 0.12, size=len(v)))
    v = v * (1.0 + noise * bump)[:, None]
    v *= np.array(scale)[None, :]
    v += np.array(center)[None, :]
    return trimesh.Trimesh(vertices=v, faces=m.faces, process=False)


def make_tube(points: Sequence[Vec3], radii: Sequence[float] | float,
              sections: int = 7, cap: bool = True) -> trimesh.Trimesh:
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if isinstance(radii, (int, float)):
        radii = np.full(n, float(radii))
    radii = np.asarray(radii, dtype=float)
    tangents = np.zeros_like(pts)
    for i in range(n):
        if i == 0:
            tangents[i] = pts[1] - pts[0]
        elif i == n - 1:
            tangents[i] = pts[-1] - pts[-2]
        else:
            tangents[i] = pts[i + 1] - pts[i - 1]
    tangents /= (np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-9)
    # parallel transport
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tangents[0], ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    normals = []
    binormals = []
    nvec = np.cross(tangents[0], ref)
    nvec /= (np.linalg.norm(nvec) + 1e-9)
    for i in range(n):
        if i > 0:
            nvec = np.cross(tangents[i], np.cross(nvec, tangents[i]))
            nvec /= (np.linalg.norm(nvec) + 1e-9)
        normals.append(nvec.copy())
        binormals.append(np.cross(tangents[i], nvec))
    angles = np.linspace(0, math.tau, sections, endpoint=False)
    vs = []
    for i in range(n):
        for a in angles:
            p = pts[i] + radii[i] * (math.cos(a) * normals[i] + math.sin(a) * binormals[i])
            vs.append(p)
    faces = []
    for i in range(n - 1):
        for s in range(sections):
            s2 = (s + 1) % sections
            a = i * sections + s
            b = i * sections + s2
            c = (i + 1) * sections + s2
            d = (i + 1) * sections + s
            faces.append((a, b, c))
            faces.append((a, c, d))
    if cap:
        c0 = len(vs); vs.append(pts[0])
        c1 = len(vs); vs.append(pts[-1])
        for s in range(sections):
            s2 = (s + 1) % sections
            faces.append((c0, s2, s))
            faces.append((c1, (n - 1) * sections + s, (n - 1) * sections + s2))
    return trimesh.Trimesh(vertices=np.array(vs), faces=np.array(faces), process=False)


def make_sail(p0: Vec3, p1: Vec3, p2: Vec3, belly: float = 1.4,
              segments: int = 8) -> trimesh.Trimesh:
    """A subtly billowed triangular sail (double-sided material recommended)."""
    A = np.array(p0, dtype=float)
    B = np.array(p1, dtype=float)
    C = np.array(p2, dtype=float)
    # normal of triangle
    nrm = _normal(A, B, C)
    vs = []
    faces = []
    for i in range(segments + 1):
        t = i / segments
        # from A to B is the luff; from A to C is the foot/leech
        row = []
        for j in range(segments + 1 - i):
            u = j / max(1, (segments - i))
            p = A * (1 - t - u * (1 - t)) + B * (t) + C * (u * (1 - t))
            # simpler barycentric: p = A(1-t-u)+B*t+C*u, valid t+u<=1
            p = A * (1 - t - u) + B * t + C * u
            bary = (1 - t - u) * t * u
            p = p + nrm * belly * bary * 6.0
            row.append(p)
        # build grid-ish faces along strip; avoid degenerate fan
    # simpler triangulated fan with a curved interior
    vs.append(A); vs.append(B); vs.append(C)
    apex = (A + B + C) / 3 + nrm * belly
    vs.append(apex)
    faces = [(0, 1, 3), (1, 2, 3), (2, 0, 3)]
    return trimesh.Trimesh(vertices=np.array(vs), faces=np.array(faces), process=False)


def extrude_3d_polyline_band(points_top: Sequence[Vec3], points_bottom: Sequence[Vec3],
                             thickness_out: float = 0.1, close=False) -> Tuple[np.ndarray, np.ndarray]:
    """Helper returning vertices/faces for a vertical band (two polylines)."""
    vs = []
    for p in points_top:
        vs.append(p)
    for p in points_bottom:
        vs.append(p)
    n = len(points_top)
    fs = []
    for i in range(n - 1):
        j = i + 1
        t0, t1, b0, b1 = i, j, n + i, n + j
        fs.append((t0, b0, b1))
        fs.append((t0, b1, t1))
    return np.array(vs), np.array(fs)
