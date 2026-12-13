"""Procedural 3D reconstruction of Qingdao's Fushan Bay CBD and Olympic
Sailing Center, including the Qingdao International Conference Center.

Geometry is built analytically in metres (Y up) and exported as a textured
glTF-binary scene.  The Blender stage imports the same scene for final heroic
renders and an FBX/GLB delivery.

Run:
    python qingdao/build_scene.py
"""

from __future__ import annotations
import math
import os
import random
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial
from geometry import (
    MeshBuilder, build_mesh, chamfer_rect, cylinder, ico_blob, make_sail,
    make_tube, oval_poly, rect_poly, rotate_poly, scale_poly, signed_area_xz,
    translation, rotation_y, transform,
)
from materials import load_materials, Materials
from textures import build_texture_library, get_texture_library

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "qingdao", "output")
os.makedirs(OUT, exist_ok=True)

WATER_Y = 0.0
LAND_Y = 4.2
DECK_Y = 4.62

# A crescent bay: the shoreline recedes north at the centre so the marina and
# conference centre sit in a sheltered, curved inlet.
def SHORE(x: float) -> float:
    return 160.0 - 0.00030 * x * x

def promenade_z(x: float, offset: float = 11.5) -> float:
    return SHORE(x) + offset

def shore_path(x0: float, x1: float, step: float, offset: float) -> List[Tuple[float, float]]:
    pts = []
    n = max(2, int(abs(x1 - x0) / step) + 1)
    for i in range(n):
        x = x0 + (x1 - x0) * i / (n - 1)
        pts.append((x, SHORE(x) + offset))
    return pts

class Scene:
    def __init__(self, mats: Materials):
        self.mats = mats
        self.geoms: Dict[str, trimesh.Trimesh] = {}
        self._names = set()

    def unique(self, name: str) -> str:
        name = name.replace(" ", "_")
        if name not in self._names:
            self._names.add(name)
            return name
        i = 2
        while f"{name}_{i:03d}" in self._names:
            i += 1
        out = f"{name}_{i:03d}"
        self._names.add(out)
        return out

    def add(self, name: str, builder: MeshBuilder, material: PBRMaterial) -> bool:
        if builder is None or len(builder.faces) == 0:
            return False
        name = self.unique(name)
        mesh = build_mesh(name, builder, material)
        if mesh is None:
            return False
        mesh.metadata["name"] = name
        self.geoms[name] = mesh
        return True

    def add_raw(self, name: str, mesh: trimesh.Trimesh, material: PBRMaterial,
                uv=None) -> bool:
        if mesh is None or len(mesh.faces) == 0:
            return False
        name = self.unique(name)
        uv = np.zeros((len(mesh.vertices), 2), dtype=np.float32) if uv is None else np.asarray(uv, dtype=np.float32)
        mesh = mesh.copy()
        mesh.visual = TextureVisuals(uv=uv, material=material)
        mesh.metadata["name"] = name
        self.geoms[name] = mesh
        return True

    def add_merged_raw(self, name: str, meshes: Iterable[trimesh.Trimesh],
                       material: PBRMaterial) -> bool:
        ms = [m for m in meshes if m is not None and len(m.faces)]
        if not ms:
            return False
        merged = trimesh.util.concatenate(ms)
        return self.add_raw(name, merged, material)

    # ------------------------------------------------------------------
    def build(self) -> trimesh.Scene:
        scene = trimesh.Scene()
        for name, mesh in self.geoms.items():
            scene.add_geometry(mesh, geom_name=name, node_name=name)
        return scene

    def export_glb(self, path: str, extras=None) -> str:
        from trimesh.exchange.gltf import export_glb
        import json
        import struct
        scene = self.build()
        data = export_glb(scene, include_normals=True)
        if extras:
            magic, version, length = struct.unpack_from("<III", data, 0)
            json_len, json_type = struct.unpack_from("<II", data, 12)
            js = json.loads(data[20:20 + json_len].decode("utf-8").rstrip("\x00 "))
            js.setdefault("asset", {})["extras"] = extras
            if js.get("scenes"):
                js["scenes"][0]["extras"] = extras
            blob = json.dumps(js, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            blob += b" " * ((4 - len(blob) % 4) % 4)
            rest = data[20 + json_len:]
            total = 12 + 8 + len(blob) + len(rest)
            out = struct.pack("<III", magic, version, total)
            out += struct.pack("<II", len(blob), 0x4E4F534A) + blob + rest
            data = out
        with open(path, "wb") as f:
            f.write(data)
        return path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def append_trimesh(builder: MeshBuilder, mesh: trimesh.Trimesh, matrix=None):
    v = np.array(mesh.vertices, dtype=float)
    if matrix is not None:
        v = trimesh.transform_points(v, matrix)
    builder.add_mesh(v, mesh.faces)


def add_cyl(builder: MeshBuilder, cx, cz, y0, y1, r0, r1=None, sections=8):
    builder.cylinder((cx, cz), y0, y1, r0, radius_top=r1, sections=sections, cap=True)


def path_normals(points: Sequence[Tuple[float, float]]):
    """Return left/right normals for a polyline in the XZ plane."""
    n = len(points)
    normals = []
    for i in range(n):
        if i == 0:
            dx = points[1][0] - points[0][0]
            dz = points[1][1] - points[0][1]
        elif i == n - 1:
            dx = points[-1][0] - points[-2][0]
            dz = points[-1][1] - points[-2][1]
        else:
            dx = points[i + 1][0] - points[i - 1][0]
            dz = points[i + 1][1] - points[i - 1][1]
        ln = math.hypot(dx, dz) or 1.0
        tx, tz = dx / ln, dz / ln
        # left of travel in XZ is (-tz, tx)
        normals.append(((-tz, tx), (tz, -tx)))
    return normals


def ribbon_edges(points: Sequence[Tuple[float, float]], width: float):
    normals = path_normals(points)
    left = [(p[0] + n[0][0] * width / 2, p[1] + n[0][1] * width / 2)
            for p, n in zip(points, normals)]
    right = [(p[0] + n[1][0] * width / 2, p[1] + n[1][1] * width / 2)
             for p, n in zip(points, normals)]
    return left, right


def add_ribbon(builder: MeshBuilder, points: Sequence[Tuple[float, float]],
               width: float, y: float | Sequence[float], tile=(4.0, 4.0),
               add_sides=False, thickness=0.3, uv_offset=(0, 0), uv_rotate=False):
    left, right = ribbon_edges(points, width)
    ys = [y] * len(points) if isinstance(y, (int, float)) else list(y)
    builder.ribbon_top(left, right, ys, tile=tile, uv_offset=uv_offset,
                       add_sides=add_sides, thickness=thickness)


def add_tube_path(builder: MeshBuilder, pts: Sequence[Tuple[float, float, float]],
                  radius: float, sections=6):
    mesh = make_tube(pts, radius, sections=sections, cap=True)
    append_trimesh(builder, mesh)


def add_flag(scene: Scene, name: str, x: float, z: float, base_y: float,
             height: float = 12.0, flag_mat: PBRMaterial | None = None,
             flag_rot: float = 0.0, pole_mat: PBRMaterial | None = None,
             flag_size=(4.0, 2.6)):
    pole_mat = pole_mat or scene.mats.metal_white()
    b = MeshBuilder()
    b.cylinder((x, z), base_y, base_y + height, 0.08, radius_top=0.055, sections=10)
    b.cylinder((x, z), base_y + height - 0.2, base_y + height + 0.18, 0.14, radius_top=0.02, sections=8)
    scene.add(f"{name}_Pole", b, pole_mat)
    if flag_mat is not None:
        fw, fh = flag_size
        # Plane from top of pole, waving subtly; local +X, faces +/-Z.
        y1 = base_y + height - 0.55
        y0 = y1 - fh
        x0 = x + 0.06
        x1 = x0 + fw
        fb = MeshBuilder()
        ca, sa = math.cos(flag_rot), math.sin(flag_rot)
        pts = [(x0, y0), (x0 + fw * 0.33, y0 + 0.08 * fh),
               (x0 + fw * 0.66, y0 - 0.04 * fh), (x1, y0 + 0.03 * fh),
               (x1, y1 - 0.02 * fh), (x0 + fw * 0.66, y1),
               (x0 + fw * 0.33, y1 + 0.02 * fh), (x0, y1)]
        # build two triangles strip as a gently rippled billboard
        uv = [(0, 1), (0.33, 0.96), (0.66, 1.02), (1, 0.97),
              (1, 0), (0.66, 0.0), (0.33, 0.02), (0, 0)]
        for i in range(3):
            a = pts[i]; bb = pts[i + 1]
            c = pts[4 + i + 1]; d = pts[4 + i]
            fb.add_quad((a[0], a[1], z), (bb[0], bb[1], z),
                        (c[0], c[1], z), (d[0], d[1], z),
                        uv[i], uv[i + 1], uv[4 + i + 1], uv[4 + i])
        # final segment to x1
        a = pts[3]; bb = (x1 + 0.02, pts[3][1], z)
        fb.add_quad((a[0], a[1], z), (bb[0], bb[1], z),
                    (x1, y1, z), (x0 + fw * 0.66, y1, z),
                    uv[3], uv[3], uv[4], uv[4])
        scene.add(f"{name}_Flag", fb, flag_mat)


# ---------------------------------------------------------------------------
# terrain / water
# ---------------------------------------------------------------------------

def build_city_ground(scene: Scene):
    """Parks, boulevards and the street grid that give the CBD a real ground plane."""
    m = scene.mats
    # Curved waterfront parks at the gaps between the big set pieces.
    for x0, x1, name in [(-720, -455, "West"), (-55, 125, "Central"),
                         (135, 285, "Marina"), (430, 655, "East")]:
        pts = shore_path(x0, x1, 8.0, 95.0)
        left, right = ribbon_edges(pts, 110.0)
        b = MeshBuilder()
        b.ribbon_top(left, right, [LAND_Y + 0.20] * len(left), tile=(9, 9))
        scene.add(f"CityPark_{name}_Lawn", b, m.grass())
        # a pale winding path through each park
        path_pts = shore_path(x0 + 8, x1 - 8, 7.0, 92.0)
        l2, r2 = ribbon_edges(path_pts, 6.5)
        b = MeshBuilder()
        b.ribbon_top(l2, r2, [LAND_Y + 0.25] * len(l2), tile=(4, 4))
        scene.add(f"CityPark_{name}_Path", b, m.paving())

    # broad green headland where the western coastline curves into the bay
    pts = shore_path(-1060, -690, 8.0, 190.0)
    left, right = ribbon_edges(pts, 360.0)
    b = MeshBuilder()
    b.ribbon_top(left, right, [LAND_Y + 0.20] * len(left), tile=(9, 9))
    scene.add("CityPark_WestHeadland", b, m.grass())
    hp = shore_path(-1040, -700, 7.0, 82.0)
    hl, hr = ribbon_edges(hp, 7.0)
    b = MeshBuilder()
    b.ribbon_top(hl, hr, [LAND_Y + 0.26] * len(hl), tile=(4, 4), add_sides=True,
                 thickness=0.12)
    scene.add("CityPark_WestHeadland_Path", b, m.paving())

    # A curved boulevard behind the waterfront, with sidewalks and lane paint.
    road = shore_path(-660, 660, 5.0, 166.0)
    left, right = ribbon_edges(road, 14.0)
    b = MeshBuilder()
    b.ribbon_top(left, right, [LAND_Y + 0.08] * len(left), tile=(9, 9))
    scene.add("CBD_CoastalBoulevard", b, m.asphalt())
    for off in (-8.0, 8.0):
        walk = shore_path(-660, 660, 6.0, 166.0 + off)
        lw, rw = ribbon_edges(walk, 3.2)
        b = MeshBuilder()
        b.ribbon_top(lw, rw, [LAND_Y + 0.14] * len(lw), tile=(4, 4))
        scene.add(f"CBD_BoulevardSidewalk_{'S' if off < 0 else 'N'}", b, m.paving())
    dashes = MeshBuilder()
    for i, (x, z) in enumerate(shore_path(-650, 650, 13.0, 166.0)):
        # orient with the local coastal tangent
        x2, z2 = SHORE(x + 3) + 166.0, 0
        dz = (SHORE(x + 3) + 166.0) - z
        ang = math.atan2(dz, 3.0)
        ca, sa = math.cos(ang), math.sin(ang)
        for dx, dz2 in ((-1.6, -0.09), (1.6, 0.09)):
            px = x + dx * ca - dz2 * sa
            pz = z + dx * sa + dz2 * ca
            dashes.box(px - 1.5, px + 1.5, LAND_Y + 0.155, LAND_Y + 0.17,
                       pz - 0.08, pz + 0.08, tile=(1, 1))
    scene.add("CBD_BoulevardDashes", dashes, m.solid(
        "Road_Marking", (0.86, 0.85, 0.79), roughness=0.55))

    # Orthogonal city streets. They mostly disappear under the tower podiums,
    # but the visible slivers add essential urban texture.
    b = MeshBuilder()
    dashes = MeshBuilder()
    cross_x = [-760, -580, -400, -220, -40, 140, 320, 500, 680]
    for x in cross_x:
        b.box(x - 6, x + 6, LAND_Y + 0.07, LAND_Y + 0.13, 330, 800, tile=(8, 8), top=True)
        for z in np.arange(342, 790, 12.0):
            dashes.box(x - 0.08, x + 0.08, LAND_Y + 0.145, LAND_Y + 0.16,
                       z - 2.0, z + 2.0, tile=(1, 1))
    for z in [425, 535, 650]:
        b.box(-820, 820, LAND_Y + 0.07, LAND_Y + 0.13, z - 6, z + 6, tile=(8, 8), top=True)
        for x in np.arange(-808, 808, 14.0):
            dashes.box(x - 2.0, x + 2.0, LAND_Y + 0.145, LAND_Y + 0.16,
                       z - 0.08, z + 0.08, tile=(1, 1))
    scene.add("CBD_StreetGrid", b, m.asphalt())
    scene.add("CBD_StreetMarkings", dashes, m.solid(
        "Road_Marking", (0.86, 0.85, 0.79), roughness=0.55))


def build_water(scene: Scene):
    b = MeshBuilder()
    # one large plane, UV in world metres so the wave normal map does not swim
    b.add_quad((-2600, WATER_Y, 2600), (2600, WATER_Y, 2600),
               (2600, WATER_Y, -2600), (-2600, WATER_Y, -2600),
               (-2600 / 72, 2600 / 72), (2600 / 72, 2600 / 72),
               (2600 / 72, -2600 / 72), (-2600 / 72, -2600 / 72))
    scene.add("Water_FushanBay", b, scene.mats.water())


def build_land(scene: Scene):
    """Curved land platform from shoreline to the northern hills."""
    xs = np.arange(-1080, 861, 4.0)
    tvals = np.array([0.0, 0.008, 0.018, 0.032, 0.052, 0.08, 0.12, 0.18,
                      0.27, 0.39, 0.55, 0.74, 0.91, 1.0])
    back_z = 1180.0
    b = MeshBuilder()
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        s0, s1 = SHORE(x0), SHORE(x1)
        for j in range(len(tvals) - 1):
            t0, t1 = tvals[j], tvals[j + 1]
            z00 = s0 + (back_z - s0) * t0
            z10 = s1 + (back_z - s1) * t0
            z11 = s1 + (back_z - s1) * t1
            z01 = s0 + (back_z - s0) * t1
            # A very gentle rise toward the north avoids a dead-flat plain.
            y00 = LAND_Y + 0.55 * t0 ** 2 + 0.10 * math.sin(x0 * 0.02)
            y10 = LAND_Y + 0.55 * t0 ** 2 + 0.10 * math.sin(x1 * 0.02)
            y11 = LAND_Y + 0.55 * t1 ** 2 + 0.10 * math.sin(x1 * 0.02)
            y01 = LAND_Y + 0.55 * t1 ** 2 + 0.10 * math.sin(x0 * 0.02)
            b.add_quad((x0, y00, z00), (x0, y01, z01), (x1, y11, z11), (x1, y10, z10),
                       (x0 / 9, z00 / 9), (x0 / 9, z01 / 9),
                       (x1 / 9, z11 / 9), (x1 / 9, z10 / 9))
    scene.add("Land_FushanPeninsula", b, scene.mats.asphalt())

    # Seawall face along the curved shoreline.
    path = shore_path(-1060, 860, 3.0, 0.0)
    b = MeshBuilder()
    dist = 0.0
    for i in range(len(path) - 1):
        x0, z0 = path[i]
        x1, z1 = path[i + 1]
        seg = math.hypot(x1 - x0, z1 - z0)
        u0, u1 = dist / 6.0, (dist + seg) / 6.0
        b.add_quad((x0, LAND_Y, z0), (x1, LAND_Y, z1),
                   (x1, -2.5, z1), (x0, -2.5, z0),
                   (u0, 0), (u1, 0), (u1, 1.05), (u0, 1.05))
        dist += seg
    scene.add("Seawall_Granite", b, scene.mats.concrete())

    # Thin granite apron between the wall and the wooden boardwalk.
    apron_pts = shore_path(-680, 680, 3.0, 4.0)
    left, right = ribbon_edges(apron_pts, 8.0)
    b = MeshBuilder()
    b.ribbon_top(left, right, [LAND_Y + 0.14] * len(left), tile=(4.0, 4.0))
    scene.add("Promenade_StoneApron", b, scene.mats.granite())

    # Riprap boulders soften the waterline.  A few alternate sizes keep it organic.
    rng = random.Random(72)
    rocks_a = MeshBuilder()
    rocks_b = MeshBuilder()
    for x in np.arange(-1030, 701, 7.0):
        zs = SHORE(x)
        # two staggered rows of riprap on the sea side
        for k in range(2):
            jx = x + rng.uniform(-2.0, 2.0)
            jz = zs - 2.2 - k * 2.0 + rng.uniform(-0.9, 0.9)
            r = rng.uniform(0.8, 2.2)
            y = rng.uniform(-0.5, 0.8)
            blob = ico_blob((jx, y, jz), (r, r * rng.uniform(0.5, 0.8), r),
                            seed=abs(int(jx * 13 + k * 7)) + 1000, subdiv=1, noise=0.22)
            b = rocks_a if rng.random() < 0.6 else rocks_b
            append_trimesh(b, blob)
    scene.add("Shore_Riprap_A", rocks_a, scene.mats.solid("Rock_Grey", (0.30, 0.31, 0.29), roughness=0.9))
    scene.add("Shore_Riprap_B", rocks_b, scene.mats.solid("Rock_Dark", (0.19, 0.20, 0.19), roughness=0.86))


def build_hills(scene: Scene):
    """Distant blue-green ridge for atmospheric depth behind the CBD."""
    for layer, (z_front, z_back, hmax, seed, name) in enumerate([
        (1180, 2050, 132, 31, "Hills_Back"),
        (980, 1550, 58, 32, "Hills_Front"),
        (760, 1200, 30, 33, "Hills_Foothill"),
    ]):
        rng = random.Random(seed)
        xs = np.linspace(-1550, 1550, 160)
        zs = np.linspace(z_front, z_back, 16)
        peaks = [(rng.uniform(-1350, 1350), rng.uniform(30, hmax), rng.uniform(160, 390))
                 for _ in range(13)]

        def h(x, z):
            t = max(0.0, (z - z_front) / (z_back - z_front))
            rise = 1.0 - math.exp(-t * 5.5)
            hh = 3.0 + (22.0 if layer == 2 else 34.0) * t
            for px, ph, pw in peaks:
                hh += ph * math.exp(-((x - px) / pw) ** 2) * rise
            # rough ridge lines and gullies
            hh += (7.0 * math.sin(x * 0.021 + seed) + 4.5 * math.sin(x * 0.053 - 1.2)
                   + 2.0 * math.sin(x * 0.11 + z * 0.016)) * rise
            hh += 3.0 * math.sin(z * 0.035 + x * 0.012) * rise
            return hh

        b = MeshBuilder()
        b.height_surface(xs, zs, h, uv_scale=(55.0, 55.0))
        if layer == 0:
            mat = scene.mats.solid("Hill_Back", (0.095, 0.15, 0.15), roughness=0.92)
        elif layer == 1:
            mat = scene.mats.solid("Hill_Front", (0.13, 0.19, 0.14), roughness=0.92)
        else:
            mat = scene.mats.solid("Hill_Foothill", (0.10, 0.16, 0.10), roughness=0.92)
        scene.add(name, b, mat)

    # Dark asphalt at the back of the city is hidden by a forested band.
    b = MeshBuilder()
    b.box(-1080, 860, LAND_Y + 0.08, LAND_Y + 0.22, 690, 790,
          tile=(9, 9), top=True, uv_top=(9, 9))
    scene.add("North_ForestFloor", b, scene.mats.grass())

    # A low, rocky shoal closes the horizon at the far right without trying to
    # compete with the architecture.
    shoal = []
    rng = random.Random(771)
    for k in range(10):
        x = 950 + rng.uniform(-130, 130)
        z = -250 + rng.uniform(-60, 60)
        r = rng.uniform(28, 65)
        shoal.append(ico_blob((x, rng.uniform(-6, 5), z),
                              (r, r * rng.uniform(0.22, 0.45), r * 0.7),
                              seed=rng.randint(0, 99999), subdiv=2, noise=0.2))
    scene.add_merged_raw("Distant_Shoal", shoal, scene.mats.solid(
        "Shoal_Rock", (0.16, 0.20, 0.19), roughness=0.92))


def build_boardwalk(scene: Scene):
    # Wooden deck.
    pts = shore_path(-660, 660, 3.0, 11.8)
    left, right = ribbon_edges(pts, 7.4)
    b = MeshBuilder()
    b.ribbon_top(left, right, [DECK_Y] * len(left), tile=(4.0, 4.0), add_sides=True,
                 thickness=0.36)
    scene.add("Boardwalk_Teak", b, scene.mats.wood())

    # Inner plaza strip.
    pts2 = shore_path(-660, 660, 4.0, 17.0)
    left2, right2 = ribbon_edges(pts2, 4.0)
    b = MeshBuilder()
    b.ribbon_top(left2, right2, [LAND_Y + 0.16] * len(left2), tile=(4.0, 4.0),
                 add_sides=True, thickness=0.18)
    scene.add("Promenade_InnerStone", b, scene.mats.paving())

    # Green verge, then the coastal road edge.
    pts3 = shore_path(-660, 660, 5.0, 23.0)
    left3, right3 = ribbon_edges(pts3, 6.0)
    b = MeshBuilder()
    b.ribbon_top(left3, right3, [LAND_Y + 0.19] * len(left3), tile=(8.0, 8.0))
    scene.add("Waterfront_GreenVerge", b, scene.mats.grass())

    # Low curb at the seaward edge.
    pts4 = shore_path(-660, 660, 3.0, 8.15)
    l4, r4 = ribbon_edges(pts4, 0.55)
    b = MeshBuilder()
    b.ribbon_top(l4, r4, [DECK_Y + 0.12] * len(l4), tile=(4.0, 4.0), add_sides=True,
                 thickness=0.22)
    scene.add("Boardwalk_Curb", b, scene.mats.granite())

    # Railing: metal posts, top rail and three slim horizontal cables.
    rail_path = shore_path(-660, 660, 4.2, 8.2)
    posts = MeshBuilder()
    tube_pts_top = []
    tube_pts_mid1 = []
    tube_pts_mid2 = []
    for x, z in rail_path:
        base = DECK_Y + 0.14
        posts.box(x - 0.055, x + 0.055, base, base + 1.05, z - 0.055, z + 0.055,
                  tile=(1, 1))
        tube_pts_top.append((x, base + 1.05, z))
        tube_pts_mid1.append((x, base + 0.72, z))
        tube_pts_mid2.append((x, base + 0.38, z))
    scene.add("Boardwalk_RailingPosts", posts, scene.mats.solid(
        "Railing_Metal", (0.12, 0.14, 0.15), roughness=0.4, metallic=0.65))
    tb = MeshBuilder()
    add_tube_path(tb, tube_pts_top, 0.038, sections=6)
    add_tube_path(tb, tube_pts_mid1, 0.017, sections=5)
    add_tube_path(tb, tube_pts_mid2, 0.017, sections=5)
    scene.add("Boardwalk_RailingCables", tb, scene.mats.solid(
        "Railing_Cable", (0.52, 0.53, 0.52), roughness=0.3, metallic=0.75))

    # Lamp posts: modern, dark, with a warm opal globe.
    posts_b = MeshBuilder()
    globes = MeshBuilder()
    for x, z in shore_path(-640, 640, 32.0, 16.1):
        base = LAND_Y + 0.16
        add_cyl(posts_b, x, z, base, base + 4.0, 0.10, 0.075, sections=8)
        # small horizontal arm toward the boardwalk
        posts_b.box(x - 0.9, x + 0.05, base + 3.9, base + 4.02, z - 0.05, z + 0.05,
                    tile=(1, 1))
        posts_b.box(x - 0.95, x - 0.82, base + 3.82, base + 4.02, z - 0.06, z + 0.06,
                    tile=(1, 1))
        globes.add_mesh(*_sphere_mesh((x - 0.88, base + 3.73, z), 0.17, 8, 5))
    scene.add("Boardwalk_LampPosts", posts_b, scene.mats.solid(
        "LampPost_Dark", (0.055, 0.06, 0.06), roughness=0.4, metallic=0.7))
    scene.add("Boardwalk_LampGlobes", globes, scene.mats.solid(
        "Lamp_Glass", (0.96, 0.86, 0.62), roughness=0.18, metallic=0.0,
        emission=(1.0, 0.75, 0.38)))

    # Benches facing the water.
    bench = MeshBuilder()
    for i, (x, z) in enumerate(shore_path(-620, 620, 52.0, 14.7)):
        b = LAND_Y + 0.18
        bench.box(x - 1.0, x + 1.0, b + 0.42, b + 0.50, z - 0.26, z + 0.26, tile=(1, 1))
        bench.box(x - 1.0, x + 1.0, b + 0.50, b + 0.92, z + 0.18, z + 0.26, tile=(1, 1))
        for dx in (-0.82, 0.82):
            bench.box(x + dx - 0.05, x + dx + 0.05, b, b + 0.42, z - 0.2, z + 0.2,
                      tile=(1, 1))
    scene.add("Boardwalk_Benches", bench, scene.mats.solid(
        "Bench_Wood", (0.32, 0.21, 0.12), roughness=0.58))

    # Planters / trimmed hedges at intervals on the inner promenade.
    hedge = MeshBuilder()
    rng = random.Random(9)
    for x, z in shore_path(-640, 640, 18.0, 19.8):
        if rng.random() < 0.55:
            continue
        w = rng.uniform(2.4, 5.0)
        hedge.box(x - w / 2, x + w / 2, LAND_Y + 0.19, LAND_Y + 0.75,
                  z - 0.55, z + 0.55, tile=(2, 2))
    scene.add("Promenade_Hedges", hedge, scene.mats.solid(
        "Hedge_Green", (0.10, 0.22, 0.08), roughness=0.84))

    # Tiny people give the waterfront a human scale.  They are intentionally
    # low-poly and read as staffage at the hero-camera distance.
    people_dark = MeshBuilder()
    people_light = MeshBuilder()
    people_pale = MeshBuilder()
    for i in range(26):
        x = rng.uniform(-480, 520)
        z = SHORE(x) + rng.uniform(9.0, 15.2)
        y = DECK_Y
        h = rng.uniform(1.55, 1.9)
        body = people_pale if i % 5 == 0 else people_dark
        body.box(x - 0.16, x + 0.16, y + 0.48, y + h - 0.24, z - 0.11, z + 0.11,
                 tile=(1, 1))
        body.box(x - 0.12, x + 0.12, y, y + 0.5, z - 0.09, z + 0.09, tile=(1, 1))
        people_light.add_mesh(*_sphere_mesh((x, y + h - 0.13, z), 0.13, 8, 5))
    # staffage concentrated where the boardwalk close-up looks down the deck
    for i, x in enumerate((140, 152, 165, 185, 218, 252, 296, 338, 380)):
        z = SHORE(x) + rng.uniform(9.6, 14.4)
        y = DECK_Y
        h = rng.uniform(1.55, 1.88)
        body = people_pale if i % 3 == 0 else people_dark
        body.box(x - 0.16, x + 0.16, y + 0.48, y + h - 0.24, z - 0.11, z + 0.11,
                 tile=(1, 1))
        body.box(x - 0.12, x + 0.12, y, y + 0.5, z - 0.09, z + 0.09, tile=(1, 1))
        people_light.add_mesh(*_sphere_mesh((x, y + h - 0.13, z), 0.13, 8, 5))
    scene.add("Boardwalk_People", people_dark, scene.mats.solid(
        "People_Dark", (0.07, 0.08, 0.09), roughness=0.7))
    scene.add("Boardwalk_PeoplePale", people_pale, scene.mats.solid(
        "People_Pale", (0.52, 0.52, 0.48), roughness=0.7))
    scene.add("Boardwalk_PeopleHeads", people_light, scene.mats.solid(
        "People_Skin", (0.58, 0.42, 0.31), roughness=0.6))


def _sphere_mesh(center, radius, seg=10, rings=6):
    m = trimesh.creation.uv_sphere(radius=radius, count=[seg, rings])
    m.apply_translation(center)
    return m.vertices, m.faces


# ---------------------------------------------------------------------------
# marina, breakwater, lighthouse
# ---------------------------------------------------------------------------

def build_marina(scene: Scene):
    m = scene.mats
    # Floating main pontoon
    b = MeshBuilder()
    b.box(240, 444, 0.35, 0.95, 93.0, 97.0, tile=(4, 4), top=True)
    scene.add("Marina_MainPontoon", b, m.wood())
    # white flotation collar / edge strip
    b = MeshBuilder()
    b.box(239.4, 444.6, 0.22, 1.02, 92.4, 93.0, tile=(2, 2))
    b.box(239.4, 444.6, 0.22, 1.02, 97.0, 97.6, tile=(2, 2))
    scene.add("Marina_PontoonEdges", b, m.solid("Dock_Foam", (0.72, 0.73, 0.69), roughness=0.7))

    # Ramp from the shore down to the floating pontoon.
    ramp_x = 300.0
    z0, z1 = SHORE(ramp_x) + 7.0, 97.0
    n = 20
    ramp = MeshBuilder()
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        za = z0 + (z1 - z0) * t0
        zb = z0 + (z1 - z0) * t1
        ya = DECK_Y + 0.05 + (1.02 - DECK_Y - 0.05) * t0
        yb = DECK_Y + 0.05 + (1.02 - DECK_Y - 0.05) * t1
        ramp.add_quad((ramp_x - 1.9, ya + 0.12, za), (ramp_x + 1.9, ya + 0.12, za),
                      (ramp_x + 1.9, yb + 0.12, zb), (ramp_x - 1.9, yb + 0.12, zb),
                      (0, i / n * 6), (1, i / n * 6), (1, (i + 1) / n * 6), (0, (i + 1) / n * 6))
    scene.add("Marina_Gangway", ramp, m.solid("Gangway_Deck", (0.36, 0.33, 0.27), roughness=0.62))

    # Finger docks + fenders + cleats.
    fingers = MeshBuilder()
    fenders = MeshBuilder()
    x_positions = np.arange(255, 436, 8.0)
    for x in x_positions:
        fingers.box(x - 0.9, x + 0.9, 0.55, 0.95, 72.0, 94.0, tile=(3, 3))
        for z in np.arange(75.0, 94.0, 4.0):
            fenders.cylinder((x - 1.12, z), 0.42, 0.95, 0.16, sections=6)
            fenders.cylinder((x + 1.12, z), 0.42, 0.95, 0.16, sections=6)
    scene.add("Marina_FingerDocks", fingers, m.wood())
    scene.add("Marina_Fenders", fenders, m.solid("Fender_White", (0.78, 0.78, 0.74), roughness=0.55))

    # Access opening / small gates in railing omitted at this scale.
    # Boats, mostly in the finger berths.
    boat_specs = []
    for i, x in enumerate(x_positions[:-1]):
        if i % 4 == 3:
            # occasional empty slip
            continue
        boat_specs.append((x + 4.0, 82.0, 90 + (i % 2) * 180, 9.8 + 0.55 * (i % 3),
                           i % 5 == 0, i))
    # A sparse outer row gives the marina more depth when seen from the sea.
    for i in range(7):
        boat_specs.append((265 + i * 25 + (i % 2) * 4, 55 - (i % 3) * 4,
                           78 + i * 13, 10.5 + 0.8 * (i % 2), i % 3 == 0, 30 + i))
    # small service / motor boats
    for i, (bx, bz, ang) in enumerate([(425, 66, 15), (235, 78, 200), (240, 54, 75)]):
        _add_motorboat(scene, f"Marina_ServiceBoat_{i+1}", bx, bz, ang, 7.5, 2.4, m)
    for i, (bx, bz, heading, length, sail_up, seed) in enumerate(boat_specs):
        _add_sailboat(scene, f"Sailboat_{i+1:02d}", bx, bz, heading,
                      length, _sail=sail_up, seed=seed, mats=m,
                      name_color=(i % 4 == 0))
    # A few yachts out in the bay, under sail.
    for i, (bx, bz, heading, length) in enumerate([(-40, -85, 72, 14.0), (135, -165, 104, 17.0),
                                                    (560, -210, 58, 12.5)]):
        _add_sailboat(scene, f"Bay_Sailboat_{i+1}", bx, bz, heading, length,
                      _sail=True, seed=100 + i, mats=m, offshore=True)
    # additional foreground regatta boats animate the water
    for i, (bx, bz, heading, length) in enumerate([(-260, -390, 88, 17.0),
                                                    (300, -350, 128, 19.0),
                                                    (-60, -520, 65, 15.5)]):
        _add_sailboat(scene, f"Foreground_Sailboat_{i+1}", bx, bz, heading, length,
                      _sail=True, seed=220 + i, mats=m, offshore=True)
    # Mooring buoys
    buoys = MeshBuilder()
    for i in range(8):
        x = 230 + i * 26 + (i % 2) * 5
        z = 25 + (i % 3) * 8
        buoys.cylinder((x, z), -0.1, 0.45, 0.32, radius_top=0.2, sections=8)
    scene.add("Marina_Buoys", buoys, m.solid("Buoy_Orange", (0.85, 0.25, 0.05), roughness=0.5))

    # Marina office / sailing centre on the quay, with a sign facing the bay.
    build_marina_office(scene)


def _boat_builders():
    return {
        "hull": MeshBuilder(),
        "hull_dark": MeshBuilder(),
        "deck": MeshBuilder(),
        "trim": MeshBuilder(),
        "mast": MeshBuilder(),
        "sail": MeshBuilder(),
        "glass": MeshBuilder(),
        "rig": MeshBuilder(),
    }


def _transform_builder_append(dst: MeshBuilder, src: MeshBuilder, x, z, heading_deg):
    ang = math.radians(heading_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    for p in src.vertices:
        px, py, pz = p
        wx = x + px * ca - pz * sa
        wz = z + px * sa + pz * ca
        dst.vertices.append((wx, py, wz))
    base = len(dst.vertices) - len(src.vertices)
    dst.faces.extend([(a + base, b + base, c + base) for a, b, c in src.faces])
    dst.uvs.extend(src.uvs)


def _boat_geom(b: dict, length: float, beam: float, mast_h: float,
               sail_up: bool, seed: int, name_color=False):
    l, w = length, beam
    # hull outline, bow at +Z
    outline = [
        (-0.34 * w, -0.5 * l), (0.34 * w, -0.5 * l),
        (0.5 * w, -0.1 * l), (0.38 * w, 0.28 * l),
        (0.0, 0.5 * l), (-0.38 * w, 0.28 * l),
        (-0.5 * w, -0.1 * l),
    ]
    bottom = scale_poly(outline, 0.62, 0.78)
    hb = b["hull"]
    hb.tapered_prism(bottom, [(x, z) for x, z in outline], -0.25, 1.05,
                     tile=(3, 3), cap_top=True)
    # waterline stripe / dark boot top
    db = b["hull_dark"]
    db.prism(scale_poly(outline, 1.005, 1.002), 0.18, 0.34, tile=(3, 3),
             cap_top=False)
    # deck surface
    deck = scale_poly(outline, 0.92, 0.94)
    dkb = b["deck"]
    dkb.prism(deck, 1.055, 1.09, tile=(2, 2), cap_top=True)
    # cabin / coachroof
    cb = b["trim"]
    cb.box(-0.60 * w, 0.58 * w, 1.09, 1.72, -0.25 * l, 0.16 * l, tile=(2, 2))
    # side windows
    gb = b["glass"]
    for sx in (-0.61 * w, 0.55 * w):
        gb.box(sx, sx + 0.06 * w, 1.30, 1.58, -0.19 * l, 0.08 * l, tile=(2, 2))
    # cockpit
    cb.box(-0.46 * w, 0.46 * w, 1.08, 1.20, -0.43 * l, -0.25 * l, tile=(2, 2))
    # mast
    mb = b["mast"]
    mast_z = 0.02 * l
    mb.cylinder((0.0, mast_z), 1.09, 1.09 + mast_h, 0.075, radius_top=0.045, sections=8)
    # boom / furled sail cover
    boom_len = 0.42 * l
    trim = b["trim"]
    trim.box(-0.08, 0.08, 1.09 + mast_h * 0.31, 1.09 + mast_h * 0.31 + 0.12,
             mast_z - boom_len, mast_z + 0.2, tile=(1, 1))
    # spreader
    mb.box(-0.9, 0.9, 1.09 + mast_h * 0.62, 1.09 + mast_h * 0.62 + 0.06,
           mast_z - 0.05, mast_z + 0.05, tile=(1, 1))
    # rigging
    rb = b["rig"]
    for (ex, ey, ez) in [(0, 1.15, 0.48 * l), (0, 1.15, -0.47 * l),
                         (-0.44 * w, 1.15, 0.1 * l), (0.44 * w, 1.15, 0.1 * l)]:
        add_tube_path(rb, [(0.0, 1.09 + mast_h, mast_z), (ex, ey, ez)], 0.014, sections=4)
    if sail_up:
        # mainsail and jib; the camera sees these boats from the bay
        m_top = (0.0, 1.09 + mast_h * 0.94, mast_z - 0.05)
        m_tack = (0.0, 1.16, mast_z - boom_len)
        m_clew = (0.0, 1.16, mast_z + 0.2)
        sb = b["sail"]
        sail = make_sail(m_top, m_tack, m_clew, belly=0.9)
        append_trimesh(sb, sail)
        jib_top = (0.0, 1.09 + mast_h * 0.83, mast_z + 0.02)
        jib_tack = (0.0, 1.16, 0.49 * l)
        jib_clew = (0.0, 1.5 + mast_h * 0.48, mast_z + 0.1)
        append_trimesh(sb, make_sail(jib_top, jib_tack, jib_clew, belly=0.7))
    if name_color:
        # a fabric dodger / canvas detail on some boats
        cb.box(-0.48 * w, 0.48 * w, 1.70, 1.86, -0.40 * l, -0.24 * l, tile=(1, 1))


def _add_sailboat(scene: Scene, name: str, x, z, heading, length, _sail, seed,
                  mats: Materials, name_color=False, offshore=False):
    b = _boat_builders()
    _boat_geom(b, length, max(2.6, length * 0.31), length * 1.25 + 2,
               _sail, seed, name_color)
    # merge into world-space material meshes
    specs = [
        ("hull", mats.solid("Boat_Hull_White", (0.82, 0.83, 0.80), roughness=0.26, metallic=0.05)),
        ("hull_dark", mats.solid("Boat_Hull_Navy", (0.02, 0.06, 0.10), roughness=0.2, metallic=0.1)),
        ("deck", mats.solid("Boat_Deck", (0.45, 0.31, 0.18), roughness=0.58)),
        ("trim", mats.solid("Boat_Trim", (0.58, 0.42, 0.20), roughness=0.35, metallic=0.4)),
        ("mast", mats.solid("Mast_Alu", (0.72, 0.74, 0.75), roughness=0.28, metallic=0.75)),
        ("sail", mats.solid("Sail_White", (0.93, 0.92, 0.87), roughness=0.62, double_sided=True)),
        ("glass", mats.solid("Car_Glass", (0.07, 0.12, 0.16), roughness=0.08, metallic=0.55)),
        ("rig", mats.solid("Rigging", (0.16, 0.17, 0.17), roughness=0.4, metallic=0.4)),
    ]
    # Offset the boat so it sits between fingers (x is slip centre)
    for key, mat in specs:
        src = b[key]
        if len(src.faces) == 0:
            continue
        dst = MeshBuilder()
        _transform_builder_append(dst, src, x, z, heading)
        scene.add(f"{name}_{key}", dst, mat)


def _add_motorboat(scene: Scene, name, x, z, heading, length, beam, mats):
    b = _boat_builders()
    # simple motor yacht: low wedge hull and a small wheelhouse
    l, w = length, beam
    outline = [(-0.5 * w, -0.45 * l), (0.5 * w, -0.45 * l), (0.42 * w, 0.2 * l),
               (0.0, 0.5 * l), (-0.42 * w, 0.2 * l)]
    b["hull"].tapered_prism(scale_poly(outline, 0.55, 0.72), outline, -0.2, 0.9,
                            tile=(2, 2), cap_top=True)
    b["trim"].box(-0.36 * w, 0.36 * w, 0.9, 1.65, -0.28 * l, 0.15 * l, tile=(2, 2))
    b["glass"].box(-0.38 * w, 0.38 * w, 1.25, 1.52, -0.24 * l, 0.11 * l, tile=(2, 2))
    b["trim"].box(-0.08 * w, 0.08 * w, 1.65, 2.0, -0.05 * l, 0.18 * l, tile=(1, 1))
    specs = [
        ("hull", mats.solid("Boat_Hull_White", (0.82, 0.83, 0.80), roughness=0.26, metallic=0.05)),
        ("trim", mats.solid("Boat_Trim", (0.58, 0.42, 0.20), roughness=0.35, metallic=0.4)),
        ("glass", mats.solid("Car_Glass", (0.07, 0.12, 0.16), roughness=0.08, metallic=0.55)),
    ]
    for key, mat in specs:
        if len(b[key].faces):
            dst = MeshBuilder()
            _transform_builder_append(dst, b[key], x, z, heading)
            scene.add(f"{name}_{key}", dst, mat)


def _add_luxury_yacht(scene: Scene, name, x, z, heading, length, beam, mats):
    b = _boat_builders()
    l, w = length, beam
    outline = [(-0.5 * w, -0.46 * l), (0.5 * w, -0.46 * l), (0.38 * w, 0.15 * l),
               (0.0, 0.5 * l), (-0.38 * w, 0.15 * l)]
    b["hull"].tapered_prism(scale_poly(outline, 0.42, 0.72), outline, -0.35, 1.15,
                            tile=(4, 4), cap_top=True)
    b["deck"].prism(scale_poly(outline, 0.9, 0.92), 1.16, 1.22, tile=(2, 2), cap_top=True)
    b["trim"].box(-0.35 * w, 0.35 * w, 1.22, 2.1, -0.27 * l, 0.2 * l, tile=(3, 3))
    b["trim"].box(-0.30 * w, 0.30 * w, 2.1, 2.85, -0.23 * l, 0.13 * l, tile=(3, 3))
    b["glass"].box(-0.36 * w, 0.36 * w, 1.55, 2.0, -0.22 * l, 0.18 * l, tile=(3, 3))
    b["glass"].box(-0.31 * w, 0.31 * w, 2.25, 2.70, -0.20 * l, 0.11 * l, tile=(3, 3))
    # radar arch
    b["mast"].box(-0.02, 0.02, 2.85, 3.7, 0.04 * l, 0.07 * l, tile=(1, 1))
    b["mast"].box(-0.55, 0.55, 3.55, 3.64, 0.04 * l, 0.08 * l, tile=(1, 1))
    specs = [
        ("hull", mats.solid("Yacht_Hull", (0.88, 0.89, 0.86), roughness=0.22, metallic=0.12)),
        ("deck", mats.solid("Boat_Deck", (0.45, 0.31, 0.18), roughness=0.58)),
        ("trim", mats.solid("Yacht_Trim", (0.09, 0.11, 0.13), roughness=0.25, metallic=0.5)),
        ("glass", mats.solid("Car_Glass", (0.07, 0.12, 0.16), roughness=0.08, metallic=0.55)),
        ("mast", mats.solid("Mast_Alu", (0.72, 0.74, 0.75), roughness=0.28, metallic=0.75)),
    ]
    for key, mat in specs:
        if len(b[key].faces):
            dst = MeshBuilder()
            _transform_builder_append(dst, b[key], x, z, heading)
            scene.add(f"{name}_{key}", dst, mat)


def build_marina_office(scene: Scene):
    m = scene.mats
    # A low, horizontal sailing-centre pavilion tucked behind the boardwalk.
    b = MeshBuilder()
    b.box(300, 390, LAND_Y + 0.2, LAND_Y + 1.1, 160, 210, tile=(5, 5), top=True)
    scene.add("MarinaOffice_Plinth", b, m.granite())
    # glass curtain wall volume
    b = MeshBuilder()
    b.box(305, 385, LAND_Y + 1.1, LAND_Y + 10.5, 168, 202, tile=(16, 16), top=False)
    scene.add("MarinaOffice_Glass", b, m.glass("Glass_Azure"))
    # roof plane and eaves
    b = MeshBuilder()
    b.box(299, 391, LAND_Y + 10.5, LAND_Y + 11.6, 162, 208, tile=(4, 4), top=True,
          uv_top=(4, 4))
    scene.add("MarinaOffice_Roof", b, m.metal_white())
    # white mullions / colonnade
    b = MeshBuilder()
    for x in np.arange(307, 385, 8.0):
        b.box(x - 0.22, x + 0.22, LAND_Y + 1.1, LAND_Y + 10.5, 166.8, 167.4, tile=(1, 1))
    b.box(304.5, 385.5, LAND_Y + 6.8, LAND_Y + 7.15, 166.7, 167.4, tile=(2, 2))
    scene.add("MarinaOffice_Mullions", b, m.metal_white())
    # Sign on the roof edge, facing the water.
    _add_sign_plane(scene, "Sign_OlympicMarina", "MarinaOffice_Sign",
                    338, 167.85, LAND_Y + 3.0, 20.0, 5.4, facing="south")
    # flag row along the quay
    for i, x in enumerate(np.arange(260, 441, 30)):
        c = [m.solid("Flag_Blue", (0.05, 0.18, 0.34), roughness=0.7, double_sided=True),
             m.solid("Flag_Yellow", (0.88, 0.67, 0.10), roughness=0.7, double_sided=True),
             m.solid("Flag_Red", (0.60, 0.06, 0.08), roughness=0.7, double_sided=True),
             m.solid("Flag_Green", (0.05, 0.26, 0.15), roughness=0.7, double_sided=True),
             m.solid("Flag_Cyan", (0.06, 0.37, 0.45), roughness=0.7, double_sided=True)][i % 5]
        add_flag(scene, f"QuayFlag_{i+1}", x, SHORE(x) + 6.2, LAND_Y + 0.2,
                 height=10.5, flag_mat=c, flag_size=(2.8, 1.7))


def build_breakwater(scene: Scene):
    m = scene.mats
    pts = [(560, SHORE(560) + 2.0), (548, 44), (530, 18), (511, -10),
           (493, -34), (474, -51), (457, -60)]
    # walkway
    left, right = ribbon_edges(pts, 9.0)
    b = MeshBuilder()
    b.ribbon_top(left, right, [3.05] * len(left), tile=(4, 4), add_sides=True, thickness=0.7)
    scene.add("Breakwater_Walkway", b, m.granite())
    # stone kerb + railing posts on both sides
    for side in (0, 1):
        edge = left if side == 0 else right
        ppts = [(p[0], p[1]) for p in edge]
        b = MeshBuilder()
        for x, z in ppts:
            base = 3.1
            b.box(x - 0.06, x + 0.06, base, base + 1.02, z - 0.06, z + 0.06, tile=(1, 1))
        scene.add(f"Breakwater_RailingPosts_{side}", b, m.solid(
            "Railing_Metal", (0.12, 0.14, 0.15), roughness=0.4, metallic=0.65))
        tb = MeshBuilder()
        add_tube_path(tb, [(x, 4.12, z) for x, z in ppts], 0.035, sections=5)
        add_tube_path(tb, [(x, 3.55, z) for x, z in ppts], 0.015, sections=4)
        scene.add(f"Breakwater_RailingCables_{side}", tb, m.solid(
            "Railing_Cable", (0.52, 0.53, 0.52), roughness=0.3, metallic=0.75))
    # rock armour along both sides
    rocks = MeshBuilder()
    rng = random.Random(14)
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        dx, dz = p1[0] - p0[0], p1[1] - p0[1]
        ln = math.hypot(dx, dz)
        nx, nz = -dz / ln, dx / ln
        for t in np.linspace(0, 1, 6, endpoint=False):
            for s in (-1, 1):
                off = s * (4.8 + rng.uniform(0, 2.5))
                bx = p0[0] + dx * t + nx * off
                bz = p0[1] + dz * t + nz * off
                r = rng.uniform(1.2, 3.0)
                append_trimesh(rocks, ico_blob((bx, rng.uniform(-0.4, 0.8), bz),
                                               (r, r * 0.65, r), seed=rng.randint(0, 99999),
                                               subdiv=1, noise=0.24))
    scene.add("Breakwater_Rocks", rocks, m.solid("Rock_Grey", (0.30, 0.31, 0.29), roughness=0.9))
    # flags along the breakwater like the famous Qingdao "lover's dam"
    cols = [m.solid("Flag_Blue", (0.05, 0.18, 0.34), roughness=0.7, double_sided=True),
            m.solid("Flag_Red", (0.60, 0.06, 0.08), roughness=0.7, double_sided=True),
            m.solid("Flag_Yellow", (0.88, 0.67, 0.10), roughness=0.7, double_sided=True),
            m.solid("Flag_White", (0.88, 0.88, 0.84), roughness=0.7, double_sided=True),
            m.solid("Flag_Green", (0.05, 0.26, 0.15), roughness=0.7, double_sided=True)]
    for i, (x, z) in enumerate(pts[1:-1]):
        # inward side flagpoles
        add_flag(scene, f"BreakwaterFlag_{i+1}", x + 4.0, z + 3.6, 3.1,
                 height=8.5, flag_mat=cols[i % len(cols)], flag_size=(2.4, 1.5))
    build_lighthouse(scene, 457, -60, 4.2)


def build_lighthouse(scene: Scene, x: float, z: float, platform_y: float):
    m = scene.mats
    white = m.solid("Lighthouse_White", (0.84, 0.83, 0.79), roughness=0.33, metallic=0.08)
    cream = m.solid("Lighthouse_Cream", (0.74, 0.71, 0.63), roughness=0.4)
    gold = m.metal_gold()
    # circular stone platform
    b = MeshBuilder()
    add_cyl(b, x, z, 2.2, 4.35, 9.5, 9.5, sections=48)
    b.cylinder((x, z), 4.35, 4.55, 9.5, radius_top=9.2, sections=48)
    scene.add("Lighthouse_BasePlatform", b, m.granite())
    # base door + small service room, placed to the east of the tower
    b = MeshBuilder()
    b.box(x + 4.0, x + 12.0, 4.55, 7.4, z - 6.0, z + 1.0, tile=(3, 3), top=True)
    scene.add("Lighthouse_ServiceRoom", b, white)
    # dark doorway on the seaward face
    b = MeshBuilder()
    b.box(x + 6.2, x + 7.5, 4.55, 6.9, z - 6.08, z - 5.97, tile=(1, 1))
    scene.add("Lighthouse_Door", b, m.solid("Door_Navy", (0.025, 0.055, 0.08), roughness=0.35, metallic=0.3))
    # tower body
    b = MeshBuilder()
    b.cylinder((x, z), 4.5, 31.8, 3.25, radius_top=2.05, sections=64)
    scene.add("Lighthouse_Tower", b, white)
    # subtle cream bands
    b = MeshBuilder()
    for y in (10.0, 16.0, 22.0, 27.8):
        r = 3.25 + (2.05 - 3.25) * ((y - 4.5) / (31.8 - 4.5))
        b.cylinder((x, z), y, y + 0.22, r + 0.05, sections=48)
    b.cylinder((x, z), 4.55, 4.85, 3.30, sections=48)
    scene.add("Lighthouse_Bands", b, cream)
    # porch on the seaward side
    b = MeshBuilder()
    b.box(x - 1.5, x + 1.5, 4.55, 5.1, z - 6.1, z - 3.8, tile=(2, 2), top=True)
    scene.add("Lighthouse_Porch", b, cream)
    # vertical windows facing the sea
    for y in (12.0, 18.0, 24.0):
        b = MeshBuilder()
        b.box(x - 0.22, x + 0.22, y, y + 1.8, z + 3.02, z + 3.18, tile=(1, 1))
        scene.add(f"Lighthouse_Window_{int(y)}", b, m.solid(
            "Door_Navy", (0.025, 0.055, 0.08), roughness=0.35, metallic=0.3))
    # gallery deck and railing
    b = MeshBuilder()
    b.cylinder((x, z), 31.8, 32.35, 3.85, radius_top=3.55, sections=48)
    scene.add("Lighthouse_Gallery", b, white)
    b = MeshBuilder()
    n = 24
    for i in range(n):
        a = math.tau * i / n
        px, pz = x + 3.6 * math.cos(a), z + 3.6 * math.sin(a)
        b.box(px - 0.045, px + 0.045, 32.35, 33.35, pz - 0.045, pz + 0.045, tile=(1, 1))
    # ring handrails as small segments
    for rr, yy in ((3.6, 33.35), (3.6, 32.85)):
        for i in range(n):
            a0, a1 = math.tau * i / n, math.tau * (i + 1) / n
            p0 = (x + rr * math.cos(a0), yy, z + rr * math.sin(a0))
            p1 = (x + rr * math.cos(a1), yy, z + rr * math.sin(a1))
            tube = make_tube([p0, p1], 0.025, sections=4)
            append_trimesh(b, tube)
    scene.add("Lighthouse_GalleryRailing", b, m.solid(
        "Railing_Metal", (0.12, 0.14, 0.15), roughness=0.4, metallic=0.65))
    # lantern room: glazing, vertical mullions, warm lens
    b = MeshBuilder()
    add_cyl(b, x, z, 32.35, 35.55, 2.7, 2.55, sections=32)
    scene.add("Lighthouse_LanternGlass", b, m.solid(
        "Lantern_Glass", (0.66, 0.82, 0.85), roughness=0.05, metallic=0.15,
        alpha=0.32, double_sided=True))
    b = MeshBuilder()
    for i in range(12):
        a = math.tau * i / 12
        px, pz = x + 2.66 * math.cos(a), z + 2.66 * math.sin(a)
        b.box(px - 0.05, px + 0.05, 32.35, 35.55, pz - 0.05, pz + 0.05, tile=(1, 1))
    b.cylinder((x, z), 35.4, 35.7, 2.82, sections=32)
    b.cylinder((x, z), 32.35, 32.55, 2.82, sections=32)
    scene.add("Lighthouse_LanternMullions", b, gold)
    b = MeshBuilder()
    b.cylinder((x, z), 33.0, 35.0, 1.28, radius_top=1.10, sections=20)
    scene.add("Lighthouse_Lens", b, m.solid(
        "Lantern_Lens", (1.0, 0.82, 0.42), roughness=0.05, metallic=0.0,
        emission=(1.0, 0.63, 0.18)))
    # dome roof
    rings = 16
    seg = 48
    vs = []
    faces = []
    for j in range(rings + 1):
        t = j / rings
        theta = t * math.pi / 2
        rr = 2.85 * math.cos(theta)
        yy = 35.55 + 2.1 * math.sin(theta)
        for i in range(seg):
            a = math.tau * i / seg
            vs.append((x + rr * math.cos(a), yy, z + rr * math.sin(a)))
    for j in range(rings):
        for i in range(seg):
            i2 = (i + 1) % seg
            a = j * seg + i; b2 = j * seg + i2
            c = (j + 1) * seg + i2; d = (j + 1) * seg + i
            faces.append((a, b2, c)); faces.append((a, c, d))
    dome = trimesh.Trimesh(vertices=np.array(vs), faces=np.array(faces), process=False)
    scene.add_raw("Lighthouse_Dome", dome, white)
    # finial
    b = MeshBuilder()
    b.cylinder((x, z), 37.6, 39.4, 0.16, radius_top=0.03, sections=8)
    b.cylinder((x, z), 37.25, 37.65, 0.28, radius_top=0.18, sections=8)
    scene.add("Lighthouse_Finial", b, gold)
    # sign near the tower base, facing the bay
    _add_sign_plane(scene, "Sign_Lighthouse", "Lighthouse_Sign",
                    x + 8.0, z - 6.2, 4.6, 6.2, 3.1, facing="south")
    # base flag
    add_flag(scene, "LighthouseFlag", x + 7.5, z + 4.0, 4.55, height=9.0,
             flag_mat=m.texture("Flag_China"), flag_size=(2.7, 1.8))


def _add_sign_plane(scene: Scene, mat_name: str, obj_name: str, cx: float,
                    front_z: float, bottom_y: float, width: float, height: float,
                    facing="south"):
    """Add a thin panel with a legible sign texture."""
    y0, y1 = bottom_y, bottom_y + height
    x0, x1 = cx - width / 2, cx + width / 2
    b = MeshBuilder()
    # dark backing volume, just behind the sign face
    if facing == "south":
        depth0, depth1 = front_z - 0.12, front_z
        b.box(x0 - 0.25, x1 + 0.25, y0 - 0.18, y1 + 0.18, depth0, depth1,
              tile=(4, 4))
        # face with u=0 at +X so text reads correctly from the sea
        b.add_quad((x1, y0, front_z - 0.13), (x0, y0, front_z - 0.13),
                   (x0, y1, front_z - 0.13), (x1, y1, front_z - 0.13),
                   (0, 1), (1, 1), (1, 0), (0, 0))
    else:
        depth0, depth1 = front_z, front_z + 0.12
        b.box(x0 - 0.25, x1 + 0.25, y0 - 0.18, y1 + 0.18, depth0, depth1, tile=(4, 4))
        b.add_quad((x0, y0, front_z + 0.13), (x1, y0, front_z + 0.13),
                   (x1, y1, front_z + 0.13), (x0, y1, front_z + 0.13),
                   (0, 1), (1, 1), (1, 0), (0, 0))
    scene.add(obj_name, b, scene.mats.texture(mat_name))


# ---------------------------------------------------------------------------
# Qingdao International Conference Center
# ---------------------------------------------------------------------------

CCX = -250.0
CCZ = 242.0
CC_BASE = 5.0


def _add_vertical_face(b: MeshBuilder, p0t, p1t, p0b, p1b, outward, uv0=(0, 0),
                       uv1=(1, 0), uv2=(1, 1), uv3=(0, 1)):
    """Add a quad with its normal facing ``outward``."""
    n = np.cross(np.asarray(p1t) - np.asarray(p0t),
                 np.asarray(p0b) - np.asarray(p0t))
    if np.dot(n, np.asarray(outward)) >= 0:
        b.add_quad(p0t, p1t, p1b, p0b, uv0, uv1, uv2, uv3)
    else:
        b.add_quad(p0b, p1b, p1t, p0t, uv3, uv2, uv1, uv0)


def _bezier(p0, p1, p2, p3, n=24):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, dtype=float)[None, :] for p in (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def _build_roof_shell(b: MeshBuilder, cx, cz, hx, hz, top_center, top_edge,
                      corner_uplift, thickness=1.25, nx=80, nz=44,
                      corner_horns=True, horn_size=1.0, trim_builder=None,
                      fascia_layers=3, slope_power=1.55, tile_ribs=0):
    def hfun(x, z):
        ax = abs((x - cx) / hx)
        az = abs((z - cz) / hz)
        m = max(ax, az)
        return (top_center - (top_center - top_edge) * (m ** slope_power)
                + corner_uplift * ((ax * az) ** 3))

    xs = np.linspace(cx - hx, cx + hx, nx)
    zs = np.linspace(cz - hz, cz + hz, nz)
    b.height_surface(xs, zs, hfun, uv_scale=(4.0, 4.0))
    b.height_surface(xs, zs, lambda x, z: hfun(x, z) - thickness,
                     uv_scale=(4.0, 4.0), flip=True)

    tb = trim_builder if trim_builder is not None else b
    # standing-seam ribs run down the two main roof slopes
    if tile_ribs:
        for x in np.linspace(cx - hx + 4, cx + hx - 4, tile_ribs):
            pts = [(x, hfun(x, z) + 0.15, z) for z in np.linspace(cz - hz + 1, cz + hz - 1, 30)]
            append_trimesh(tb, make_tube(pts, 0.105, sections=4, cap=False))

    # perimeter fascia
    def edge_loop(side):
        if side == "front":
            pts = [(x, zs[0]) for x in xs]
            out = (0, 0, -1)
        elif side == "back":
            pts = [(x, zs[-1]) for x in reversed(xs)]
            out = (0, 0, 1)
        elif side == "left":
            pts = [(xs[0], z) for z in zs]
            out = (-1, 0, 0)
        else:
            pts = [(xs[-1], z) for z in reversed(zs)]
            out = (1, 0, 0)
        return pts, out

    boundary = []
    for side in ("front", "right", "back", "left"):
        pts, out = edge_loop(side)
        boundary.append((pts, out))
        for i in range(len(pts) - 1):
            x0, z0 = pts[i]
            x1, z1 = pts[i + 1]
            y0, y1 = hfun(x0, z0), hfun(x1, z1)
            p0t = (x0, y0, z0); p1t = (x1, y1, z1)
            p0b = (x0, y0 - thickness, z0); p1b = (x1, y1 - thickness, z1)
            _add_vertical_face(b, p0t, p1t, p0b, p1b, out,
                               (0, 0), (1, 0), (1, 1), (0, 1))

    # layered eave trim
    tb = trim_builder if trim_builder is not None else b
    for layer in range(fascia_layers):
        out_off = 0.6 + 0.65 * layer
        drop = 0.32 + 0.42 * layer
        rad = 0.22 - 0.04 * layer
        loop = []
        for pts, out in boundary:
            for x, z in pts:
                h = hfun(x, z) - thickness - drop
                loop.append((x + out[0] * out_off, h, z + out[2] * out_off))
        # close the loop
        if loop:
            mesh = make_tube(loop + [loop[0]], rad, sections=6, cap=False)
            append_trimesh(tb, mesh)
        # short soffit ribs under the eave
        if layer == 0 and fascia_layers >= 3:
            for k in range(8, len(xs) - 8, 4):
                x = xs[k]
                z = zs[0]
                y = hfun(x, z) - thickness - 0.45
                tb.box(x - 0.12, x + 0.12, y - 0.65, y + 0.1,
                       z - 0.2, z + 3.0, tile=(1, 1))
            # modern translation of dougong brackets along the eaves
            for side, pts in (("front", [(x, zs[0]) for x in xs]),
                              ("back", [(x, zs[-1]) for x in reversed(xs)])):
                for i in range(6, len(pts) - 6, 3):
                    x, z = pts[i]
                    yedge = hfun(x, z) - thickness - 0.25
                    outward = -1 if side == "front" else 1
                    for lvl in range(3):
                        w = 0.62 - 0.12 * lvl
                        hh = 0.24
                        tb.box(x - w, x + w, yedge - (lvl + 1) * 0.36,
                               yedge - (lvl + 1) * 0.36 + hh,
                               z + outward * (0.25 + 0.18 * lvl),
                               z + outward * (0.25 + 0.18 * lvl + 1.2),
                               tile=(1, 1))

    # upturned corner horns ("flying eaves")
    if corner_horns:
        for sx in (-1, 1):
            for sz in (-1, 1):
                cx0, cz0 = cx + sx * hx, cz + sz * hz
                y0 = hfun(cx0, cz0) - thickness - 0.25
                ox, oz = sx * 1.0, sz * 1.0
                ln = math.hypot(ox, oz)
                ox, oz = ox / ln, oz / ln
                p0 = (cx0 - ox * 0.4, y0, cz0 - oz * 0.4)
                p1 = (cx0 + ox * (2.5 * horn_size), y0 + 0.8 * horn_size,
                      cz0 + oz * (2.5 * horn_size))
                p2 = (cx0 + ox * (6.5 * horn_size), y0 + 3.6 * horn_size,
                      cz0 + oz * (6.5 * horn_size))
                p3 = (cx0 + ox * (11.5 * horn_size), y0 + 6.2 * horn_size,
                      cz0 + oz * (11.5 * horn_size))
                curve = _bezier(p0, p1, p2, p3, n=22)
                mesh = make_tube(curve, np.linspace(0.42, 0.055, len(curve)), sections=7)
                append_trimesh(tb, mesh)
                # small gilded finial at the tip
                tip = curve[-1]
                horn_tip = ico_blob((tip[0], tip[1] + 0.35, tip[2]),
                                    (0.42, 0.7, 0.42), seed=int(sx * 3 + sz * 7 + 20),
                                    subdiv=1, noise=0.1)
                append_trimesh(tb, horn_tip)


def build_conference_center(scene: Scene):
    m = scene.mats
    gold = m.metal_gold()
    stone = m.stone("Stone_Limestone")
    white = m.solid("Column_White", (0.82, 0.80, 0.73), roughness=0.32, metallic=0.05)
    dark_glass = m.solid("Door_Glass", (0.035, 0.08, 0.10), roughness=0.08, metallic=0.5)
    champagne = m.glass("Glass_Champagne")

    # ---- plaza / podium -----------------------------------------------------
    plinth = MeshBuilder()
    plinth.box(CCX - 190, CCX + 190, LAND_Y, CC_BASE, 156, 296, tile=(5, 5), top=True,
               uv_top=(5, 5))
    scene.add("ConferenceCenter_PlazaPlinth", plinth, stone)
    # wide ceremonial steps on the bay axis
    for i in range(3):
        y0 = DECK_Y + (CC_BASE - DECK_Y) * i / 3
        y1 = DECK_Y + (CC_BASE - DECK_Y) * (i + 1) / 3
        z0 = 158 - i * 1.4
        z1 = 164 - i * 1.4
        b = MeshBuilder()
        b.box(CCX - 30, CCX + 30, y0, y1, z0, z1, tile=(5, 5), top=True,
              uv_top=(5, 5))
        scene.add(f"ConferenceCenter_Steps_{i+1}", b, stone)
    # red carpet and gold trim
    b = MeshBuilder()
    b.box(CCX - 4.6, CCX + 4.6, CC_BASE + 0.005, CC_BASE + 0.045, 164, 207,
          tile=(4, 4), top=True, uv_top=(4, 4))
    scene.add("ConferenceCenter_RedCarpet", b, m.solid(
        "Carpet_Red", (0.32, 0.035, 0.035), roughness=0.88))
    for sx in (-1, 1):
        b = MeshBuilder()
        b.box(CCX + sx * 4.9 - 0.14, CCX + sx * 4.9 + 0.14, CC_BASE + 0.005,
              CC_BASE + 0.06, 164, 207, tile=(4, 4), top=True)
        scene.add(f"ConferenceCenter_CarpetTrim_{'L' if sx < 0 else 'R'}", b, gold)
    # reflecting pools flanking the ceremonial walk
    for side in (-1, 1):
        cx = CCX + side * 68
        rim = MeshBuilder()
        rim.box(cx - 30, cx + 30, CC_BASE - 0.2, CC_BASE + 0.28, 171, 188, tile=(4, 4), top=True)
        scene.add(f"ConferenceCenter_PoolRim_{side}", rim, stone)
        water = MeshBuilder()
        water.add_quad((cx - 28.8, CC_BASE + 0.29, 187.3),
                       (cx + 28.8, CC_BASE + 0.29, 187.3),
                       (cx + 28.8, CC_BASE + 0.29, 171.7),
                       (cx - 28.8, CC_BASE + 0.29, 171.7),
                       (0, 0), (1, 0), (1, 1), (0, 1))
        scene.add(f"ConferenceCenter_PoolWater_{side}", water, m.water())
    # low planters and clipped hedges at the plaza edges
    hedge = MeshBuilder()
    for side in (-1, 1):
        for k in range(5):
            x = CCX + side * (135 + 0) + (-50 + k * 25)
            hedge.box(x - 8.0, x + 8.0, CC_BASE + 0.2, CC_BASE + 1.0,
                      168, 174, tile=(2, 2))
    scene.add("ConferenceCenter_PlazaHedges", hedge, m.solid(
        "Hedge_Green", (0.10, 0.22, 0.08), roughness=0.84))

    # ---- main building mass -------------------------------------------------
    body_y0, body_y1 = CC_BASE, CC_BASE + 19.0
    # glass curtain wall volume
    b = MeshBuilder()
    b.box(CCX - 108, CCX + 108, body_y0, body_y1, 206, 278, tile=(16, 16), top=False)
    scene.add("ConferenceCenter_GlassHall", b, champagne)
    # pale stone end cores and base course
    b = MeshBuilder()
    for sx in (-1, 1):
        b.box(CCX + sx * 108 - 7, CCX + sx * 108 + 7, body_y0, body_y1 + 2.0,
              202, 282, tile=(4, 4), top=True, uv_top=(4, 4))
    b.box(CCX - 112, CCX + 112, body_y0, body_y0 + 2.6, 202, 282, tile=(4, 4), top=True)
    scene.add("ConferenceCenter_StoneCores", b, stone)
    # bronze-framed glazing: vertical fins and horizontal bands
    b = MeshBuilder()
    for zf in (205.4, 278.6):
        for x in np.arange(CCX - 102, CCX + 103, 6.2):
            b.box(x - 0.16, x + 0.16, body_y0 + 2.6, body_y1, zf - 0.35, zf + 0.15,
                  tile=(1, 1))
    for y in (9.4, 14.7, 20.0, 24.0):
        b.box(CCX - 110, CCX + 110, y, y + 0.35, 205.2, 207.2, tile=(4, 4))
        b.box(CCX - 110, CCX + 110, y, y + 0.35, 276.8, 278.8, tile=(4, 4))
    for xf in (CCX - 107.2, CCX + 107.2):
        b.box(xf - 0.4, xf + 0.4, body_y0 + 2.6, body_y1, 205, 279, tile=(4, 4))
    scene.add("ConferenceCenter_BronzeMullions", b, gold)

    # central entrance portal, doors and canopy post
    b = MeshBuilder()
    b.box(CCX - 17, CCX + 17, body_y0, body_y0 + 9.2, 203.6, 204.1, tile=(4, 4))
    scene.add("ConferenceCenter_EntranceGlass", b, dark_glass)
    b = MeshBuilder()
    for x in np.arange(CCX - 16, CCX + 17, 4.0):
        b.box(x - 0.16, x + 0.16, body_y0, body_y0 + 9.4, 203.45, 204.2, tile=(1, 1))
    b.box(CCX - 18, CCX + 18, body_y0 + 9.0, body_y0 + 9.7, 203.3, 204.2, tile=(1, 1))
    scene.add("ConferenceCenter_EntranceFrame", b, gold)

    # ---- colonnade: 40 free-standing sail-like columns ---------------------
    cols = MeshBuilder()
    col_trim = MeshBuilder()
    col_positions = []
    for x in np.linspace(CCX - 112, CCX + 112, 14):
        col_positions.append((x, 197.0))
    for x in np.linspace(CCX - 100, CCX + 100, 12):
        col_positions.append((x, 287.0))
    for z in np.linspace(206, 278, 7):
        col_positions.append((CCX - 118, z))
    for z in np.linspace(206, 278, 7):
        col_positions.append((CCX + 118, z))
    assert len(col_positions) == 40
    for ci, (x, z) in enumerate(col_positions):
        # tapered round column, 16-sided, with a bronze base and capital
        cols.cylinder((x, z), CC_BASE, CC_BASE + 16.5, 0.76, radius_top=0.58, sections=16)
        cols.cylinder((x, z), CC_BASE, CC_BASE + 0.55, 0.98, radius_top=0.78, sections=16)
        col_trim.cylinder((x, z), CC_BASE + 16.2, CC_BASE + 16.55, 0.78, radius_top=0.66, sections=16)
        col_trim.cylinder((x, z), CC_BASE + 0.5, CC_BASE + 0.62, 1.04, radius_top=0.85, sections=16)
    scene.add("ConferenceCenter_Colonnade_40Columns", cols, white)
    scene.add("ConferenceCenter_ColumnBronze", col_trim, gold)

    # Chinese lattice screen over the ceremonial entrance.
    lattice = MeshBuilder()
    zl = 203.35
    for x in np.arange(CCX - 17, CCX + 17.1, 2.6):
        lattice.box(x - 0.10, x + 0.10, body_y0, body_y0 + 9.2, zl - 0.08, zl + 0.08,
                    tile=(1, 1))
    for y in np.arange(body_y0 + 1.2, body_y0 + 9.1, 1.55):
        lattice.box(CCX - 17, CCX + 17, y - 0.09, y + 0.09, zl - 0.08, zl + 0.08,
                    tile=(1, 1))
    # small diamond motifs between the grid
    for i, x in enumerate(np.arange(CCX - 15.5, CCX + 16, 5.2)):
        for j, y in enumerate((body_y0 + 2.6, body_y0 + 6.0)):
            for dx, dy in ((0, 0.55), (0, -0.55), (0.55, 0), (-0.55, 0)):
                lattice.box(x + dx - 0.08, x + dx + 0.08, y + dy - 0.08, y + dy + 0.08,
                            zl - 0.08, zl + 0.08, tile=(1, 1))
    scene.add("ConferenceCenter_EntranceLattice", lattice, gold)

    # entablature / architrave ring
    b = MeshBuilder()
    for z, w in ((197.0, 232), (287.0, 232)):
        b.box(CCX - w / 2, CCX + w / 2, CC_BASE + 16.7, CC_BASE + 19.2,
              z - 0.85, z + 0.85, tile=(4, 4), top=True)
    for x in (CCX - 118, CCX + 118):
        b.box(x - 0.85, x + 0.85, CC_BASE + 16.7, CC_BASE + 19.2,
              198, 286, tile=(4, 4), top=True)
    scene.add("ConferenceCenter_Entablature", b, gold)
    # deep bronze soffit under the colonnade
    b = MeshBuilder()
    b.box(CCX - 119, CCX + 119, CC_BASE + 19.2, CC_BASE + 19.6,
          196, 288, tile=(4, 4), top=False)
    scene.add("ConferenceCenter_Soffit", b, m.solid(
        "Bronze_Deep", (0.19, 0.14, 0.08), roughness=0.34, metallic=0.75))

    # ---- main flying roof ---------------------------------------------------
    roof = MeshBuilder()
    roof_trim = MeshBuilder()
    _build_roof_shell(roof, CCX, CCZ, 132, 50, CC_BASE + 38.0, CC_BASE + 21.5,
                      8.2, thickness=1.35, nx=86, nz=46, corner_horns=True,
                      horn_size=1.6, trim_builder=roof_trim, slope_power=0.82,
                      tile_ribs=30)
    scene.add("ConferenceCenter_FlyingRoof", roof, gold)
    scene.add("ConferenceCenter_FlyingRoofTrim", roof_trim, gold)
    # four raised hip ridges lead the eye up to the flying corners
    ridge_b = MeshBuilder()
    for sx in (-1, 1):
        for sz in (-1, 1):
            pts = []
            for t in np.linspace(0, 1, 24):
                xx = CCX + sx * 132 * t
                zz = CCZ + sz * 50 * t
                m_ = abs(t)
                yy = ((CC_BASE + 38.0)
                      - ((CC_BASE + 38.0) - (CC_BASE + 21.5)) * (m_ ** 0.82)
                      + 8.2 * ((abs(t) * abs(t)) ** 3))
                pts.append((xx, yy + 0.34, zz))
            append_trimesh(ridge_b, make_tube(pts, np.linspace(0.55, 0.18, len(pts)),
                                              sections=6, cap=False))
    scene.add("ConferenceCenter_HipRidges", ridge_b, gold)
    # central ridge beam and its upturned ends
    b = MeshBuilder()
    b.box(CCX - 46, CCX + 46, CC_BASE + 38.05, CC_BASE + 39.15, CCZ - 0.9, CCZ + 0.9,
          tile=(4, 4), top=True)
    for sx in (-1, 1):
        p0 = (CCX + sx * 46, CC_BASE + 38.6, CCZ)
        p1 = (CCX + sx * 51, CC_BASE + 39.0, CCZ)
        p2 = (CCX + sx * 55, CC_BASE + 40.3, CCZ)
        p3 = (CCX + sx * 57, CC_BASE + 41.8, CCZ)
        append_trimesh(b, make_tube(_bezier(p0, p1, p2, p3, 14),
                                    np.linspace(0.28, 0.05, 14), sections=6))
    scene.add("ConferenceCenter_Ridge", b, gold)

    # ---- signage ------------------------------------------------------------
    # A freestanding bronze-and-stone name wall at the plaza edge stays legible
    # from the water and leaves the glazed entrance and its lattice unobscured.
    sign_x = CCX - 58.0
    sign_z = 166.0
    base = MeshBuilder()
    base.box(sign_x - 13.0, sign_x + 13.0, CC_BASE, CC_BASE + 0.95,
             sign_z - 1.2, sign_z + 1.2, tile=(4, 4), top=True, uv_top=(4, 4))
    scene.add("ConferenceCenter_SignPlinth", base, stone)
    _add_sign_plane(scene, "Sign_ConferenceCenter", "ConferenceCenter_NameSign",
                    sign_x, sign_z - 1.3, CC_BASE + 0.95, 24.0, 3.5, facing="south")
    # slim bronze supports behind the panel
    b = MeshBuilder()
    for dx in (-8.5, 8.5):
        b.box(sign_x + dx - 0.18, sign_x + dx + 0.18, CC_BASE + 0.95,
              CC_BASE + 4.45, sign_z - 1.5, sign_z - 1.1, tile=(1, 1))
    scene.add("ConferenceCenter_SignSupports", b, gold)

    # flags on the plaza
    add_flag(scene, "ConferenceCenter_FlagChina", CCX - 42, 166, CC_BASE + 0.02,
             height=19.0, flag_mat=m.texture("Flag_China"), flag_size=(4.2, 2.8))
    add_flag(scene, "ConferenceCenter_FlagBlue", CCX + 42, 166, CC_BASE + 0.02,
             height=19.0, flag_mat=m.solid("Flag_SCO", (0.04, 0.22, 0.38), roughness=0.7,
                                           double_sided=True), flag_size=(4.2, 2.8))

    # gilded bollards along the ceremonial walk
    b = MeshBuilder()
    for side in (-1, 1):
        for z in np.arange(160, 204, 5.0):
            x = CCX + side * 8.0
            b.cylinder((x, z), CC_BASE, CC_BASE + 0.95, 0.12, radius_top=0.08, sections=8)
    scene.add("ConferenceCenter_Bollards", b, gold)

    # ---- plaza tree framing -------------------------------------------------
    canopies = {k: MeshBuilder() for k in ("A", "B", "C", "D")}
    trunks = MeshBuilder()
    rng = random.Random(1818)
    for side in (-1, 1):
        for k in range(4):
            x = CCX + side * (145 + k * 13) + rng.uniform(-2, 2)
            z = 202 + (k % 2) * 8
            _add_tree(canopies, trunks, x, z, rng.uniform(1.0, 1.25), rng, subdiv=2,
                      ground=CC_BASE)
    mats = {
        "A": m.solid("Tree_Green_A", (0.13, 0.24, 0.09), roughness=0.82),
        "B": m.solid("Tree_Green_B", (0.18, 0.30, 0.11), roughness=0.8),
        "C": m.solid("Tree_Green_C", (0.22, 0.34, 0.14), roughness=0.78),
        "D": m.solid("Tree_Green_D", (0.09, 0.19, 0.07), roughness=0.85),
    }
    for k, b in canopies.items():
        scene.add(f"ConferenceCenter_Trees_{k}", b, mats[k])
    scene.add("ConferenceCenter_TreeTrunks", trunks, m.solid(
        "Tree_Trunk", (0.20, 0.14, 0.09), roughness=0.86))


# ---------------------------------------------------------------------------
# Fushan Bay CBD skyline
# ---------------------------------------------------------------------------

TOWERS = [
    # front row
    dict(x=-500, z=380, w=42, d=36, h=72,  glass="Glass_Silver",  style="slab",    crown="flat"),
    dict(x=-420, z=350, w=32, d=32, h=96,  glass="Glass_Teal",    style="chamfer", crown="flat"),
    dict(x=-335, z=400, w=48, d=36, h=64,  glass="Glass_Azure",   style="podium",  crown="flat"),
    dict(x=-255, z=352, w=34, d=32, h=84,  glass="Glass_Silver",  style="slab",    crown="mech"),
    dict(x=-170, z=382, w=40, d=32, h=58,  glass="Glass_Ribbon",  style="slab",    crown="flat"),
    dict(x=-90,  z=352, w=30, d=32, h=105, glass="Glass_Graphite",style="chamfer", crown="mech"),
    dict(x=-8,   z=392, w=38, d=34, h=70,  glass="Glass_Champagne",style="podium", crown="flat"),
    dict(x=78,   z=354, w=40, d=30, h=90,  glass="Glass_Ribbon",  style="slab",    crown="flat"),
    dict(x=162,  z=390, w=36, d=32, h=66,  glass="Glass_Silver",  style="chamfer", crown="mech"),
    dict(x=246,  z=352, w=36, d=32, h=100, glass="Glass_Teal",    style="slab",    crown="flat"),
    dict(x=332,  z=392, w=46, d=36, h=74,  glass="Glass_Azure",   style="podium",  crown="flat"),
    dict(x=422,  z=354, w=38, d=32, h=92,  glass="Glass_Silver",  style="slab",    crown="mech"),
    dict(x=505,  z=390, w=42, d=36, h=62,  glass="Glass_Champagne",style="chamfer",crown="flat"),
    # mid row
    dict(x=-505, z=475, w=40, d=38, h=150, glass="Glass_Champagne",style="taper",  crown="crown"),
    dict(x=-420, z=520, w=44, d=40, h=188, glass="Glass_Silver",  style="oval",    crown="crown"),
    dict(x=-330, z=458, w=38, d=36, h=162, glass="Glass_Graphite",style="chamfer", crown="mech"),
    dict(x=-246, z=520, w=48, d=44, h=206, glass="Glass_Azure",   style="setback", crown="angled", landmark=True),
    dict(x=-155, z=455, w=36, d=34, h=142, glass="Glass_Teal",    style="slab",    crown="flat"),
    dict(x=-76,  z=512, w=42, d=38, h=178, glass="Glass_Ribbon",  style="taper",   crown="crown"),
    dict(x=10,   z=458, w=36, d=36, h=150, glass="Glass_Silver",  style="chamfer", crown="mech"),
    # twin towers, handled together
    dict(x=85,   z=535, w=36, d=36, h=216, glass="Glass_Ribbon",  style="slab",    crown="angled", twin="A"),
    dict(x=151,  z=535, w=36, d=36, h=216, glass="Glass_Ribbon",  style="slab",    crown="angled", twin="B"),
    dict(x=236,  z=472, w=46, d=40, h=170, glass="Glass_Champagne",style="slab",  crown="crown"),
    dict(x=324,  z=528, w=40, d=38, h=154, glass="Glass_Teal",    style="taper",   crown="mech"),
    dict(x=412,  z=470, w=46, d=42, h=186, glass="Glass_Silver",  style="oval",    crown="crown"),
    dict(x=505,  z=525, w=36, d=34, h=132, glass="Glass_Azure",   style="chamfer", crown="flat"),
    # back row
    dict(x=-505, z=630, w=46, d=42, h=185, glass="Glass_Champagne",style="taper",  crown="crown"),
    dict(x=-405, z=690, w=42, d=40, h=220, glass="Glass_Silver",  style="oval",    crown="angled"),
    dict(x=-305, z=618, w=42, d=40, h=172, glass="Glass_Teal",    style="chamfer", crown="mech"),
    dict(x=-205, z=690, w=48, d=44, h=236, glass="Glass_Silver",  style="setback", crown="crown", landmark=True),
    dict(x=-98,  z=620, w=44, d=42, h=270, glass="Glass_Graphite",style="setback", crown="spire", landmark=True),
    dict(x=12,   z=700, w=44, d=40, h=202, glass="Glass_Azure",   style="taper",   crown="mech"),
    dict(x=125,  z=632, w=48, d=44, h=246, glass="Glass_Azure",   style="oval",    crown="crown", landmark=True),
    dict(x=235,  z=700, w=40, d=38, h=212, glass="Glass_Teal",    style="chamfer", crown="angled"),
    dict(x=338,  z=625, w=48, d=42, h=190, glass="Glass_Champagne",style="setback",crown="crown"),
    dict(x=438,  z=692, w=42, d=40, h=226, glass="Glass_Silver",  style="taper",   crown="spire"),
    dict(x=530,  z=625, w=38, d=36, h=166, glass="Glass_Azure",   style="slab",    crown="mech"),
    # western extension: a taller secondary cluster balances the bay panorama
    dict(x=-610, z=455, w=42, d=38, h=132, glass="Glass_Teal",    style="chamfer", crown="mech"),
    dict(x=-690, z=540, w=46, d=42, h=198, glass="Glass_Azure",   style="oval",    crown="crown"),
    dict(x=-620, z=620, w=44, d=40, h=224, glass="Glass_Silver",  style="setback", crown="angled"),
    dict(x=-760, z=640, w=40, d=38, h=176, glass="Glass_Champagne",style="taper",  crown="crown"),
    dict(x=-700, z=720, w=48, d=44, h=246, glass="Glass_Graphite",style="setback", crown="spire"),
    dict(x=-805, z=520, w=36, d=34, h=148, glass="Glass_Ribbon",  style="slab",    crown="flat"),
    # western headland skyline, filling the right side of the bay panorama
    dict(x=-875, z=450, w=40, d=36, h=138, glass="Glass_Teal",    style="chamfer", crown="mech"),
    dict(x=-885, z=560, w=42, d=40, h=208, glass="Glass_Champagne",style="taper",  crown="crown"),
    dict(x=-955, z=650, w=46, d=42, h=258, glass="Glass_Silver",  style="setback", crown="angled"),
    dict(x=-1025, z=545, w=40, d=38, h=186, glass="Glass_Azure",  style="oval",    crown="crown"),
    dict(x=-1005, z=745, w=46, d=42, h=278, glass="Glass_Graphite",style="setback", crown="spire"),
    dict(x=-1050, z=675, w=38, d=36, h=224, glass="Glass_Teal",   style="taper",   crown="mech"),
]


def _tower_poly(style: str, x, z, w, d, scale=1.0) -> List[Tuple[float, float]]:
    ww, dd = w * scale, d * scale
    if style == "oval":
        return oval_poly(x, z, ww, dd, 32)
    if style in ("chamfer", "setback", "taper", "podium"):
        return chamfer_rect(x, z, ww, dd, min(4.0, min(ww, dd) * 0.13))
    return rect_poly(x, z, ww, dd)


def build_city(scene: Scene):
    m = scene.mats
    rng = random.Random(2018)
    build_city_ground(scene)
    for idx, t in enumerate(TOWERS):
        # Skip one of the twins here; they are generated together.
        if t.get("twin") == "B":
            continue
        if t.get("twin") == "A":
            build_twin_towers(scene, t, TOWERS[idx + 1], idx)
            continue
        build_tower(scene, t, idx)

    # Low-rise retail / cultural pavilions fill the gaps along the waterfront
    # between the conference centre and the towers.
    build_waterfront_pavilions(scene)

    # Street trees in the city and a few pocket parks.
    tree_canopies = {k: MeshBuilder() for k in ("A", "B", "C", "D")}
    tree_trunks = MeshBuilder()
    rng = random.Random(177)
    positions = []
    # park by the marina
    for _ in range(38):
        positions.append((rng.uniform(170, 540), rng.uniform(165, 305), rng.uniform(0.75, 1.2)))
    # western waterfront park
    for _ in range(42):
        positions.append((rng.uniform(-630, -390), rng.uniform(170, 310), rng.uniform(0.75, 1.25)))
    # central green pockets
    for _ in range(24):
        positions.append((rng.uniform(-180, 80), rng.uniform(310, 340), rng.uniform(0.7, 1.0)))
    # extra planting in the new bayfront parks
    for x0, x1 in ((-710, -465), (-50, 125), (140, 285), (435, 650)):
        for _ in range(17):
            x = rng.uniform(x0, x1)
            z = SHORE(x) + rng.uniform(36, 140)
            positions.append((x, z, rng.uniform(0.7, 1.15)))
    # groves on the western headland park
    for _ in range(26):
        x = rng.uniform(-1010, -700)
        z = SHORE(x) + rng.uniform(38, 155)
        positions.append((x, z, rng.uniform(0.65, 1.1)))

    def valid_tree(x, z):
        # keep the ceremonial plaza and the marina pavilion clear
        if -470 < x < -25 and 150 < z < 308:
            return False
        if 288 < x < 402 and 150 < z < 218:
            return False
        return True

    for x, z, s in positions:
        if not valid_tree(x, z):
            continue
        _add_tree(tree_canopies, tree_trunks, x, z, s, rng)
    mats = {
        "A": m.solid("Tree_Green_A", (0.13, 0.24, 0.09), roughness=0.82),
        "B": m.solid("Tree_Green_B", (0.18, 0.30, 0.11), roughness=0.8),
        "C": m.solid("Tree_Green_C", (0.22, 0.34, 0.14), roughness=0.78),
        "D": m.solid("Tree_Green_D", (0.09, 0.19, 0.07), roughness=0.85),
    }
    for k, b in tree_canopies.items():
        scene.add(f"CityTree_Canopy_{k}", b, mats[k])
    scene.add("CityTree_Trunks", tree_trunks, m.solid("Tree_Trunk", (0.20, 0.14, 0.09), roughness=0.86))

    # Palms / low planting at the conference centre will be added in that builder.
    build_cars(scene)


def _tower_trim_mat(m: Materials, glass: str):
    if glass == "Glass_Graphite":
        return m.metal_dark()
    if glass == "Glass_Champagne":
        return m.metal_gold()
    if glass == "Glass_Teal":
        return m.solid("Trim_Silver", (0.60, 0.62, 0.61), roughness=0.32, metallic=0.65)
    return m.metal_white()


def _add_tower_top(scene: Scene, t: dict, idx: int, glass_mat, trim_mat, roof_mat,
                   top_poly, top_y, base_u, base_v):
    name = f"CBD_Tower_{idx+1:02d}"
    style = t.get("crown", "flat")
    roof_b = MeshBuilder()
    trim_b = MeshBuilder()
    # parapet band
    if style in ("flat", "mech"):
        scale = 1.015
        trim_b.prism(scale_poly(top_poly, scale), top_y, top_y + 1.15,
                     tile=(4, 4), cap_top=True)
        top_y += 1.15
    # mechanical screen
    mech_h = 7.0 if t["h"] > 150 else 4.5
    mech_w = t["w"] * 0.30
    mech_d = t["d"] * 0.26
    mech = MeshBuilder()
    mech.box(t["x"] - mech_w / 2, t["x"] + mech_w / 2, top_y, top_y + mech_h,
             t["z"] - mech_d / 2, t["z"] + mech_d / 2, tile=(4, 4),
             top=True, uv_top=(4, 4))
    # louver slats
    for yy in np.arange(top_y + 0.8, top_y + mech_h - 0.3, 1.1):
        mech.box(t["x"] - mech_w / 2 - 0.08, t["x"] - mech_w / 2 + 0.02,
                 yy, yy + 0.35, t["z"] - mech_d / 2, t["z"] + mech_d / 2, tile=(2, 2))
        mech.box(t["x"] + mech_w / 2 - 0.02, t["x"] + mech_w / 2 + 0.08,
                 yy, yy + 0.35, t["z"] - mech_d / 2, t["z"] + mech_d / 2, tile=(2, 2))
    scene.add(f"{name}_Mechanical", mech, roof_mat)
    top_y += mech_h
    spire = MeshBuilder()
    if style == "spire":
        # faceted glass crown, then a slim mast
        pass
    if style == "crown":
        # a crown of vertical gold/silver fins around the roof edge
        n = 14
        for k in range(n):
            a = math.tau * k / n
            px = t["x"] + (t["w"] * 0.44) * math.cos(a)
            pz = t["z"] + (t["d"] * 0.36) * math.sin(a)
            trim_b.box(px - 0.35, px + 0.35, top_y - 5.0, top_y + 3.0,
                       pz - 0.35, pz + 0.35, tile=(1, 1))
        trim_b.prism(scale_poly(top_poly, 0.88), top_y + 3.0, top_y + 4.0,
                     tile=(4, 4), cap_top=True)
        top_y += 4.0
    if style == "angled":
        # a wedge-shaped glass penthouse crown
        wp = rect_poly(t["x"], t["z"], t["w"] * 0.66, t["d"] * 0.6)
        # use a custom sloping roof made of a tapered, slightly rotated cap
        trim_b.prism(scale_poly(wp, 1.03), top_y, top_y + 0.8, tile=(4, 4), cap_top=True)
        top_poly2 = scale_poly(wp, 0.55)
        trim_b.tapered_prism(wp, top_poly2, top_y + 0.8, top_y + 7.0,
                             tile=(4, 4), cap_top=True)
        top_y += 7.0
    if style == "spire":
        trim_b.prism(scale_poly(top_poly, 0.72), top_y, top_y + 1.6,
                     tile=(4, 4), cap_top=True)
        trim_b.tapered_prism(scale_poly(top_poly, 0.64), scale_poly(top_poly, 0.08),
                             top_y + 1.6, top_y + 13.0, tile=(4, 4), cap_top=True)
        top_y += 13.0
    scene.add(f"{name}_Parapet", trim_b, trim_mat)
    scene.add(f"{name}_RoofCap", roof_b, roof_mat)

    # slender antenna + red beacon
    ant = MeshBuilder()
    add_cyl(ant, t["x"], t["z"], top_y, top_y + (18 if t["h"] > 200 else 8),
            0.22, 0.045, sections=6)
    scene.add(f"{name}_Antenna", ant, trim_mat)
    beacon = MeshBuilder()
    bx, bz = t["x"], t["z"]
    by = top_y + (18 if t["h"] > 200 else 8)
    beacon.add_mesh(*_sphere_mesh((bx, by, bz), 0.38, 8, 5))
    scene.add(f"{name}_Beacon", beacon, scene.mats.solid(
        "Beacon_Red", (0.75, 0.03, 0.02), roughness=0.3, metallic=0.1,
        emission=(1.0, 0.02, 0.0)))


def build_tower(scene: Scene, t: dict, idx: int):
    m = scene.mats
    x, z, w, d, H = t["x"], t["z"], t["w"], t["d"], t["h"]
    glass_name = t["glass"]
    glass = m.glass(glass_name)
    trim = _tower_trim_mat(m, glass_name)
    roof_mat = m.metal_dark() if glass_name != "Glass_Champagne" else m.metal_dark()
    base_y = LAND_Y + (0.55 * ((z - SHORE(x)) / 1000.0) ** 2 if z > SHORE(x) else 0)
    # podium
    podium_h = 14.0 if t["style"] != "podium" else 20.0
    pw, pd = w + 18, d + 16
    p = MeshBuilder()
    p.box(x - pw / 2, x + pw / 2, base_y, base_y + podium_h,
          z - pd / 2, z + pd / 2, tile=(6, 6), top=True, uv_top=(4, 4))
    scene.add(f"CBD_Tower_{idx+1:02d}_Podium", p, m.stone("Stone_Limestone"))
    # stone wing accents on the podium's seaward face
    g = MeshBuilder()
    g.box(x - w * 0.38, x + w * 0.38, base_y, base_y + podium_h * 0.72,
          z - pd / 2 - 0.12, z - pd / 2 + 0.1, tile=(12, 12))
    scene.add(f"CBD_Tower_{idx+1:02d}_Lobby", g, glass)
    can = MeshBuilder()
    can.box(x - pw * 0.44, x + pw * 0.44, base_y + podium_h - 0.8,
            base_y + podium_h - 0.35, z - pd / 2 - 2.0, z - pd / 2 + 2.0,
            tile=(4, 4))
    scene.add(f"CBD_Tower_{idx+1:02d}_Canopy", can, trim)

    # tower mass, with a subtle vertical taper and possible setbacks
    y0 = base_y + podium_h
    top_y = base_y + H
    poly0 = _tower_poly(t["style"], x, z, w, d, 1.0)
    # vertical offset for UV so panels meet neatly across setbacks
    uoff = random.random() * 1.2 + idx * 0.07
    if t["style"] == "setback":
        sections = [(0.0, 0.50, 1.00), (0.50, 0.78, 0.86), (0.78, 1.0, 0.68)]
    elif t["style"] == "taper":
        sections = [(0.0, 0.62, 1.00), (0.62, 1.0, 0.82)]
    elif t["style"] == "oval":
        sections = [(0.0, 1.0, 1.00)]
    else:
        sections = [(0.0, 1.0, 1.00)]
    b = MeshBuilder()
    for s_i, (f0, f1, fs) in enumerate(sections):
        yy0 = y0 + (top_y - y0) * f0
        yy1 = y0 + (top_y - y0) * f1
        prev_scale = sections[s_i - 1][2] if s_i > 0 else 1.0
        p0 = _tower_poly(t["style"], x, z, w, d, prev_scale)
        p1 = _tower_poly(t["style"], x, z, w, d, fs)
        b.tapered_prism(p0, p1, yy0, yy1, tile=(16, 16),
                        uv_offset=(uoff, 0.0 if s_i == 0 else 0.02))
        if s_i < len(sections) - 1:
            band = MeshBuilder()
            band.prism(scale_poly(p1, 1.018), yy1 - 0.5, yy1 + 0.55,
                       tile=(4, 4), cap_top=True)
            scene.add(f"CBD_Tower_{idx+1:02d}_Band_{s_i+1}", band, trim)
    top_poly = _tower_poly(t["style"], x, z, w, d, sections[-1][2])
    scene.add(f"CBD_Tower_{idx+1:02d}_Facade", b, glass)

    # crisp corner mullions / silhouette
    tr = MeshBuilder()
    if t["style"] in ("slab", "chamfer", "setback", "taper", "podium") and len(poly0) >= 4:
        # segmented edge posts that follow the tower taper
        for p0, p1 in zip(poly0, top_poly):
            for fa, fb in ((0.0, 0.5), (0.5, 0.98), (0.98, 1.0)):
                xa = p0[0] + (p1[0] - p0[0]) * fa
                za = p0[1] + (p1[1] - p0[1]) * fa
                xb = p0[0] + (p1[0] - p0[0]) * fb
                zb = p0[1] + (p1[1] - p0[1]) * fb
                xm, zm = (xa + xb) / 2, (za + zb) / 2
                ya = y0 + (top_y - y0) * fa
                yb = y0 + (top_y - y0) * fb
                tr.box(xm - 0.32, xm + 0.32, ya, yb + 0.2, zm - 0.32, zm + 0.32,
                       tile=(1, 1))
        # vertical fin rhythm on the seaward façade for the taller towers
        if H > 120:
            zf = z - d / 2
            for xx in np.arange(x - w / 2 + 5.0, x + w / 2 - 3.0, max(7.0, w / 7)):
                tr.box(xx - 0.22, xx + 0.22, y0, top_y - 1.0, zf - 0.75, zf + 0.05,
                       tile=(1, 1))
        # a belt at the top
        tr.prism(scale_poly(top_poly, 1.018), top_y - 0.8, top_y + 0.4,
                 tile=(4, 4), cap_top=True)
    scene.add(f"CBD_Tower_{idx+1:02d}_Trim", tr, trim)

    _add_tower_top(scene, t, idx, glass, trim, roof_mat, top_poly, top_y,
                   uoff, 0)

    # roof furniture
    rf = MeshBuilder()
    for k in range(2):
        ox = x + (-1 if k == 0 else 1) * w * 0.16
        oz = z + (0.18 if k == 0 else -0.2) * d
        rf.box(ox - 2.8, ox + 2.8, base_y + H + 1.6, base_y + H + 3.4,
               oz - 2.0, oz + 2.0, tile=(2, 2), top=True)
    scene.add(f"CBD_Tower_{idx+1:02d}_RoofPlant", rf, m.metal_white())


def build_twin_towers(scene: Scene, a: dict, b: dict, idx: int):
    m = scene.mats
    for off, t in enumerate((a, b)):
        build_tower(scene, t, idx + off)
    xa, xb = a["x"], b["x"]
    za, zb = a["z"], b["z"]
    ybridge = LAND_Y + 85
    span = abs(xb - xa) - a["w"] * 0.5 - b["w"] * 0.5 + 2
    bridge = MeshBuilder()
    # glazed skybridge with a white frame; it is a signature of many Chinese
    # twin-tower CBD developments
    bridge.box(min(xa, xb) + a["w"] * 0.35, max(xa, xb) - b["w"] * 0.35,
               ybridge, ybridge + 7.0, (za + zb) / 2 - 5.0,
               (za + zb) / 2 + 5.0, tile=(16, 16))
    scene.add(f"CBD_TwinSkybridge_{idx+1}", bridge, m.glass("Glass_Azure"))
    tr = MeshBuilder()
    tr.box(min(xa, xb) + a["w"] * 0.33, max(xa, xb) - b["w"] * 0.33,
           ybridge - 0.7, ybridge, (za + zb) / 2 - 5.4,
           (za + zb) / 2 + 5.4, tile=(4, 4))
    tr.box(min(xa, xb) + a["w"] * 0.33, max(xa, xb) - b["w"] * 0.33,
           ybridge + 7.0, ybridge + 7.7, (za + zb) / 2 - 5.4,
           (za + zb) / 2 + 5.4, tile=(4, 4))
    scene.add(f"CBD_TwinSkybridgeTrim_{idx+1}", tr, m.metal_white())
    # rooftop lattice between the two angled crowns
    lats = MeshBuilder()
    for k in range(8):
        zz = (za + zb) / 2 - 4.0 + k * 1.1
        lats.box(min(xa, xb) + a["w"] * 0.3, max(xa, xb) - b["w"] * 0.3,
                 LAND_Y + 120 + k * 0.0, LAND_Y + 120.3 + k * 0.0,
                 zz, zz + 0.18, tile=(1, 1))
    # (kept minimal to avoid clutter; bridge is the main feature)


def build_waterfront_pavilions(scene: Scene):
    m = scene.mats
    rng = random.Random(55)
    # low retail / cultural volumes between the boardwalk and the towers
    for i in range(8):
        x = -520 + i * 125 + rng.uniform(-18, 18)
        z = 305 + rng.uniform(-8, 18)
        w = rng.uniform(48, 78)
        d = rng.uniform(24, 38)
        h = rng.uniform(9, 16)
        b = MeshBuilder()
        b.box(x - w / 2, x + w / 2, LAND_Y + 0.35, LAND_Y + h,
              z - d / 2, z + d / 2, tile=(12, 12), top=True,
              uv_top=(4, 4))
        scene.add(f"WaterfrontPavilion_{i+1}", b, m.glass(
            ["Glass_Azure", "Glass_Champagne", "Glass_Silver"][i % 3]))
        # stone roof cap / canopy
        b = MeshBuilder()
        b.box(x - w / 2 - 2.5, x + w / 2 + 2.5, LAND_Y + h,
              LAND_Y + h + 0.65, z - d / 2 - 2.5, z + d / 2 + 2.5,
              tile=(4, 4), top=True)
        scene.add(f"WaterfrontPavilion_{i+1}_Roof", b, m.metal_white())
    # a small landmark gate on the axis to the conference centre
    b = MeshBuilder()
    b.box(-305, -295, LAND_Y + 0.3, LAND_Y + 7.0, 188, 193, tile=(4, 4), top=True)
    b.box(-205, -195, LAND_Y + 0.3, LAND_Y + 7.0, 188, 193, tile=(4, 4), top=True)
    b.box(-312, -188, LAND_Y + 7.0, LAND_Y + 8.0, 186, 195, tile=(4, 4), top=True)
    scene.add("Waterfront_Gate", b, m.stone("Stone_Limestone"))


def build_cars(scene: Scene):
    m = scene.mats
    # A short seafront avenue in the western park keeps the waterfront alive
    # without putting traffic through the ceremonial plaza.
    road_pts = shore_path(-655, -430, 5.0, 54.0)
    left, right = ribbon_edges(road_pts, 11.0)
    road = MeshBuilder()
    road.ribbon_top(left, right, [LAND_Y + 0.10] * len(left), tile=(8, 8))
    scene.add("West_Avenue", road, m.asphalt())
    marks = MeshBuilder()
    for i in range(0, len(road_pts) - 2, 2):
        x, z = road_pts[i]
        marks.box(x - 1.7, x + 1.7, LAND_Y + 0.115, LAND_Y + 0.135,
                  z - 0.08, z + 0.08, tile=(1, 1))
    scene.add("West_Avenue_Markings", marks, m.solid(
        "Road_Marking", (0.86, 0.85, 0.79), roughness=0.55))

    bodies = {c: MeshBuilder() for c in ("White", "Black", "Silver", "Blue", "Red")}
    glass = MeshBuilder()
    wheels = MeshBuilder()
    colors = list(bodies.keys())
    rng = random.Random(88)
    for i in range(9):
        x = -635 + i * 24 + rng.uniform(-4, 4)
        z = SHORE(x) + 51.5 + rng.uniform(-1.2, 1.2)
        color = colors[i % len(colors)]
        _add_car(bodies[color], glass, wheels, x, z)
    mats = {
        "White": m.solid("Car_White", (0.75, 0.76, 0.74), roughness=0.24, metallic=0.4),
        "Black": m.solid("Car_Black", (0.025, 0.028, 0.03), roughness=0.22, metallic=0.45),
        "Silver": m.solid("Car_Silver", (0.44, 0.46, 0.47), roughness=0.25, metallic=0.55),
        "Blue": m.solid("Car_Blue", (0.05, 0.16, 0.28), roughness=0.24, metallic=0.4),
        "Red": m.solid("Car_Red", (0.38, 0.04, 0.045), roughness=0.25, metallic=0.4),
    }
    for k, b in bodies.items():
        scene.add(f"StreetCar_{k}", b, mats[k])
    scene.add("StreetCar_Glass", glass, m.solid("Car_Glass", (0.07, 0.12, 0.16), roughness=0.08, metallic=0.55))
    scene.add("StreetCar_Wheels", wheels, m.solid("Tyre", (0.025, 0.025, 0.025), roughness=0.8))


def _add_car(body: MeshBuilder, glass: MeshBuilder, wheels: MeshBuilder, x, z):
    y0 = LAND_Y + 0.10
    # lower body
    body.box(x - 2.25, x + 2.25, y0 + 0.32, y0 + 1.02, z - 0.92, z + 0.92,
             tile=(2, 2), top=True, uv_top=(2, 2))
    # glass cabin
    glass.box(x - 1.22, x + 1.18, y0 + 1.02, y0 + 1.58, z - 0.81, z + 0.81,
              tile=(2, 2), top=False)
    # roof
    body.box(x - 1.30, x + 1.26, y0 + 1.56, y0 + 1.66, z - 0.80, z + 0.80,
             tile=(2, 2), top=True)
    # wheels
    for wx in (-1.42, 1.35):
        for wz in (-0.85, 0.85):
            wheels.box(x + wx - 0.20, x + wx + 0.20, y0, y0 + 0.64,
                       z + wz - 0.34, z + wz + 0.34, tile=(1, 1))
    # headlights / taillights
    body.box(x + 2.24, x + 2.28, y0 + 0.62, y0 + 0.82, z - 0.72, z - 0.35, tile=(1, 1))
    body.box(x + 2.24, x + 2.28, y0 + 0.62, y0 + 0.82, z + 0.35, z + 0.72, tile=(1, 1))


# ---------------------------------------------------------------------------
# trees / final vegetation
# ---------------------------------------------------------------------------

def _add_tree(canopies: Dict[str, MeshBuilder], trunks: MeshBuilder,
              x: float, z: float, scale: float, rng: random.Random,
              subdiv: int = 1, ground: float | None = None):
    if ground is None:
        t = (z - SHORE(x)) / 1000.0
        ground = LAND_Y + 0.55 * t * t
    trunk_h = 2.3 * scale + rng.uniform(0.3, 1.1) * scale
    trunk_r = 0.18 * scale
    trunks.cylinder((x, z), ground, ground + trunk_h + 0.7 * scale,
                    trunk_r, radius_top=trunk_r * 0.62, sections=6, cap=False)
    # irregular multi-lobed broadleaf crown; smaller lobes read better at
    # pedestrian scale than a few oversized spheres
    cy = ground + trunk_h + 0.95 * scale
    n = rng.randint(6, 9)
    base_r = rng.uniform(1.35, 2.15) * scale
    blobs = []
    main_ang = rng.uniform(0, math.tau)
    for k in range(n):
        ang = main_ang + math.tau * k / n + rng.uniform(-0.35, 0.35)
        rr = base_r * rng.uniform(0.20, 0.72)
        px = x + math.cos(ang) * rr
        pz = z + math.sin(ang) * rr
        py = cy + rng.uniform(-0.45, 0.8) * scale
        r = base_r * rng.uniform(0.36, 0.62)
        blobs.append((px, py, pz, r, rng.randint(0, 99999)))
    blobs.append((x, cy + 0.65 * scale, z, base_r * 0.60, rng.randint(0, 99999)))
    blobs.append((x - base_r * 0.3, cy + 0.15 * scale, z + base_r * 0.1,
                  base_r * 0.52, rng.randint(0, 99999)))
    primary = rng.choice(("A", "B", "C"))
    for i, (px, py, pz, r, seed) in enumerate(blobs):
        key = primary
        if rng.random() < 0.35:
            key = rng.choice(("A", "B", "C", "D"))
        blob = ico_blob((px, py, pz), (r, r * rng.uniform(0.78, 1.05), r),
                        seed=seed, subdiv=subdiv, noise=0.26)
        append_trimesh(canopies[key], blob)


def build_boardwalk_vegetation(scene: Scene):
    m = scene.mats
    canopies = {k: MeshBuilder() for k in ("A", "B", "C", "D")}
    trunks = MeshBuilder()
    rng = random.Random(31415)
    # Two generous rows of shade trees, with view gaps at the conference
    # centre and marina frontage.
    for row, off, subdiv in ((0, 22.0, 2), (1, 27.4, 1)):
        for x in np.arange(-650, 651, 15.0):
            if -440 < x < -65:
                continue
            if row == 0 and 210 < x < 455:
                continue
            if row == 1 and 290 < x < 405:
                continue
            xx = x + rng.uniform(-3.0, 3.0)
            zz = SHORE(xx) + off + rng.uniform(-1.3, 1.3)
            _add_tree(canopies, trunks, xx, zz, rng.uniform(1.0, 1.42), rng,
                      subdiv=subdiv, ground=LAND_Y + (0.19 if off < 24 else 0.16))
    mats = {
        "A": m.solid("Tree_Green_A", (0.13, 0.24, 0.09), roughness=0.82),
        "B": m.solid("Tree_Green_B", (0.18, 0.30, 0.11), roughness=0.8),
        "C": m.solid("Tree_Green_C", (0.22, 0.34, 0.14), roughness=0.78),
        "D": m.solid("Tree_Green_D", (0.09, 0.19, 0.07), roughness=0.85),
    }
    for k, b in canopies.items():
        scene.add(f"Boardwalk_TreeCanopy_{k}", b, mats[k])
    scene.add("Boardwalk_TreeTrunks", trunks, m.solid(
        "Tree_Trunk", (0.20, 0.14, 0.09), roughness=0.86))


# ---------------------------------------------------------------------------
# assembly / export
# ---------------------------------------------------------------------------

def assemble() -> Scene:
    specs = get_texture_library(force=os.environ.get("REFRESH_TEXTURES") == "1", verbose=True)
    mats = Materials(specs, verbose=True)
    mats.build_commons()
    scene = Scene(mats)
    print("building terrain & water", flush=True)
    build_water(scene)
    build_land(scene)
    build_hills(scene)
    print("building waterfront", flush=True)
    build_boardwalk(scene)
    build_boardwalk_vegetation(scene)
    print("building marina & lighthouse", flush=True)
    build_marina(scene)
    build_breakwater(scene)
    print("building conference centre", flush=True)
    build_conference_center(scene)
    print("building CBD skyline", flush=True)
    build_city(scene)
    return scene


def main():
    scene = assemble()
    tr_scene = scene.build()
    print("objects:", len(scene.geoms), "geometries:", len(tr_scene.geometry), flush=True)
    print("bounds:", tr_scene.bounds.tolist(), flush=True)
    total_v = sum(len(g.vertices) for g in scene.geoms.values())
    total_f = sum(len(g.faces) for g in scene.geoms.values())
    print("vertices:", total_v, "triangles:", total_f, flush=True)
    out_glb = os.path.join(OUT, "Qingdao_FushanBay_CBD.glb")
    extras = {
        "title": "Qingdao Fushan Bay CBD & SCO International Conference Center",
        "title_zh": "青岛浮山湾CBD与青岛国际会议中心",
        "description": (
            "A procedural architectural model of Qingdao's Fushan Bay: crescent "
            "coastline, dense glass-curtain-wall CBD skyline, Qingdao Olympic "
            "Sailing Center with white lighthouse, marina and timber boardwalk, "
            "and the Qingdao International Conference Center with its flying-eave "
            "roof. Real-world scale in metres, Y-up, PBR materials."
        ),
        "coordinate_system": "Y-up, X east, Z north, metres",
        "extent_note": "Bay centreline at X=0; the open sea is toward -Z.",
        "landmark_components": [
            "Qingdao International Conference Center",
            "Qingdao Olympic Sailing Center marina",
            "White lighthouse on the breakwater",
            "Fushan Bay CBD glass skyscraper cluster",
            "Curved timber boardwalk and coastline",
        ],
        "triangle_count": int(total_f),
    }
    scene.export_glb(out_glb, extras=extras)
    size_mb = os.path.getsize(out_glb) / (1024 * 1024)
    print(f"exported {out_glb} ({size_mb:.2f} MB)", flush=True)

    # A small manifest helps downstream use and provenance.
    import json
    manifest = {
        "file": os.path.basename(out_glb),
        "coordinate_system": "Y-up, X east, Z north, metres",
        "bounds": tr_scene.bounds.tolist(),
        "objects": len(scene.geoms),
        "triangles": int(total_f),
        "vertices": int(total_v),
        "materials": sorted({m.name for m in scene.mats.cache.values()}),
        "landmarks": {
            "conference_center": [-250.0, 242.0],
            "lighthouse": [457.0, -60.0],
            "marina": [345.0, 85.0],
            "boardwalk": "curved shoreline, X -660..660",
        },
    }
    with open(os.path.join(OUT, "scene_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("wrote manifest", flush=True)
    return scene


if __name__ == "__main__":
    main()


