"""Procedural PBR texture library for the Qingdao Fushan Bay scene.

All textures are authored in a top-down image convention.  Geometry UVs put
v=0 at the *top* of each fa莽ade panel, which keeps window grids, stone joints
and signage upright in glTF/Blender.

Run directly to generate textures and a contact sheet:
    python qingdao/textures.py
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXDIR = os.path.join(ROOT, "qingdao", "textures")
os.makedirs(TEXDIR, exist_ok=True)

FONT_CN = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_CN_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_EN = r"C:\Windows\Fonts\arialbd.ttf"


# ---------------------------------------------------------------------------
# low-level helpers
# ---------------------------------------------------------------------------

def _smooth_noise(w: int, h: int, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = (rng.random((h, w)) * 255).astype(np.uint8)
    im = Image.fromarray(a, "L").filter(ImageFilter.GaussianBlur(sigma))
    x = np.asarray(im, dtype=np.float32) / 255.0
    x -= x.min()
    if x.max() > 1e-6:
        x /= x.max()
    return x


def _periodic_waves(w: int, h: int, seed: int, n: int = 7,
                    lo: int = 1, hi: int = 7) -> np.ndarray:
    """Seamless, tileable smooth field made of integer-cycle sinusoids."""
    rng = random.Random(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((h, w), dtype=np.float32)
    for _ in range(n):
        kx = rng.randint(lo, hi)
        ky = rng.randint(lo, hi)
        ph = rng.random() * math.tau
        amp = rng.uniform(0.35, 1.0) / (1.0 + 0.3 * (kx + ky))
        out += amp * np.sin(math.tau * (kx * xx / w + ky * yy / h) + ph)
    out -= out.min()
    m = out.max()
    return out / m if m > 1e-6 else out


def _normal_from_height(height: np.ndarray, strength: float = 3.0) -> Image.Image:
    """Create a tangent-space normal map (OpenGL, +Y up) from a height map."""
    h = height.astype(np.float32)
    # Sobel gradients; image Y points down, so invert the green channel.
    gx = (
        np.roll(h, -1, axis=1) * 2
        + np.roll(h, -1, axis=0) * 1
        + np.roll(h, 1, axis=0) * 1
        - np.roll(h, 1, axis=1) * 2
        - np.roll(h, -1, axis=0) * 1
        - np.roll(h, 1, axis=0) * 1
    )
    gy = (
        np.roll(h, 1, axis=0) * 2
        + np.roll(h, 1, axis=1) * 1
        + np.roll(h, -1, axis=1) * 1
        - np.roll(h, -1, axis=0) * 2
        - np.roll(h, 1, axis=1) * 1
        - np.roll(h, -1, axis=1) * 1
    )
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx, ny, nz = nx / ln, ny / ln, nz / ln
    rgb = np.stack([(nx * 0.5 + 0.5), (ny * 0.5 + 0.5), (nz * 0.5 + 0.5)], axis=-1)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), "RGB")

def _orm(rough: np.ndarray, metal: np.ndarray, ao: np.ndarray | None = None) -> Image.Image:
    h, w = rough.shape
    r = np.ones((h, w), dtype=np.float32) if ao is None else np.clip(ao, 0, 1)
    g = np.clip(rough, 0, 1)
    b = np.clip(metal, 0, 1)
    arr = np.stack([r * 255.0, g * 255.0, b * 255.0], axis=-1)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

def _blur_array(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return a.astype(np.float32)
    x = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    x = np.asarray(Image.fromarray(x, "L").filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float32)
    return x / 255.0

def _save_triplet(name: str, base: Image.Image, orm: Image.Image, normal: Image.Image,
                  outdir: str = TEXDIR) -> Dict[str, str]:
    paths = {}
    for suffix, im in (("BaseColor", base), ("ORM", orm), ("Normal", normal)):
        p = os.path.join(outdir, f"{name}_{suffix}.png")
        im.save(p, optimize=True)
        paths[suffix] = p
    return paths

def _tile_rgb(w: int, h: int, colors, weights=None, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(colors), size=(h, w), p=weights)
    cols = np.array(colors, dtype=np.float32)
    return cols[idx]


# ---------------------------------------------------------------------------
# curtain wall glass
# ---------------------------------------------------------------------------

GLASS_SPECS = {
    "Glass_Azure": dict(
        bays=8, floors=4, frame=(29, 38, 46), frame_hi=(92, 108, 120),
        spandrel=(38, 52, 63), mullion_px=6, band_px=43,
        colors=[(62, 111, 141), (77, 128, 158), (91, 143, 170),
                (52, 96, 126), (106, 156, 181), (83, 135, 162)],
        glass_metal=0.84, glass_rough=0.075, warm_blinds=0.11, seed=11,
        reflection=(186, 214, 229), tile=(16.0, 16.0)),
    "Glass_Teal": dict(
        bays=6, floors=4, frame=(24, 38, 40), frame_hi=(105, 119, 116),
        spandrel=(40, 62, 62), mullion_px=7, band_px=48,
        colors=[(58, 121, 119), (73, 145, 141), (91, 164, 155),
                (45, 99, 102), (108, 178, 167), (82, 150, 144)],
        glass_metal=0.82, glass_rough=0.085, warm_blinds=0.09, seed=22,
        reflection=(186, 222, 218), tile=(16.0, 16.0)),
    "Glass_Silver": dict(
        bays=8, floors=4, frame=(47, 52, 58), frame_hi=(155, 163, 168),
        spandrel=(77, 86, 92), mullion_px=5, band_px=34,
        colors=[(139, 157, 171), (166, 184, 195), (121, 140, 155),
                (183, 197, 204), (108, 128, 144), (152, 171, 184)],
        glass_metal=0.9, glass_rough=0.09, warm_blinds=0.06, seed=33,
        reflection=(219, 231, 237), tile=(16.0, 16.0)),
    "Glass_Graphite": dict(
        bays=10, floors=4, frame=(24, 29, 34), frame_hi=(89, 98, 104),
        spandrel=(29, 37, 44), mullion_px=5, band_px=55,
        colors=[(46, 64, 80), (58, 81, 99), (37, 52, 66),
                (70, 94, 112), (49, 68, 85), (63, 88, 106)],
        glass_metal=0.88, glass_rough=0.07, warm_blinds=0.1, seed=44,
        reflection=(144, 177, 197), tile=(16.0, 16.0)),
    "Glass_Champagne": dict(
        bays=6, floors=4, frame=(116, 89, 54), frame_hi=(204, 172, 117),
        spandrel=(92, 78, 58), mullion_px=7, band_px=38,
        colors=[(156, 164, 145), (178, 185, 164), (139, 152, 139),
                (192, 196, 174), (122, 141, 132), (163, 176, 163)],
        glass_metal=0.78, glass_rough=0.08, warm_blinds=0.08, seed=55,
        reflection=(236, 227, 196), tile=(16.0, 16.0)),
    "Glass_Ribbon": dict(
        bays=4, floors=4, frame=(31, 39, 46), frame_hi=(113, 125, 134),
        spandrel=(58, 70, 78), mullion_px=6, band_px=98,
        colors=[(58, 98, 124), (79, 127, 151), (101, 153, 176),
                (45, 81, 104), (122, 168, 190), (69, 114, 139)],
        glass_metal=0.87, glass_rough=0.075, warm_blinds=0.1, seed=66,
        reflection=(205, 225, 236), tile=(16.0, 16.0)),
}


def make_glass(name: str, spec: dict) -> dict:
    w = h = 1024
    bays = spec["bays"]
    floors = spec["floors"]
    bay = w // bays
    floor = h // floors
    rng = random.Random(spec["seed"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Large-scale sky reflection + facade tint.
    v = yy / h
    sky = np.stack([
        0.74 - 0.17 * v,
        0.84 - 0.14 * v,
        0.92 - 0.12 * v,
    ], axis=-1)
    wav = _periodic_waves(w, h, spec["seed"], n=6, lo=1, hi=5)
    sky = sky * (0.88 + 0.22 * wav[..., None])
    img = sky * 0.55

    # Per-bay brightness variation, kept within one coherent glass family.
    cols = np.array(spec["colors"], dtype=np.float32) / 255.0
    refl = np.array(spec["reflection"], dtype=np.float32) / 255.0
    for by in range(floors):
        for bx in range(bays):
            c = cols[(bx * 3 + by * 5 + spec["seed"]) % len(cols)]
            tint = 0.90 + 0.18 * rng.random()
            region = (slice(by * floor, (by + 1) * floor), slice(bx * bay, (bx + 1) * bay))
            refl_mix = 0.07 + 0.22 * rng.random() + 0.05 * (1.0 - by / floors)
            base_pane = np.clip(c * tint, 0, 1) * (1.0 - refl_mix) + refl * refl_mix
            # vertical reflection gradient inside each pane
            ly = (yy[region] - by * floor) / floor
            grad = (1.10 - 0.32 * ly)[..., None]
            img[region] = img[region] * 0.26 + base_pane[None, None, :] * grad * 0.74

    # Broad diagonal reflected clouds (periodic, so the tile is seamless).
    u = xx / w
    vv = yy / h
    streak = np.sin(math.tau * (2.0 * u + 1.0 * vv) + 0.7)
    streak2 = np.sin(math.tau * (1.0 * u - 2.0 * vv) + 2.1)
    glow = (0.5 + 0.5 * streak) ** 5 * 0.28 + (0.5 + 0.5 * streak2) ** 9 * 0.13
    img = img * (1.0 - glow[..., None]) + refl[None, None, :] * glow[..., None]

    # A few panes show slatted interior blinds behind the glass.
    blind_mask = np.zeros((h, w), dtype=np.float32)
    for by in range(floors):
        for bx in range(bays):
            if rng.random() < spec["warm_blinds"]:
                y0 = by * floor + int(0.53 * floor)
                y1 = (by + 1) * floor - int(0.13 * floor)
                x0 = bx * bay + int(0.16 * bay)
                x1 = (bx + 1) * bay - int(0.16 * bay)
                warm = np.array([0.67, 0.64, 0.55], dtype=np.float32) * (0.82 + 0.3 * rng.random())
                slats = 7
                sh = max(2, (y1 - y0) // (slats * 2))
                for k in range(slats):
                    ya = y0 + k * 2 * sh
                    yb = min(y1, ya + sh)
                    img[ya:yb, x0:x1] = img[ya:yb, x0:x1] * 0.46 + warm * 0.54
                    blind_mask[ya:yb, x0:x1] = 0.68

    # Fine dirt / reflection speckle.
    speck = _smooth_noise(w // 2, h // 2, 1.4, spec["seed"] + 5)
    speck = np.asarray(Image.fromarray((speck * 255).astype(np.uint8), "L")
                       .resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    img *= (0.95 + 0.1 * speck[..., None])

    # ---- metal frames / spandrels -----------------------------------------
    frame_mask = np.zeros((h, w), dtype=np.float32)
    band_mask = np.zeros((h, w), dtype=np.float32)
    for bx in range(bays):
        x0 = bx * bay
        frame_mask[:, x0:x0 + spec["mullion_px"]] = 1.0
        # thin centre mullion for a finely divided curtain wall
        cx = x0 + bay // 2
        frame_mask[:, cx:cx + 2] = 1.0
    for by in range(floors):
        y0 = by * floor
        frame_mask[y0:y0 + 7, :] = 1.0
        band_mask[y0 + 7:y0 + spec["band_px"], :] = 1.0

    fc = np.array(spec["frame"], dtype=np.float32) / 255.0
    bc = np.array(spec["spandrel"], dtype=np.float32) / 255.0
    band_var = 0.82 + 0.32 * _periodic_waves(w, h, spec["seed"] + 7, n=5, lo=1, hi=9)[..., None]

    img = img * (1.0 - 0.94 * band_mask[..., None]) + bc * band_var * band_mask[..., None] * 0.94
    img = img * (1.0 - 0.97 * frame_mask[..., None]) + fc * frame_mask[..., None] * 0.97

    # A highlight on the upper edge of the spandrel catches the sun.
    yy_band = (yy.astype(np.int32) % floor) == (spec["band_px"] - 2)
    img[yy_band] = np.clip(img[yy_band] * 0.35 + np.array(spec["frame_hi"]) / 255.0 * 0.65, 0, 1)
    # thin highlight down the left face of each vertical mullion
    xx_mod = xx.astype(np.int32) % bay
    yy_ok = (yy.astype(np.int32) % floor) >= spec["band_px"]
    hi = yy_ok & (xx_mod == spec["mullion_px"])
    img[hi] = np.clip(img[hi] * 0.3 + np.array(spec["frame_hi"]) / 255.0 * 0.7, 0, 1)

    base = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8), "RGB")

    # ---- PBR maps ----------------------------------------------------------
    height = (
        0.62 * _blur_array(frame_mask, 1.0)
        + 0.20 * _blur_array(band_mask, 1.2)
        + 0.10 * blind_mask
        + 0.035 * _periodic_waves(w, h, spec["seed"] + 13, n=8, lo=3, hi=15)
    )
    normal = _normal_from_height(height, strength=8.0)

    rough = (
        spec["glass_rough"] * (1 - frame_mask) * (1 - band_mask)
        + 0.30 * frame_mask
        + 0.46 * band_mask
        + 0.42 * blind_mask
        + 0.025 * _periodic_waves(w, h, spec["seed"] + 17, n=8, lo=2, hi=10)
    )
    metal = (
        spec["glass_metal"] * (1 - frame_mask) * (1 - band_mask)
        + 0.72 * frame_mask
        + 0.55 * band_mask
        + 0.08 * blind_mask
    )
    orm = _orm(rough, metal, np.ones_like(rough) * 0.94)

    # downsample ORM / normal to keep the GLB lean
    normal = normal.resize((512, 512), Image.Resampling.LANCZOS)
    orm = orm.resize((512, 512), Image.Resampling.LANCZOS)
    paths = _save_triplet(name, base, orm, normal)
    return dict(name=name, kind="glass", base=base, orm=orm, normal=normal,
                paths=paths, metallic=spec["glass_metal"],
                roughness=spec["glass_rough"], tile=spec["tile"])


# ---------------------------------------------------------------------------
# stone, paving, wood, metal
# ---------------------------------------------------------------------------

def make_stone_panel(name: str, base_rgb, joint_rgb, tile_m=(6.0, 6.0),
                     cols=4, rows=8, seed=1, res=512, stagger=False,
                     rough=0.68, metal=0.02) -> dict:
    w = h = res
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    low = _periodic_waves(w, h, seed, n=8, lo=1, hi=6)
    hi = _smooth_noise(w, h, 1.1, seed + 1)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:] = np.array(base_rgb, dtype=np.float32) / 255.0
    base *= (0.9 + 0.14 * low[..., None] + 0.08 * hi[..., None])
    # vertical rain streaks / stone veining
    vein = (np.sin(math.tau * (7 * xx / w + 0.5 * low)) * 0.5 + 0.5) ** 10
    base *= (1.0 - 0.055 * vein[..., None])

    px = w / cols
    py = h / rows
    joint = np.zeros((h, w), dtype=np.float32)
    # panel variation
    for r in range(rows):
        for c in range(cols):
            x0 = int(c * px)
            x1 = int((c + 1) * px)
            y0 = int(r * py)
            y1 = int((r + 1) * py)
            f = 0.94 + 0.12 * rng.random()
            base[y0:y1, x0:x1] *= f
            # individual panel mottle
            base[y0:y1, x0:x1] *= (0.96 + 0.08 * rng.random())
    # joints, aligned
    for c in range(cols + 1):
        x = min(w - 1, int(round(c * px)))
        base[:, max(0, x - 2):x + 2] *= 0.72
        joint[:, max(0, x - 2):x + 2] = 1.0
    for r in range(rows + 1):
        y = min(h - 1, int(round(r * py)))
        base[max(0, y - 2):y + 2, :] *= 0.72
        joint[max(0, y - 2):y + 2, :] = 1.0
    base = np.clip(base, 0, 1)

    base_im = Image.fromarray((base * 255).astype(np.uint8), "RGB")
    height = 0.5 * _blur_array(joint, 0.8) + 0.04 * _periodic_waves(w, h, seed + 3, n=8, lo=4, hi=18)
    normal = _normal_from_height(height, strength=4.0).resize((512, 512), Image.Resampling.LANCZOS)
    r = np.full((h, w), rough, dtype=np.float32)
    r += 0.06 * (_periodic_waves(w, h, seed + 4, n=6, lo=3, hi=12) - 0.5)
    r[joint > 0.5] = min(0.92, rough + 0.16)
    m = np.full((h, w), metal, dtype=np.float32)
    orm = _orm(r, m, np.ones_like(r) * (0.85 + 0.15 * (1 - joint)))
    orm = orm.resize((512, 512), Image.Resampling.LANCZOS)
    paths = _save_triplet(name, base_im, orm, normal)
    return dict(name=name, kind="stone", base=base_im, orm=orm, normal=normal,
                paths=paths, metallic=metal, roughness=rough, tile=tile_m)


def make_wood(name="Wood_Deck", seed=101, tile_m=(4.0, 4.0)) -> dict:
    w = h = 1024
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    boards = 22
    bh = h / boards
    base = np.zeros((h, w, 3), dtype=np.float32)
    grain = _periodic_waves(w, h, seed, n=12, lo=1, hi=9)
    fine = _smooth_noise(w, h, 0.8, seed + 1)
    joint = np.zeros((h, w), dtype=np.float32)
    for b in range(boards):
        y0, y1 = int(b * bh), int((b + 1) * bh)
        tone = np.array([128, 94, 64], dtype=np.float32) / 255.0
        tone *= 0.78 + 0.38 * rng.random()
        # weathered teak with sun bleaching
        tint = 0.9 + 0.15 * math.sin(b * 1.7)
        base[y0:y1] = tone * tint
        # grain lines: long, gently wavering
        for g in range(4):
            phase = rng.random() * math.tau
            line = (np.sin(math.tau * (0.8 * xx[y0:y1] / w + 3.0 * yy[y0:y1] / h) + phase) > 0.92)
            base[y0:y1][line] *= 0.84
        base[y0:y1] *= (0.86 + 0.24 * grain[y0:y1, :, None])
        base[y0:y1] *= (0.95 + 0.08 * fine[y0:y1, :, None])
        # board gaps
        j0 = max(0, y0 - 1)
        base[j0:y0 + 1] *= 0.48
        joint[j0:y0 + 1, :] = 1.0
        # staggered butt joints
        for k in range(rng.integers(1, 3)):
            x = int(rng.uniform(0.08, 0.92) * w)
            base[y0:y1, x:x + 2] *= 0.62
            joint[y0:y1, x:x + 2] = 0.8
    base = np.clip(base, 0, 1)
    base_im = Image.fromarray((base * 255).astype(np.uint8), "RGB")
    height = 0.32 * _blur_array(joint, 0.6) + 0.04 * grain
    normal = _normal_from_height(height, strength=2.2).resize((512, 512), Image.Resampling.LANCZOS)
    r = 0.52 + 0.08 * grain + 0.12 * joint
    m = np.zeros_like(r)
    orm = _orm(r, m, 0.9 + 0.1 * (1 - joint))
    orm = orm.resize((512, 512), Image.Resampling.LANCZOS)
    paths = _save_triplet(name, base_im, orm, normal)
    return dict(name=name, kind="wood", base=base_im, orm=orm, normal=normal,
                paths=paths, metallic=0.0, roughness=0.52, tile=tile_m)


def make_brushed_metal(name="Metal_Gold", base_rgb=(188, 151, 94), rib_px=48,
                       rough=0.27, metal=0.92, seed=201, fine_streaks=True,
                       tile_m=(4.0, 4.0)) -> dict:
    w = h = 512
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    low = _periodic_waves(w, h, seed, n=6, lo=1, hi=5)
    streaks = _smooth_noise(32, w, 0.0, seed + 1).repeat(h, axis=0) if False else None
    # vertical brushed streaks
    streak = _smooth_noise(16, h, 0.6, seed + 1)  # w x h? build separately
    streak = np.asarray(Image.fromarray((_smooth_noise(w, 16, 0.5, seed + 2) * 255).astype(np.uint8), "L")
                        .resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    base = np.array(base_rgb, dtype=np.float32) / 255.0
    base = np.clip(base[None, None, :] * (0.9 + 0.1 * low[..., None] + 0.06 * streak[..., None]), 0, 1)
    rib = ((xx.astype(np.int32) % rib_px) < 3)
    hi = ((xx.astype(np.int32) % rib_px) >= 3) & ((xx.astype(np.int32) % rib_px) < 7)
    base[rib] *= 0.7
    base[hi] = np.clip(base[hi] * 0.7 + base[hi] * 0.55 + 0.08, 0, 1)
    base_im = Image.fromarray((base * 255).astype(np.uint8), "RGB")
    height = 0.35 * (xx.astype(np.int32) % rib_px < 4).astype(np.float32) + 0.04 * streak
    normal = _normal_from_height(height, strength=1.8).resize((512, 512), Image.Resampling.LANCZOS)
    r = rough + 0.05 * streak + 0.08 * rib
    orm = _orm(r, np.ones_like(r) * metal, np.ones_like(r) * 0.98)
    orm = orm.resize((512, 512), Image.Resampling.LANCZOS)
    paths = _save_triplet(name, base_im, orm, normal)
    return dict(name=name, kind="metal", base=base_im, orm=orm, normal=normal,
                paths=paths, metallic=metal, roughness=rough, tile=tile_m)


def make_concrete(name="Concrete_Seawall", seed=301, tile_m=(8.0, 8.0)) -> dict:
    w = h = 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    low = _periodic_waves(w, h, seed, n=8, lo=1, hi=6)
    fine = _smooth_noise(w, h, 1.0, seed + 1)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:] = np.array([126, 123, 116], dtype=np.float32) / 255.0
    base *= (0.78 + 0.3 * low[..., None] + 0.08 * fine[..., None])
    # formwork joints and drainage stains
    for x in range(0, w, 128):
        base[:, x:x + 2] *= 0.64
    for y in range(0, h, 170):
        base[y:y + 2, :] *= 0.7
    stain = (_periodic_waves(w, h, seed + 2, n=5, lo=1, hi=4) ** 4)[..., None]
    base *= (1 - 0.12 * stain)
    base_im = Image.fromarray((np.clip(base, 0, 1) * 255.0).astype(np.uint8), "RGB")
    height = 0.02 * fine
    normal = _normal_from_height(height, strength=2.0).resize((512, 512), Image.Resampling.LANCZOS)
    r = 0.82 + 0.06 * (fine - 0.5)
    orm = _orm(r, np.zeros_like(r), 0.8 + 0.2 * (1 - stain[..., 0]))
    orm = orm.resize((512, 512), Image.Resampling.LANCZOS)
    paths = _save_triplet(name, base_im, orm, normal)
    return dict(name=name, kind="stone", base=base_im, orm=orm, normal=normal,
                paths=paths, metallic=0.0, roughness=0.82, tile=tile_m)


def make_grass(name="Ground_Grass", seed=401, tile_m=(8.0, 8.0)) -> dict:
    w = h = 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    low = _periodic_waves(w, h, seed, n=7, lo=1, hi=5)
    mid = _smooth_noise(w, h, 3.0, seed + 1)
    fine = _smooth_noise(w, h, 0.7, seed + 2)
    c1 = np.array([58, 86, 47], dtype=np.float32) / 255.0
    c2 = np.array([92, 112, 64], dtype=np.float32) / 255.0
    c3 = np.array([43, 68, 42], dtype=np.float32) / 255.0
    t = np.clip(0.55 * low + 0.3 * mid + 0.15 * fine, 0, 1)[..., None]
    base = c3 * (1 - t) + c2 * t
    base = np.where(t < 0.45, c3 * 0.6 + c1 * 0.4, base)
    base *= (0.85 + 0.3 * fine[..., None])
    base_im = Image.fromarray((np.clip(base, 0, 1) * 255.0).astype(np.uint8), "RGB")
    height = 0.5 * fine + 0.5 * mid
    normal = _normal_from_height(height, strength=1.2).resize((512, 512), Image.Resampling.LANCZOS)
    r = 0.82 + 0.08 * fine
    orm = _orm(r, np.zeros_like(r), 0.8 + 0.2 * mid)
    orm = orm.resize((512, 512), Image.Resampling.LANCZOS)
    paths = _save_triplet(name, base_im, orm, normal)
    return dict(name=name, kind="grass", base=base_im, orm=orm, normal=normal,
                paths=paths, metallic=0.0, roughness=0.82, tile=tile_m)


def make_asphalt(name="Ground_Asphalt", seed=501, tile_m=(8.0, 8.0)) -> dict:
    w = h = 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    low = _periodic_waves(w, h, seed, n=7, lo=1, hi=5)
    fine = _smooth_noise(w, h, 0.8, seed + 1)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:] = np.array([67, 70, 72], dtype=np.float32) / 255.0
    base *= (0.8 + 0.25 * low[..., None] + 0.14 * fine[..., None])
    base_im = Image.fromarray((np.clip(base, 0, 1) * 255.0).astype(np.uint8), "RGB")
    normal = _normal_from_height(0.5 * fine, strength=1.0).resize((512, 512), Image.Resampling.LANCZOS)
    r = 0.88 + 0.06 * fine
    orm = _orm(r, np.zeros_like(r))
    orm = orm.resize((512, 512), Image.Resampling.LANCZOS)
    paths = _save_triplet(name, base_im, orm, normal)
    return dict(name=name, kind="stone", base=base_im, orm=orm, normal=normal,
                paths=paths, metallic=0.0, roughness=0.88, tile=tile_m)


def make_water(name="Water_Sea", seed=601) -> dict:
    w = h = 1024
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    X = xx / w
    Y = yy / h
    # irregular multi-directional wave spectrum, periodic over the tile
    rng = random.Random(seed)
    height = np.zeros((h, w), dtype=np.float32)
    for i in range(26):
        kx = rng.randint(-11, 11)
        ky = rng.randint(-9, 9)
        if kx == 0 and ky == 0:
            kx = 1
        k = math.hypot(kx, ky)
        amp = (0.55 + 0.45 * rng.random()) / (k ** 1.12)
        ph = rng.uniform(0, math.tau)
        height += amp * np.sin(math.tau * (kx * X + ky * Y) + ph)
    # small-scale capillary chop
    height += 0.045 * _periodic_waves(w, h, seed + 2, n=14, lo=6, hi=35)
    normal = _normal_from_height(height, strength=2.4)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:] = np.array([11, 42, 49], dtype=np.float32) / 255.0
    fres = (height - height.min()) / (height.max() - height.min() + 1e-7)
    base *= (0.82 + 0.3 * fres[..., None])
    base = np.clip(base, 0, 1)
    base_im = Image.fromarray((base * 255).astype(np.uint8), "RGB")
    rough = 0.045 + 0.10 * _smooth_noise(w, h, 1.5, seed + 1)
    rough *= (0.72 + 0.5 * fres)
    rough = np.clip(rough, 0.028, 0.18)
    orm = _orm(rough, np.ones_like(rough) * 0.02)
    orm = orm.resize((1024, 1024), Image.Resampling.LANCZOS)
    paths = _save_triplet(name, base_im, orm, normal)
    return dict(name=name, kind="water", base=base_im, orm=orm, normal=normal,
                paths=paths, metallic=0.02, roughness=0.07, tile=(72.0, 72.0))


# ---------------------------------------------------------------------------
# signage / flags
# ---------------------------------------------------------------------------

def _font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def make_sign_conference(name="Sign_ConferenceCenter") -> dict:
    w, h = 2048, 300
    im = Image.new("RGB", (w, h), (40, 33, 25))
    d = ImageDraw.Draw(im)
    # brushed bronze panel
    rng = np.random.default_rng(77)
    for y in range(h):
        v = 34 + int(7 * math.sin(y * 0.15)) + rng.integers(-2, 3)
        d.line([(0, y), (w, y)], fill=(v + 8, v + 1, v - 10))
    d.rectangle([3, 3, w - 4, h - 4], outline=(186, 148, 90), width=3)
    d.rectangle([12, 12, w - 13, h - 13], outline=(91, 70, 43), width=2)
    f_cn = _font(FONT_CN, 172)
    f_en = _font(FONT_EN, 39)
    gold = (238, 209, 153)
    gold_hi = (255, 235, 186)
    cn = "青岛国际会议中心"
    tw = d.textlength(cn, font=f_cn)
    d.text(((w - tw) / 2, 38), cn, font=f_cn, fill=gold_hi)
    en = "QINGDAO INTERNATIONAL CONFERENCE CENTER"
    tw2 = d.textlength(en, font=f_en)
    d.text(((w - tw2) / 2, 224), en, font=f_en, fill=gold)
    im = im.filter(ImageFilter.GaussianBlur(0.25))
    im.save(os.path.join(TEXDIR, f"{name}_BaseColor.png"), optimize=True)
    # a simple uniform ORM panel (used for the sign)
    orm = Image.new("RGB", (512, 128), (235, 90, 140))
    orm.save(os.path.join(TEXDIR, f"{name}_ORM.png"), optimize=True)
    nrm = Image.new("RGB", (256, 64), (128, 128, 255))
    nrm.save(os.path.join(TEXDIR, f"{name}_Normal.png"), optimize=True)
    return dict(name=name, kind="sign", base=im, orm=orm, normal=nrm,
                metallic=0.55, roughness=0.38, tile=(24.0, 3.5),
                paths={s: os.path.join(TEXDIR, f"{name}_{s}.png")
                       for s in ("BaseColor", "ORM", "Normal")})


def make_sign_marina(name="Sign_OlympicMarina") -> dict:
    w, h = 1536, 512
    im = Image.new("RGB", (w, h), (232, 230, 222))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 18], fill=(24, 55, 82))
    d.rectangle([0, h - 18, w, h], fill=(24, 55, 82))
    f_cn = _font(FONT_CN, 176)
    f_en = _font(FONT_EN, 57)
    cn = "青岛奥帆中心"
    tw = d.textlength(cn, font=f_cn)
    d.text(((w - tw) / 2, 60), cn, font=f_cn, fill=(20, 55, 84))
    en = "QINGDAO OLYMPIC SAILING CENTER"
    tw2 = d.textlength(en, font=f_en)
    d.text(((w - tw2) / 2, 300), en, font=f_en, fill=(63, 90, 105))
    # stylised wave logo
    d.arc([w // 2 - 100, 390, w // 2 + 100, 500], 200, 340, fill=(30, 90, 120), width=8)
    d.arc([w // 2 - 60, 400, w // 2 + 60, 490], 200, 340, fill=(209, 151, 76), width=7)
    im.save(os.path.join(TEXDIR, f"{name}_BaseColor.png"), optimize=True)
    orm = Image.new("RGB", (512, 170), (235, 120, 80))
    orm.save(os.path.join(TEXDIR, f"{name}_ORM.png"), optimize=True)
    nrm = Image.new("RGB", (256, 85), (128, 128, 255))
    nrm.save(os.path.join(TEXDIR, f"{name}_Normal.png"), optimize=True)
    return dict(name=name, kind="sign", base=im, orm=orm, normal=nrm,
                metallic=0.2, roughness=0.5, tile=(18.0, 6.0),
                paths={s: os.path.join(TEXDIR, f"{name}_{s}.png")
                       for s in ("BaseColor", "ORM", "Normal")})


def make_sign_lighthouse(name="Sign_Lighthouse") -> dict:
    w, h = 768, 384
    im = Image.new("RGB", (w, h), (238, 237, 230))
    d = ImageDraw.Draw(im)
    d.rectangle([6, 6, w - 7, h - 7], outline=(20, 63, 91), width=5)
    f1 = _font(FONT_CN, 104)
    f2 = _font(FONT_EN, 33)
    cn = "情人坝灯塔"
    d.text(((w - d.textlength(cn, font=f1)) / 2, 54), cn, font=f1, fill=(19, 59, 87))
    en = "QINGDAO OLYMPIC SAILING CENTER"
    d.text(((w - d.textlength(en, font=f2)) / 2, 190), en, font=f2, fill=(71, 99, 115))
    en2 = "LIGHTHOUSE  ·  FUSHAN BAY"
    d.text(((w - d.textlength(en2, font=f2)) / 2, 250), en2, font=f2, fill=(153, 114, 61))
    im.save(os.path.join(TEXDIR, f"{name}_BaseColor.png"), optimize=True)
    orm = Image.new("RGB", (256, 128), (235, 90, 40))
    orm.save(os.path.join(TEXDIR, f"{name}_ORM.png"), optimize=True)
    nrm = Image.new("RGB", (128, 64), (128, 128, 255))
    nrm.save(os.path.join(TEXDIR, f"{name}_Normal.png"), optimize=True)
    return dict(name=name, kind="sign", base=im, orm=orm, normal=nrm,
                metallic=0.15, roughness=0.52, tile=(6.0, 3.0),
                paths={s: os.path.join(TEXDIR, f"{name}_{s}.png")
                       for s in ("BaseColor", "ORM", "Normal")})


def make_flag_china(name="Flag_China") -> dict:
    w, h = 900, 600
    im = Image.new("RGB", (w, h), (206, 34, 40))
    d = ImageDraw.Draw(im)
    cx, cy = 150, 150
    # five-pointed star
    pts = []
    for k in range(10):
        ang = -math.pi / 2 + k * math.pi / 5
        r = 72 if k % 2 == 0 else 30
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    d.polygon(pts, fill=(250, 214, 56))
    for ang, dist in [(-2.1, 165), (-1.75, 190), (-1.4, 190), (-1.08, 165)]:
        sx, sy = cx + dist * 0.95, cy + dist * 0.55
        p2 = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5 + ang
            r = 24 if k % 2 == 0 else 10
            p2.append((sx + r * math.cos(a), sy + r * math.sin(a)))
        d.polygon(p2, fill=(250, 214, 56))
    im.save(os.path.join(TEXDIR, f"{name}_BaseColor.png"), optimize=True)
    orm = Image.new("RGB", (256, 171), (235, 160, 10))
    orm.save(os.path.join(TEXDIR, f"{name}_ORM.png"), optimize=True)
    nrm = Image.new("RGB", (256, 171), (128, 128, 255))
    nrm.save(os.path.join(TEXDIR, f"{name}_Normal.png"), optimize=True)
    return dict(name=name, kind="flag", base=im, orm=orm, normal=nrm,
                metallic=0.0, roughness=0.7, tile=(6.0, 4.0),
                paths={s: os.path.join(TEXDIR, f"{name}_{s}.png")
                       for s in ("BaseColor", "ORM", "Normal")})


# ---------------------------------------------------------------------------
# library entry point
# ---------------------------------------------------------------------------

def build_texture_library(verbose: bool = True) -> Dict[str, dict]:
    lib: Dict[str, dict] = {}
    # glass variants
    for name, spec in GLASS_SPECS.items():
        if verbose:
            print("texture", name, flush=True)
        lib[name] = make_glass(name, spec)
    # stone / ground
    lib["Stone_Limestone"] = make_stone_panel(
        "Stone_Limestone", (207, 194, 169), (152, 139, 118), seed=7, rough=0.58, metal=0.02)
    lib["Stone_Granite"] = make_stone_panel(
        "Stone_Granite", (177, 176, 169), (128, 127, 122), seed=8, rough=0.48, metal=0.03)
    lib["Stone_Dark"] = make_stone_panel(
        "Stone_Dark", (75, 77, 78), (41, 43, 44), seed=9, rough=0.5, metal=0.05)
    lib["Paving_Plaza"] = make_stone_panel(
        "Paving_Plaza", (186, 177, 161), (132, 125, 112), cols=5, rows=5, seed=10,
        rough=0.7, metal=0.0, tile_m=(5.0, 5.0))
    if verbose:
        print("texture wood/metal/concrete/ground", flush=True)
    lib["Wood_Deck"] = make_wood()
    lib["Metal_Gold"] = make_brushed_metal(
        "Metal_Gold", (202, 157, 86), rib_px=52, rough=0.33, metal=0.56)
    lib["Metal_White"] = make_brushed_metal(
        "Metal_White", (222, 221, 213), rib_px=96, rough=0.34, metal=0.35, seed=202)
    lib["Metal_Dark"] = make_brushed_metal(
        "Metal_Dark", (54, 60, 64), rib_px=64, rough=0.4, metal=0.72, seed=203)
    lib["Concrete_Seawall"] = make_concrete()
    lib["Ground_Grass"] = make_grass()
    lib["Ground_Asphalt"] = make_asphalt()
    lib["Water_Sea"] = make_water()
    if verbose:
        print("texture signs/flags", flush=True)
    lib["Sign_ConferenceCenter"] = make_sign_conference()
    lib["Sign_OlympicMarina"] = make_sign_marina()
    lib["Sign_Lighthouse"] = make_sign_lighthouse()
    lib["Flag_China"] = make_flag_china()
    import json
    meta = {}
    for name, spec in lib.items():
        meta[name] = {
            "metallic": float(spec.get("metallic", 0.0)),
            "roughness": float(spec.get("roughness", 0.5)),
            "tile": [float(v) for v in spec.get("tile", (4.0, 4.0))],
            "kind": spec.get("kind", "other"),
            "paths": {k: os.path.relpath(v, TEXDIR) for k, v in spec["paths"].items()},
        }
    with open(os.path.join(TEXDIR, "library_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return lib


def load_texture_library(verbose: bool = False):
    """Load the generated texture set if all files are present."""
    import json
    meta_path = os.path.join(TEXDIR, "library_meta.json")
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None
    lib = {}
    for name, info in meta.items():
        paths = {k: os.path.join(TEXDIR, v) for k, v in info["paths"].items()}
        if not all(os.path.exists(p) for p in paths.values()):
            return None
        base = Image.open(paths["BaseColor"]).convert("RGB")
        orm = Image.open(paths["ORM"]).convert("RGB")
        nrm = Image.open(paths["Normal"]).convert("RGB")
        lib[name] = dict(name=name, kind=info.get("kind", "other"),
                         base=base, orm=orm, normal=nrm,
                         metallic=info.get("metallic", 0.0),
                         roughness=info.get("roughness", 0.5),
                         tile=tuple(info.get("tile", (4.0, 4.0))),
                         paths=paths)
    if verbose:
        print(f"loaded {len(lib)} cached texture sets", flush=True)
    return lib


def get_texture_library(force: bool = False, verbose: bool = True):
    if not force:
        cached = load_texture_library(verbose=verbose)
        if cached is not None:
            return cached
    return build_texture_library(verbose=verbose)



def make_contact_sheet(lib: Dict[str, dict], path: str) -> None:
    thumbs = []
    for name, spec in lib.items():
        im = spec["base"].copy()
        im.thumbnail((300, 160), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (320, 220), (28, 30, 32))
        tile.paste(im, ((320 - im.width) // 2, 12))
        d = ImageDraw.Draw(tile)
        d.text((12, 188), name, font=_font(FONT_EN, 17), fill=(235, 235, 230))
        thumbs.append(tile)
    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 320, rows * 220), (18, 19, 21))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 320, (i // cols) * 220))
    sheet.save(path, optimize=True)


if __name__ == "__main__":
    lib = build_texture_library()
    sheet_path = os.path.join(ROOT, "qingdao", "renders", "texture_contact_sheet.jpg")
    make_contact_sheet(lib, sheet_path)
    print("Saved", len(lib), "material texture sets to", TEXDIR)
    print("Contact sheet:", sheet_path)

