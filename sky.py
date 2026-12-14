"""Generate a photographic-looking equirectangular sky for the Blender render.

This is an art asset only (not embedded in the GLB).  It gives the hero shots a
blue, partly cloudy East-China-Sea sky with haze and a warm sun, while a real
sun lamp provides the direct light.
"""

from __future__ import annotations

import math
import os
import random

import numpy as np
from PIL import Image, ImageFilter


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, "qingdao", "textures")
RENDERS = os.path.join(ROOT, "qingdao", "renders")
os.makedirs(TEX, exist_ok=True)
os.makedirs(RENDERS, exist_ok=True)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def spherical_noise(dx, dy, dz, seed=0, waves=10, fmin=1.5, fmax=10.0):
    """Seamless band-limited noise on the unit sphere (sum of plane waves)."""
    rng = random.Random(seed)
    out = np.zeros_like(dx)
    for _ in range(waves):
        vx = rng.uniform(-1, 1)
        vy = rng.uniform(-0.7, 0.7)
        vz = rng.uniform(-1, 1)
        ln = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
        vx, vy, vz = vx / ln, vy / ln, vz / ln
        f = rng.uniform(fmin, fmax)
        ph = rng.uniform(0, math.tau)
        amp = rng.uniform(0.55, 1.0)
        out += amp * np.sin(math.tau * f * (vx * dx + vy * dy + vz * dz) + ph)
    out -= out.min()
    out /= (out.max() + 1e-9)
    return out


def fbm_sphere(dx, dy, dz, seed=1):
    n1 = spherical_noise(dx, dy, dz, seed=seed, waves=8, fmin=1.5, fmax=4.5)
    n2 = spherical_noise(dx, dy, dz, seed=seed + 1, waves=10, fmin=4.0, fmax=9.0)
    n3 = spherical_noise(dx, dy, dz, seed=seed + 2, waves=12, fmin=9.0, fmax=20.0)
    return 0.58 * n1 + 0.28 * n2 + 0.14 * n3


def make_sky(width=4096, height=2048, path=None):
    rng = np.random.default_rng(7)
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    lon = (u - 0.5) * math.tau
    lat = (0.5 - v) * math.pi
    clat = np.cos(lat)[:, None]
    dx = clat * np.sin(lon)[None, :]
    dz = clat * np.cos(lon)[None, :]
    dy = np.sin(lat)[:, None].repeat(width, axis=1)
    # slight normalisation
    ln = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
    dx, dy, dz = dx / ln, dy / ln, dz / ln

    # ---- sky gradient -----------------------------------------------------
    elev = np.clip(dy, 0, 1)
    t = np.power(elev, 0.48)
    horizon = np.array([0.70, 0.80, 0.87], dtype=np.float32)
    zenith = np.array([0.075, 0.28, 0.60], dtype=np.float32)
    sky = horizon[None, None, :] * (1 - t[..., None]) + zenith[None, None, :] * t[..., None]
    # warmer horizon band
    warm = np.exp(-elev / 0.075)[..., None] * np.array([0.10, 0.07, 0.035], dtype=np.float32)
    sky = sky + warm
    # below the horizon: sea haze (rarely visible in the final shots)
    below = dy < 0
    sea = np.array([0.18, 0.28, 0.33], dtype=np.float32)
    sky[below] = sea * (0.75 + 0.25 * np.exp(dy[below] * 5.0))[..., None]

    # ---- clouds -----------------------------------------------------------
    cloud_n = fbm_sphere(dx, dy, dz, seed=12)
    # additional stretched (cirrus) field
    cirrus = spherical_noise(dx * 0.55, dy * 1.5, dz * 0.55, seed=23, waves=12,
                             fmin=2.0, fmax=6.0)
    # lower clouds near the horizon, thinner above
    low_band = 0.58 + 0.35 * np.exp(-np.abs(dy) / 0.35)
    mask = smoothstep(0.53, 0.72, cloud_n + 0.06 * low_band - 0.02)
    # a little thin cirrus veil high up
    mask = np.clip(mask + 0.10 * smoothstep(0.64, 0.80, cirrus) * (1 - smoothstep(0.0, 0.8, elev)),
                   0, 1)
    mask *= smoothstep(-0.015, 0.06, dy)
    # soft edge
    mask = mask * 0.92

    # fake cloud illumination: sample the field slightly toward the sun side
    sun = np.array([0.47, 0.69, 0.55], dtype=np.float32)
    sun /= np.linalg.norm(sun)
    sx, sy, sz = sun
    cloud_n2 = fbm_sphere(dx + 0.06 * sx, dy + 0.06 * sy, dz + 0.06 * sz, seed=12)
    shade = smoothstep(0.38, 0.75, cloud_n2)
    shadow_col = np.array([0.56, 0.63, 0.72], dtype=np.float32)
    lit_col = np.array([0.98, 0.975, 0.96], dtype=np.float32)
    cloud_col = shadow_col[None, None, :] * (1 - shade[..., None] * 0.65) + lit_col[None, None, :] * (shade[..., None] * 0.65)
    # warm rim toward the sun
    dot_sun = np.clip(dx * sx + dy * sy + dz * sz, 0, 1)
    rim = np.power(dot_sun, 34) * 0.5
    cloud_col = np.clip(cloud_col + rim[..., None] * np.array([0.16, 0.10, 0.04], dtype=np.float32), 0, 1)

    sky = sky * (1 - mask[..., None]) + cloud_col * mask[..., None]

    # ---- haze near horizon ------------------------------------------------
    haze = np.exp(-np.maximum(dy, 0) / 0.055)[..., None] * 0.55
    haze_col = np.array([0.78, 0.84, 0.88], dtype=np.float32)
    sky = sky * (1 - haze) + haze_col[None, None, :] * haze

    # ---- sun glow (behind camera in the main shot) -----------------------
    cosang = np.clip(dx * sx + dy * sy + dz * sz, -1, 1)
    ang = np.arccos(cosang)
    glow = np.exp(-(ang / 0.12) ** 2) * 0.65 + np.exp(-(ang / 0.55) ** 2) * 0.16
    glow = glow[..., None] * np.array([1.0, 0.84, 0.60], dtype=np.float32)
    sky = np.clip(sky + glow, 0, 1.2)

    # subtle atmospheric blue lift
    sky = np.clip(sky, 0, 1)
    # Slight exposure shaping and dithering
    sky = np.power(sky, 0.92)
    dither = (rng.random((height, width, 1), dtype=np.float32) - 0.5) * (1.0 / 255.0)
    sky = np.clip(sky + dither, 0, 1)

    img = Image.fromarray((sky * 255).astype(np.uint8), "RGB")
    if path is None:
        path = os.path.join(TEX, "Sky_Qingdao_Equirect.png")
    img.save(path, optimize=True)
    small = img.resize((1536, 768), Image.Resampling.LANCZOS)
    small.save(os.path.join(RENDERS, "sky_preview.jpg"), quality=92)
    print("sky", path, img.size)
    return path


if __name__ == "__main__":
    make_sky()
