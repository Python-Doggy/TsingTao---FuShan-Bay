"""Photographic grade and contact sheet for the final Qingdao renders."""

from __future__ import annotations

import os
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "qingdao", "renders", "raw")
FINAL = os.path.join(ROOT, "qingdao", "renders", "final")
os.makedirs(FINAL, exist_ok=True)

FONT_EN = r"C:\Windows\Fonts\arialbd.ttf"
FONT_EN_REG = r"C:\Windows\Fonts\arial.ttf"
FONT_CN = r"C:\Windows\Fonts\msyhbd.ttc"

VIEWS = [
    ("hero_lighthouse", "01_qingdao_fushanbay_hero.png",
     "Lighthouse, marina and the Fushan Bay CBD"),
    ("aerial_bay", "02_qingdao_fushanbay_aerial.png",
     "Curved coastline, boardwalk and the full waterfront"),
    ("conference_center", "03_qingdao_conference_center.png",
     "Qingdao International Conference Center"),
    ("boardwalk", "04_qingdao_boardwalk.png",
     "Seaside timber boardwalk and marina"),
]


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def grade(img: Image.Image, strength=1.0) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    # gentle S-curve and filmic shoulder
    arr = np.clip((arr - 0.5) * 1.03 + 0.5 + 0.006, 0, 1)
    arr = arr * arr * (3 - 2 * arr) * 0.08 + arr * 0.92

    # warm highlights / cool shadows
    luma = arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722
    arr[..., 0] += (luma - 0.5) * 0.022 + 0.002
    arr[..., 2] -= (luma - 0.5) * 0.018
    arr[..., 1] += 0.002

    # saturation
    luma = arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722
    arr = luma[..., None] + (arr - luma[..., None]) * 1.035

    # soft bloom on the highlights (sky, water sparkle, lantern)
    high = np.clip(arr - 0.78, 0, None)
    hi_img = Image.fromarray(np.clip(high * 255, 0, 255).astype(np.uint8), "RGB")
    hi_img = hi_img.filter(ImageFilter.GaussianBlur(radius=max(2, int(w * 0.008))))
    hi = np.asarray(hi_img, dtype=np.float32) / 255.0
    arr = 1.0 - (1.0 - arr) * (1.0 - hi * 0.16)

    # vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w / 2) / (w / 2)
    ny = (yy - h / 2) / (h / 2)
    r = np.sqrt(nx * nx + ny * ny) / 1.35
    vig = 1.0 - 0.10 * np.clip(r, 0, 1) ** 1.8
    arr *= vig[..., None]

    # unsharp mask
    base = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), "RGB")
    blur = base.filter(ImageFilter.GaussianBlur(radius=1.2))
    arr = np.asarray(base, dtype=np.float32) / 255.0
    arr = arr + (arr - np.asarray(blur, dtype=np.float32) / 255.0) * 0.28

    # fine, slightly cool film grain
    rng = np.random.default_rng(2026)
    grain = rng.normal(0, 0.006, size=(h, w, 1)).astype(np.float32)
    grain_color = np.array([0.9, 0.95, 1.05], dtype=np.float32)[None, None, :]
    arr += grain * grain_color
    arr = np.clip(arr, 0, 1)

    return Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), "RGB")

def make_contact_sheet(paths):
    thumbs = []
    for raw_name, final_name, desc in VIEWS:
        im = Image.open(os.path.join(FINAL, final_name)).convert("RGB")
        im.thumbnail((720, 450), Image.Resampling.LANCZOS)
        thumbs.append((im, desc))
    cols = 2
    cell_w, cell_h = 800, 580
    sheet = Image.new("RGB", (cols * cell_w, 2 * cell_h + 140), (17, 20, 23))
    d = ImageDraw.Draw(sheet)
    f_title = font(FONT_CN, 46)
    f_sub = font(FONT_EN_REG, 24)
    f_cap = font(FONT_EN, 23)
    title = "青岛浮山湾 CBD · 青岛国际会议中心"
    d.text((44, 34), title, font=f_title, fill=(244, 238, 227))
    d.text((46, 92), "QINGDAO FUSHAN BAY  /  SCO INTERNATIONAL CONFERENCE CENTER",
           font=f_sub, fill=(185, 193, 195))
    for i, (im, desc) in enumerate(thumbs):
        x = (i % cols) * cell_w + 20
        y = 140 + (i // cols) * cell_h + 18
        card = Image.new("RGB", (cell_w - 40, cell_h - 40), (27, 31, 35))
        card.paste(im, ((cell_w - 40 - im.width) // 2, 16))
        cd = ImageDraw.Draw(card)
        cd.text((20, 480), desc, font=f_cap, fill=(224, 220, 211))
        sheet.paste(card, (x, y))
    out = os.path.join(FINAL, "00_qingdao_contact_sheet.jpg")
    sheet.save(out, quality=92, optimize=True)
    return out

def main():
    outputs = []
    for raw_name, final_name, desc in VIEWS:
        src = os.path.join(RAW, raw_name + ".png")
        if not os.path.exists(src):
            print("missing", src)
            continue
        img = Image.open(src)
        out = grade(img)
        out_path = os.path.join(FINAL, final_name)
        out.save(out_path, optimize=True)
        out.convert("RGB").save(out_path.replace(".png", ".jpg"), quality=92,
                                optimize=True)
        print("graded", out_path)
        outputs.append((raw_name, final_name, desc))
    if len(outputs) == len(VIEWS):
        sheet = make_contact_sheet(outputs)
        print("contact sheet", sheet)
    else:
        print("skipping contact sheet; missing some renders")

if __name__ == "__main__":
    main()
