#!/usr/bin/env python3
"""Generate wallroofer's default 256 x 256 px textures.

Usage: python make_textures.py OUTPUT_DIR

Writes OUTPUT_DIR/generated/*.png and OUTPUT_DIR/materials.json, and creates an
empty OUTPUT_DIR/human folder. A PNG in human/ with the same name wins.
Wall and roof textures tile in both directions. No shadows are baked in.
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

N = 256


def rng_for(name):
    return np.random.default_rng(zlib.crc32(name.encode()))


def noise(rng, sx, sy=None):
    """Periodic smooth noise with unit deviation; sx, sy are blur radii in px."""
    sy = sx if sy is None else sy
    f = np.fft.fft2(rng.normal(size=(N, N)))
    ky, kx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij")
    n = np.fft.ifft2(f * np.exp(-2 * np.pi**2 * ((kx * sx) ** 2 + (ky * sy) ** 2))).real
    return n / n.std()


def paint(rgb, shade):
    """Apply a brightness offset (in 0-255 units) to a colour or an image."""
    return np.clip(np.asarray(rgb, float) + shade[..., None], 0, 255)


def brick(name, rgb, mortar):
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    row = y // 8                                   # 32 courses, 8 bricks wide
    xs = (x + (row % 2) * 16) % N
    tone = rng.normal(0, 9, (32, 8))[row, xs // 32]
    img = paint(rgb, tone + 3 * noise(rng, 1))
    joint = (y % 8 == 0) | (xs % 32 == 0)
    img[joint] = paint(mortar, 3 * noise(rng, 1))[joint]
    return img


def planks(name, rgb, vertical, count=16):
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    w = N // count
    a = x if vertical else y
    grain = noise(rng, 0.7, 14) if vertical else noise(rng, 14, 0.7)
    shade = rng.normal(0, 3, count)[a // w] + 2.5 * grain
    shade = shade - 38 * (a % w == 0) - 12 * (a % w == 1)
    return paint(rgb, shade)


def render(name, rgb):
    rng = rng_for(name)
    return paint(rgb, 2.5 * noise(rng, 0.8) + 2 * noise(rng, 14))


def panel(name, rgb, speckle):
    """One storey-high concrete element with a sealed joint around it."""
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    img = paint(rgb, speckle * noise(rng, 0.6) + 1.5 * noise(rng, 20))
    joint = (x < 2) | (y < 2)
    img[joint] = np.asarray(rgb) * 0.62
    return img


def corrugated(name, rgb):
    x = np.arange(N)
    wave = 15 * np.tanh(2.2 * np.sin(2 * np.pi * x * 16 / N))
    return paint(rgb, np.tile(wave, (N, 1)) + 1.2 * noise(rng_for(name), 10))


def seam_metal(name, rgb):
    """Peltikatto: standing seams run down the slope (vertical in the image)."""
    rng = rng_for(name)
    x = np.tile(np.arange(N), (N, 1)) % 64          # 4 sheets
    shade = 2 * noise(rng, 8, 30) + 26 * (x == 1) + 14 * (x == 2) - 34 * (x == 3)
    img = paint(rgb, shade)
    return img


def felt(name, rgb):
    """Huopakatto: mineral grit with the horizontal overlaps of the rolls."""
    rng = rng_for(name)
    y = np.mgrid[:N, :N][0] % 128
    return paint(rgb, 7 * noise(rng, 0.5) + 2 * noise(rng, 14) - 16 * (y < 2))


def roof_tiles(name, rgb):
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    tone = rng.normal(0, 6, (8, 12))[y // 32, (x * 12 // N)]
    curve = 13 * np.sin(2 * np.pi * x * 12 / N)
    return paint(rgb, tone + curve + 2 * noise(rng, 1) - 34 * (y % 32 < 3))


def gravel(name, rgb):
    rng = rng_for(name)
    return paint(rgb, 15 * noise(rng, 1.1) + 7 * noise(rng, 2.5) + 2 * noise(rng, 25))


def plain(name, rgb):
    return paint(rgb, 1.5 * noise(rng_for(name), 6))


def boards(name, rgb, vertical):
    """Bare concrete cast against boards: faint seams, a different shade for every board, stains and rain streaks."""
    r = rng_for(name)
    n = 16
    shade = np.repeat(r.uniform(-5, 5, n), N // n)[:, None] + np.zeros((N, N))
    shade[::N // n] -= 10
    shade = shade.T if vertical else shade
    return paint(rgb, shade + 3 * noise(r, N / 12) + 2.5 * noise(r, 3, N / 6) + 2 * noise(r, 1))


def patina(name, rgb, streak):
    """Weathered copper or steel: broad sheets with faint vertical streaks."""
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    return paint(rgb, streak * noise(rng, 2, 30) + 0.6 * streak * noise(rng, 16) - 14 * (y % 128 < 2) - 10 * (x % 128 < 2))


def glass_grid(name, frame):
    """A wall of small panes, 4 x 4 to the image, with slightly different glass in each."""
    rng = rng_for(name)
    im = Image.new("RGB", (N, N), frame)
    d = ImageDraw.Draw(im)
    for j in range(4):
        for i in range(4):
            tone = rng.normal(0, 7)
            for y in range(j * 64 + 3, j * 64 + 62):
                k = tone + 8 * (1 - (y % 64) / 32)
                d.line([(i * 64 + 3, y), (i * 64 + 61, y)], fill=tuple(int(c + k) for c in GLASS))
    return np.asarray(im, float)


GLASS = (86, 103, 114)


def glass(d, box):
    """Plain glass with a very light vertical gradient; no reflections of a scene."""
    x0, y0, x1, y1 = box
    for y in range(y0, y1 + 1):
        k = 14 * (1 - 2 * (y - y0) / max(1, y1 - y0))
        d.line([(x0, y), (x1, y)], fill=tuple(int(c + k) for c in GLASS))


def joinery(frame, panes, solid=(), handle=None, line=0.72):
    """Window or door: a frame colour with glazed and solid panels cut into it."""
    im = Image.new("RGB", (N, N), frame)
    d = ImageDraw.Draw(im)
    edge = tuple(int(c * line) for c in frame)
    d.rectangle([0, 0, N - 1, N - 1], outline=edge, width=2)
    for b in panes:
        d.rectangle([b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3], outline=edge, width=1)
        glass(d, b)
    for b, colour in solid:
        d.rectangle(b, fill=colour, outline=edge)
    if handle:
        d.rectangle(handle, fill=(168, 168, 164))
    return np.asarray(im, float)


WHITE, BROWN, DARK = (232, 231, 225), (99, 70, 50), (66, 69, 72)


def vent_window(frame):
    # Large pane plus the narrow tuuletusikkuna on the right.
    return joinery(frame, [(16, 16, 170, 239), (194, 16, 239, 239)])


def low_window(frame):
    # Basement window: as wide as a usual one, with the same narrow tuuletusikkuna.
    return joinery(frame, [(12, 32, 174, 223), (194, 32, 243, 223)])


def garage_door():
    im = joinery((214, 212, 204), [])
    im[np.arange(N) % 32 < 2] *= 0.8
    return im


# name: (group, real width m, real height m, function, arguments)
TEXTURES = {
    "brick_red": ("wall", 2.28, 2.8, brick, ((146, 74, 56), (176, 166, 154))),
    "brick_yellow": ("wall", 2.28, 2.8, brick, ((196, 165, 112), (190, 182, 166))),
    "brick_white": ("wall", 2.28, 2.8, brick, ((219, 216, 206), (188, 185, 177))),
    "panel_white": ("wall", 3.0, 2.8, panel, ((217, 215, 207), 2.0)),
    "panel_aggregate": ("wall", 3.0, 2.8, panel, ((164, 156, 145), 13.0)),
    "panel_infill_ochre": ("wall", 3.0, 3.0, render, ((186, 156, 116),)),
    "render_white": ("wall", 3.0, 3.0, render, ((226, 223, 213),)),
    "render_yellow": ("wall", 3.0, 3.0, render, ((222, 197, 143),)),
    "render_light_brown": ("wall", 3.0, 3.0, render, ((190, 164, 132),)),
    "planks_horizontal_white": ("wall", 2.4, 2.4, planks, ((224, 222, 212), False)),
    "planks_horizontal_yellow": ("wall", 2.4, 2.4, planks, ((217, 189, 126), False)),
    "planks_horizontal_light_yellow": ("wall", 2.4, 2.4, planks, ((232, 214, 160), False)),
    "planks_horizontal_red": ("wall", 2.4, 2.4, planks, ((139, 60, 48), False)),
    "planks_vertical_red": ("wall", 2.4, 2.4, planks, ((139, 60, 48), True)),
    "planks_vertical_brown": ("wall", 2.4, 2.4, planks, ((104, 77, 57), True)),
    "planks_vertical_white": ("wall", 2.4, 2.4, planks, ((224, 222, 212), True)),
    "metal_sheet_grey": ("wall", 3.2, 3.2, corrugated, ((172, 178, 181),)),
    "metal_sheet_blue": ("wall", 3.2, 3.2, corrugated, ((98, 130, 158),)),
    "plinth_concrete": ("wall", 2.0, 2.0, plain, ((150, 148, 143),)),
    "concrete_light": ("wall", 4.0, 4.0, boards, ((198, 196, 189), True)),
    "concrete_bare": ("wall", 4.0, 4.0, boards, ((170, 169, 165), True)),
    "concrete_boards": ("wall", 4.0, 4.0, boards, ((163, 162, 158), False)),
    "glass_grid": ("wall", 5.2, 4.0, glass_grid, ((122, 116, 88),)),
    "copper_dark": ("wall", 3.0, 3.0, patina, ((58, 62, 61), 3.0)),
    "copper_brown": ("wall", 2.0, 2.0, patina, ((128, 84, 54), 8.0)),
    "steel_blue_grey": ("wall", 3.0, 3.0, patina, ((118, 129, 139), 1.5)),
    "felt_black": ("roof", 2.0, 2.0, felt, ((62, 62, 63),)),
    "felt_grey": ("roof", 2.0, 2.0, felt, ((122, 121, 118),)),
    "metal_green": ("roof", 2.4, 2.4, seam_metal, ((116, 158, 138),)),
    "metal_light_blue": ("roof", 2.4, 2.4, seam_metal, ((146, 178, 198),)),
    "metal_white": ("roof", 2.4, 2.4, seam_metal, ((218, 220, 219),)),
    "metal_red": ("roof", 2.4, 2.4, seam_metal, ((142, 58, 48),)),
    "metal_dark_grey": ("roof", 2.4, 2.4, seam_metal, ((80, 84, 88),)),
    "tile_red": ("roof", 2.4, 2.8, roof_tiles, ((160, 84, 60),)),
    "tile_dark": ("roof", 2.4, 2.8, roof_tiles, ((84, 76, 72),)),
    "gravel_grey": ("roof", 2.5, 2.5, gravel, ((146, 142, 134),)),
    "trim_white": ("detail", 1.0, 1.0, plain, ((226, 225, 219),)),
    "trim_brown": ("detail", 1.0, 1.0, plain, ((92, 68, 51),)),
    "trim_dark": ("detail", 1.0, 1.0, plain, ((70, 73, 76),)),
    "drainpipe_metal": ("detail", 1.0, 1.0, plain, ((176, 179, 179),)),
    "window_vent_white": ("opening", 1.4, 1.4, vent_window, (WHITE,)),
    "window_vent_brown": ("opening", 1.4, 1.4, vent_window, (BROWN,)),
    "window_single_white": ("opening", 0.6, 1.2, joinery, (WHITE, [(24, 14, 231, 241)])),
    "window_cross_white": ("opening", 1.2, 1.3, joinery, (WHITE, [
        (14, 14, 119, 76), (136, 14, 241, 76), (14, 94, 119, 241), (136, 94, 241, 241)])),
    "window_ribbon_dark": ("opening", 3.0, 1.5, joinery, (DARK, [
        (8, 14, 118, 241), (130, 14, 184, 241), (196, 14, 247, 241)])),
    "window_display_dark": ("opening", 3.0, 2.4, joinery, (DARK, [(7, 9, 121, 246), (134, 9, 248, 246)])),
    "window_low_white": ("opening", 1.9, 0.6, low_window, (WHITE,)),
    "window_low_brown": ("opening", 1.9, 0.6, low_window, (BROWN,)),
    "window_low_dark": ("opening", 1.9, 0.6, low_window, (DARK,)),
    "door_wood_white": ("opening", 1.0, 2.1, joinery, (WHITE, [(150, 22, 206, 150)],
        [], (22, 128, 48, 134))),
    "door_glass_white": ("opening", 1.8, 2.3, joinery, (WHITE, [(18, 12, 116, 240), (139, 12, 237, 240)])),
    "door_wood_brown": ("opening", 1.0, 2.1, joinery, (BROWN, [(150, 22, 206, 150)],
        [], (22, 128, 48, 134))),
    "door_glass_dark": ("opening", 1.8, 2.3, joinery, (DARK, [(18, 12, 116, 240), (139, 12, 237, 240)])),
    "door_steel_grey": ("opening", 1.0, 2.1, joinery, ((134, 141, 145), [], [], (22, 128, 48, 134))),
    "door_garage_white": ("opening", 2.5, 2.1, garage_door, ()),
}


def main(out):
    out = Path(out)
    (out / "generated").mkdir(parents=True, exist_ok=True)
    (out / "human").mkdir(exist_ok=True)
    table = {}
    for name, (group, w, h, fn, args) in TEXTURES.items():
        # Generators that use noise take their own name as the first argument.
        img = fn(*args) if group == "opening" else fn(name, *args)
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out / "generated" / f"{name}.png")
        table[name] = {"group": group, "width_m": w, "height_m": h}
    (out / "materials.json").write_text(json.dumps(table, indent=1))
    print(f"{len(table)} textures in {out}")


if __name__ == "__main__":
    main(sys.argv[1])
