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
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signs  # noqa: E402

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


def facade_tiles(name, rgb):
    """Small glazed tiles, 10 x 20 cm, with light joints and a slightly different shade for each tile."""
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    img = paint(rgb, rng.normal(0, 7, (16, 8))[y // 16, x // 32] + 1.5 * noise(rng, 2))
    joint = (y % 16 == 0) | (x % 32 == 0)
    img[joint] = np.asarray(rgb) * 1.14
    return img


def smooth_concrete(name, rgb):
    """Exposed concrete cast against smooth sheets: large even fields, faint sheet joints, tie holes and soft stains."""
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    shade = 2.5 * noise(rng, 24) + 1.6 * noise(rng, 5, 28) + 0.8 * noise(rng, 1) - 13 * ((y % 128 < 1) | (x % 256 < 1))
    holes = np.hypot(x % 64 - 32, y % 64 - 32) < 1.6
    return paint(rgb, shade - 26 * holes)


def copper(name, rgb):
    """Oxidized copper sheet: standing seams, uneven green patina and faint brown runs down the slope."""
    rng = rng_for(name)
    img = seam_metal(name, rgb) + 4.5 * noise(rng, 5, 22)[..., None] + 4 * noise(rng, 30)[..., None]
    brown = np.clip(noise(rng, 2, 45) - 1.1, 0, 1.2)[..., None] * 0.22
    return np.clip(img * (1 - brown) + np.array((112, 100, 80)) * brown, 0, 255)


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


def pesubetoni(name, stones, cement):
    """Washed concrete elements: the cement is washed off the face, so round gravel of mixed colours shows. A sealed joint around each."""
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    step = N / 80                                 # a stone about every 4 cm
    spots = (np.indices((80, 80)).reshape(2, -1).T + rng.uniform(0.1, 0.9, (6400, 2))) * step
    near, which = cKDTree(spots % N, boxsize=N).query(np.c_[y.ravel(), x.ravel()] + 0.5, 2)
    colours = np.asarray(stones, float)[rng.integers(0, len(stones), 6400)] + rng.normal(0, 9, (6400, 1))
    img = colours[which[:, 0]].reshape(N, N, 3)
    edge = np.clip(1 - (near[:, 1] - near[:, 0]) / 1.1, 0, 1).reshape(N, N, 1)
    img = img * (1 - 0.75 * edge) + np.asarray(cement, float) * 0.75 * edge
    img = paint(img, 1.8 * noise(rng, 18))
    img[(x < 2) | (y < 2)] = np.asarray(cement) * 0.62
    return img


def granite(name, rgb):
    """Polished stone slabs, 1.2 x 0.6 m: light and dark crystals, a slightly different shade for every slab, thin joints."""
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    slab = np.kron(rng.uniform(-3, 3, (4, 2)), np.ones((N // 4, N // 2)))
    grain = noise(rng, 0.7)
    img = paint(rgb, slab + 5 * grain + 16 * np.clip(noise(rng, 0.9) - 1.6, 0, 1.5) + 1.5 * noise(rng, 14))
    img[(x % (N // 2) < 1) | (y % (N // 4) < 1)] = np.asarray(rgb) * 0.6
    return img


def corrugated(name, rgb):
    x = np.arange(N)
    wave = 15 * np.tanh(2.2 * np.sin(2 * np.pi * x * 16 / N))
    return paint(rgb, np.tile(wave, (N, 1)) + 1.2 * noise(rng_for(name), 10))


def fibre_cement(name, rgb):
    """Smooth fibre cement boards, 1.2 m wide, with narrow upright joints."""
    rng = rng_for(name)
    x = np.tile(np.arange(N), (N, 1)) % (N // 2)
    return paint(rgb, 1.6 * noise(rng, 20) + 1.2 * noise(rng, 0.8) - 38 * (x < 1))


def fibre_waves(name, rgb):
    """Corrugated fibre cement, its waves upright and about 18 cm wide."""
    x = np.arange(N)
    return paint(rgb, np.tile(11 * np.sin(2 * np.pi * x * 9 / N), (N, 1)) + 2 * noise(rng_for(name), 3, 20))


def grille(name, rgb):
    """Level wooden slats with dark gaps between them."""
    rng, y = rng_for(name), np.mgrid[:N, :N][0] % 16
    shade = np.where(y < 5, -30, np.where(y == 5, 16, 0)) + 4 * noise(rng, 20, 0.7)
    return paint(rgb, shade)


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


def curtain_wall(name, colour, frame, spandrel=None, mullions=4, floors=1):
    """Glass facade, one storey to the image: a row of tall panes above a darker or coloured strip in front of the floor."""
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    w, h = N // mullions, N // floors
    pane = rng.normal(0, 5, (floors, mullions))[y // h, x // w] + 9 * (0.5 - (y % h) / h) + 1.2 * noise(rng, 18)
    img = paint(colour, pane)
    low = y % h > 0.72 * h                                      # the strip that hides the floor
    img[low] = paint(spandrel or tuple(0.72 * c for c in colour), 0.4 * pane)[low]
    joint = (x % w < 3) | (y % h < 3) | (np.abs(y % h - 0.72 * h) < 1.6)
    img[joint] = paint(frame, 1.5 * noise(rng, 3))[joint]
    return img


def ribs(name, rgb, count, deep):
    """Vertical ribs of concrete, metal or wood, with a rounded light and dark side and faint stains."""
    rng = rng_for(name)
    x = np.arange(N) * count % N / N
    wave = np.where(x < 0.62, 5 * np.sin(np.pi * x / 0.62), -deep)
    return paint(rgb, np.tile(wave, (N, 1)) + 2.2 * noise(rng, 6, 34) + 1.5 * noise(rng, 1))


def cassettes(name, rgb, across, up):
    """Flat metal cassettes with narrow open joints."""
    rng = rng_for(name)
    y, x = np.mgrid[:N, :N]
    w, h = N // across, N // up
    img = paint(rgb, rng.normal(0, 2.2, (up, across))[y // h, x // w] + 1.2 * noise(rng, 26))
    img[(x % w < 2) | (y % h < 2)] = np.asarray(rgb) * 0.66
    return img


def membrane(name, rgb):
    """Welded sheets of a light roof cover: broad strips with a thin seam, slightly soiled."""
    rng = rng_for(name)
    x = np.mgrid[:N, :N][1]
    return paint(rgb, 2.5 * noise(rng, 20) + 1.2 * noise(rng, 2, 26) - 16 * (x % 128 < 3) + 7 * ((x % 128 >= 3) & (x % 128 < 6)))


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


WHITE, BROWN, DARK, RED, BLUE = (232, 231, 225), (99, 70, 50), (66, 69, 72), (126, 50, 40), (38, 54, 92)
OAK, BROWN_METAL = (170, 122, 74), (86, 63, 50)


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


def grain(name, im, rgb):
    """Wood grain on everything that has the wood's colour, so not on glass or handles."""
    rng = rng_for(name)
    wood = np.abs(im - np.array(rgb)).sum(axis=2) < 60
    lines = (5 * noise(rng, 1.2, 26) + 3 * noise(rng, 5, 60)) * (0.35 if min(rgb) > 180 else 1)     # paint hides it
    im[wood] += lines[wood][:, None]
    return im


def wood_door(name, rgb, panes, handle, leaves=1):
    """Varnished frame door with large panes; two leaves have a joint in the middle."""
    im = joinery(rgb, panes)
    if leaves == 2:
        im[:, N // 2 - 1:N // 2 + 1] *= 0.6
    im = grain(name, im, rgb)
    for x0, y0, x1, y1 in handle:
        im[y0:y1, x0:x1] = (168, 168, 164)
    return im


def plank_door(name, rgb, boards, leaves=1):
    """Vertical planks in a narrow frame."""
    im = joinery(rgb, [])
    edges = np.linspace(8, N - 8, boards * leaves + 1).round().astype(int)
    rng = rng_for(name + "_boards")
    for a, b in zip(edges[:-1], edges[1:]):
        im[8:N - 4, a:b] += rng.normal(0, 5)
        im[8:N - 4, a:a + 2] *= 0.72
    if leaves == 2:
        im[8:N - 4, N // 2 - 2:N // 2 + 2] *= 0.6
    im = grain(name, im, rgb)
    x = N // 2 + 8 if leaves == 2 else 20
    im[124:132, x:x + (10 if leaves == 2 else 24)] = (120, 120, 116)
    return im


def metal_door(panes, leaves=1):
    """Brown sheet metal and aluminium door with two panes and a pull handle."""
    im = joinery(BROWN_METAL, panes, line=0.6)
    if leaves == 2:
        im[:, N // 2 - 1:N // 2 + 1] *= 0.5
        im[100:170, [N // 2 - 12, N // 2 - 11, N // 2 + 11, N // 2 + 12]] = (178, 178, 174)
    else:
        im[100:170, 14:20] = (178, 178, 174)
    return im


# name: (group, real width m, real height m, function, arguments)
TEXTURES = {
    "brick_red": ("wall", 2.28, 2.8, brick, ((146, 74, 56), (176, 166, 154))),
    "brick_yellow": ("wall", 2.28, 2.8, brick, ((196, 165, 112), (190, 182, 166))),
    "brick_grey": ("wall", 2.28, 2.8, brick, ((190, 189, 185), (88, 87, 85))),
    "brick_brown": ("wall", 2.28, 2.8, brick, ((112, 78, 62), (150, 140, 128))),
    "brick_white": ("wall", 2.28, 2.8, brick, ((219, 216, 206), (188, 185, 177))),
    "panel_white": ("wall", 3.0, 2.8, panel, ((217, 215, 207), 2.0)),
    "panel_aggregate": ("wall", 3.0, 2.8, panel, ((164, 156, 145), 13.0)),
    "pesubetoni_grey": ("wall", 3.0, 2.8, pesubetoni, (((176, 170, 160), (148, 142, 134), (196, 190, 180), (128, 118, 110), (166, 146, 132)), (150, 146, 138))),
    "pesubetoni_light": ("wall", 3.0, 2.8, pesubetoni, (((214, 208, 196), (196, 188, 174), (226, 222, 212), (174, 166, 154), (204, 188, 170)), (190, 186, 176))),
    "pesubetoni_brown": ("wall", 3.0, 2.8, pesubetoni, (((158, 128, 108), (136, 104, 88), (178, 152, 132), (118, 92, 80), (166, 140, 124)), (142, 126, 112))),
    "panel_infill_ochre": ("wall", 3.0, 3.0, render, ((186, 156, 116),)),
    "render_white": ("wall", 3.0, 3.0, render, ((226, 223, 213),)),
    "render_yellow": ("wall", 3.0, 3.0, render, ((222, 197, 143),)),
    "render_light_brown": ("wall", 3.0, 3.0, render, ((190, 164, 132),)),
    "render_cream": ("wall", 3.0, 3.0, render, ((226, 208, 176),)),
    "render_red": ("wall", 3.0, 3.0, render, ((168, 88, 72),)),
    "render_ochre": ("wall", 3.0, 3.0, render, ((219, 170, 88),)),
    "render_brown": ("wall", 3.0, 3.0, render, ((124, 78, 62),)),
    "planks_horizontal_white": ("wall", 2.4, 2.4, planks, ((224, 222, 212), False)),
    "planks_horizontal_yellow": ("wall", 2.4, 2.4, planks, ((217, 189, 126), False)),
    "planks_horizontal_light_yellow": ("wall", 2.4, 2.4, planks, ((232, 214, 160), False)),
    "planks_horizontal_red": ("wall", 2.4, 2.4, planks, ((139, 60, 48), False)),
    "planks_vertical_red": ("wall", 2.4, 2.4, planks, ((139, 60, 48), True)),
    "planks_vertical_brown": ("wall", 2.4, 2.4, planks, ((104, 77, 57), True)),
    "planks_vertical_grey": ("wall", 2.4, 2.4, planks, ((142, 136, 126), True)),
    "planks_vertical_ochre": ("wall", 2.4, 2.4, planks, ((204, 156, 96), True)),
    "planks_horizontal_green": ("wall", 2.4, 2.4, planks, ((150, 168, 134), False)),
    "planks_vertical_white": ("wall", 2.4, 2.4, planks, ((224, 222, 212), True)),
    "metal_sheet_grey": ("wall", 3.2, 3.2, corrugated, ((172, 178, 181),)),
    "metal_sheet_white": ("wall", 3.2, 3.2, corrugated, ((214, 217, 217),)),
    "fibre_cement_white": ("wall", 2.4, 2.4, fibre_cement, ((226, 226, 220),)),
    "fibre_waves_white": ("wall", 1.62, 1.62, fibre_waves, ((214, 215, 211),)),
    "grille_wood_dark": ("wall", 1.28, 1.28, grille, ((72, 58, 48),)),
    "metal_sheet_blue": ("wall", 3.2, 3.2, corrugated, ((98, 130, 158),)),
    "plinth_concrete": ("wall", 2.0, 2.0, plain, ((150, 148, 143),)),
    "concrete": ("wall", 2.0, 2.0, plain, ((156, 154, 148),)),
    "railing_light": ("wall", 1.0, 1.0, plain, ((226, 228, 229),)),
    "concrete_light": ("wall", 4.0, 4.0, boards, ((198, 196, 189), True)),
    "concrete_bare": ("wall", 4.0, 4.0, boards, ((170, 169, 165), True)),
    "concrete_boards": ("wall", 4.0, 4.0, boards, ((163, 162, 158), False)),
    "granite_black": ("wall", 2.4, 2.4, granite, ((56, 57, 60),)),
    "concrete_smooth": ("wall", 4.8, 4.8, smooth_concrete, ((176, 175, 170),)),
    "copper_dark_blue": ("wall", 2.4, 2.4, copper, ((62, 86, 94),)),
    "glass_grid": ("wall", 5.2, 4.0, glass_grid, ((122, 116, 88),)),
    "copper_dark": ("wall", 3.0, 3.0, patina, ((58, 62, 61), 3.0)),
    "copper_brown": ("wall", 2.0, 2.0, patina, ((128, 84, 54), 8.0)),
    "steel_blue_grey": ("wall", 3.0, 3.0, patina, ((118, 129, 139), 1.5)),
    "tile_facade_grey": ("wall", 1.6, 1.6, facade_tiles, ((158, 163, 168),)),
    "tile_facade_brown": ("wall", 1.6, 1.6, facade_tiles, ((136, 127, 113),)),
    "tile_facade_white": ("wall", 1.6, 1.6, facade_tiles, ((214, 214, 209),)),
    "panel_beige": ("wall", 3.0, 2.8, panel, ((203, 188, 162), 4.0)),
    "panel_grey": ("wall", 3.0, 2.8, panel, ((168, 168, 164), 4.0)),
    "concrete_ribs": ("wall", 2.4, 2.8, ribs, ((172, 169, 161), 12, 34)),
    "concrete_ribs_white": ("wall", 2.4, 2.8, ribs, ((222, 220, 212), 12, 46)),
    "metal_cassette_white": ("wall", 3.6, 2.8, cassettes, ((219, 221, 221), 4, 4)),
    "metal_cassette_grey": ("wall", 3.6, 2.8, cassettes, ((160, 166, 171), 4, 4)),
    "curtain_green": ("wall", 4.8, 3.6, curtain_wall, ((82, 122, 122), (176, 184, 184))),
    "curtain_blue": ("wall", 4.8, 3.6, curtain_wall, ((84, 110, 132), (170, 178, 184))),
    "curtain_grey": ("wall", 4.8, 3.6, curtain_wall, ((96, 108, 114), (182, 186, 188), (150, 157, 162))),
    "tile_facade_beige": ("wall", 1.6, 1.6, facade_tiles, ((196, 178, 144),)),
    "felt_black": ("roof", 2.0, 2.0, felt, ((62, 62, 63),)),
    "felt_grey": ("roof", 2.0, 2.0, felt, ((122, 121, 118),)),
    "felt_brown": ("roof", 2.0, 2.0, felt, ((124, 112, 104),)),
    "felt_red": ("roof", 2.0, 2.0, felt, ((168, 106, 94),)),
    "copper_green": ("roof", 2.4, 2.4, copper, ((128, 162, 144),)),
    "metal_brown": ("roof", 2.4, 2.4, seam_metal, ((112, 82, 74),)),
    "metal_cream": ("roof", 2.4, 2.4, seam_metal, ((222, 204, 158),)),
    "metal_blue_grey": ("roof", 2.4, 2.4, seam_metal, ((156, 168, 180),)),
    "metal_green": ("roof", 2.4, 2.4, seam_metal, ((116, 158, 138),)),
    "metal_light_blue": ("roof", 2.4, 2.4, seam_metal, ((146, 178, 198),)),
    "metal_white": ("roof", 2.4, 2.4, seam_metal, ((218, 220, 219),)),
    "metal_red": ("roof", 2.4, 2.4, seam_metal, ((142, 58, 48),)),
    "metal_dark_grey": ("roof", 2.4, 2.4, seam_metal, ((80, 84, 88),)),
    "tile_red": ("roof", 2.4, 2.8, roof_tiles, ((160, 84, 60),)),
    "tile_dark": ("roof", 2.4, 2.8, roof_tiles, ((84, 76, 72),)),
    "metal_pink_brown": ("roof", 2.4, 2.4, seam_metal, ((146, 102, 86),)),
    "gravel_brown": ("roof", 2.5, 2.5, gravel, ((132, 114, 102),)),
    "gravel_light": ("roof", 2.5, 2.5, gravel, ((186, 182, 172),)),
    "membrane_white": ("roof", 4.0, 4.0, membrane, ((216, 218, 218),)),
    "membrane_grey": ("roof", 4.0, 4.0, membrane, ((166, 170, 172),)),
    "glass_roof": ("roof", 4.8, 3.6, curtain_wall, ((104, 134, 142), (198, 204, 206), (98, 128, 136))),
    "gravel_grey": ("roof", 2.5, 2.5, gravel, ((146, 142, 134),)),
    "trim_white": ("detail", 1.0, 1.0, plain, ((226, 225, 219),)),
    "trim_brown": ("detail", 1.0, 1.0, plain, ((92, 68, 51),)),
    "trim_red": ("detail", 1.0, 1.0, plain, ((126, 50, 40),)),
    "trim_blue": ("detail", 1.0, 1.0, plain, ((38, 54, 92),)),
    "trim_orange": ("detail", 1.0, 1.0, plain, (signs.ORANGE,)),
    "trim_amber": ("detail", 1.0, 1.0, plain, (signs.AMBER,)),
    "trim_lime": ("detail", 1.0, 1.0, plain, (signs.GREEN,)),
    "trim_signal_red": ("detail", 1.0, 1.0, plain, (signs.ESSO_RED,)),
    "trim_esso_blue": ("detail", 1.0, 1.0, plain, (signs.ESSO_BLUE,)),
    "trim_neste_blue": ("detail", 1.0, 1.0, plain, (signs.NAVY,)),
    "trim_neste_green": ("detail", 1.0, 1.0, plain, (signs.NESTE_GREEN,)),
    "trim_neste_sky": ("detail", 1.0, 1.0, plain, (signs.NESTE_SKY,)),
    "neon_blue": ("detail", 1.0, 1.0, plain, ((40, 70, 255),)),
    "trim_dark": ("detail", 1.0, 1.0, plain, ((70, 73, 76),)),
    "drainpipe_metal": ("detail", 1.0, 1.0, plain, ((176, 179, 179),)),
    "door_wood_white": ("opening", 1.0, 2.1, joinery, (WHITE, [(150, 22, 206, 150)],
        [], (22, 128, 48, 134))),
    "door_glass_white": ("opening", 1.8, 2.3, joinery, (WHITE, [(18, 12, 116, 240), (139, 12, 237, 240)])),
    "door_wood_brown": ("opening", 1.0, 2.1, joinery, (BROWN, [(150, 22, 206, 150)],
        [], (22, 128, 48, 134))),
    "door_glass_dark": ("opening", 1.8, 2.3, joinery, (DARK, [(18, 12, 116, 240), (139, 12, 237, 240)])),
    "door_steel_grey": ("opening", 1.0, 2.1, joinery, ((134, 141, 145), [], [], (22, 128, 48, 134))),
    "door_garage_white": ("opening", 2.5, 2.1, garage_door, ()),
    "door_metal_brown": ("opening", 1.1, 2.1, metal_door, ([(48, 20, 224, 112), (48, 132, 224, 214)],)),
    "door_metal_brown_double": ("opening", 1.8, 2.3, metal_door, ([(16, 18, 108, 190), (147, 18, 239, 190)], 2)),
    "door_oak_glass": ("door", 1.1, 2.1, wood_door, (OAK, [(44, 24, 218, 206)], [(18, 104, 25, 160)])),
    "door_oak_glass_double": ("door", 1.8, 2.3, wood_door, (OAK, [(20, 20, 106, 210), (149, 20, 235, 210)],
        [(114, 104, 118, 160), (138, 104, 142, 160)], 2)),
    "door_oak_planks": ("door", 1.0, 2.1, plank_door, (OAK, 8)),
    "door_white_planks": ("door", 1.0, 2.1, plank_door, (WHITE, 8)),
    "door_garage_dark_wood": ("door", 2.5, 2.1, plank_door, ((74, 53, 40), 9, 2)),
    "door_garage_planks": ("door", 2.5, 2.1, plank_door, ((206, 200, 184), 9, 2)),
}
WINDOWS = {                                                 # each of these is made in every frame colour
    "vent": (1.4, 1.4, vent_window, ()),
    "single": (0.6, 1.2, joinery, ([(24, 14, 231, 241)],)),
    "cross": (1.2, 1.3, joinery, ([(14, 14, 119, 76), (136, 14, 241, 76), (14, 94, 119, 241), (136, 94, 241, 241)],)),
    "ribbon": (3.0, 1.5, joinery, ([(8, 14, 118, 241), (130, 14, 184, 241), (196, 14, 247, 241)],)),
    "display": (3.0, 2.4, joinery, ([(7, 9, 121, 246), (134, 9, 248, 246)],)),
    "low": (1.9, 0.6, low_window, ()),
}
FRAMES = {"white": WHITE, "brown": BROWN, "dark": DARK, "red": RED, "blue": BLUE}
for kind, (w, h, fn, args) in WINDOWS.items():
    for colour, rgb in FRAMES.items():
        TEXTURES[f"window_{kind}_{colour}"] = ("opening", w, h, fn, (rgb, *args))
for name, (w, h, fn) in signs.SIGNS.items():
    TEXTURES[name] = ("opening", w, h, fn, ())


def main(out):
    out = Path(out)
    (out / "generated").mkdir(parents=True, exist_ok=True)
    (out / "human").mkdir(exist_ok=True)
    table = {}
    for name, (group, w, h, fn, args) in TEXTURES.items():
        # Generators that use noise take their own name as the first argument.
        img = fn(*args) if group == "opening" else fn(name, *args)
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out / "generated" / f"{name}.png")
        table[name] = {"group": "opening" if group == "door" else group, "width_m": w, "height_m": h}
    (out / "materials.json").write_text(json.dumps(table, indent=1))
    print(f"{len(table)} textures in {out}")


if __name__ == "__main__":
    main(sys.argv[1])
