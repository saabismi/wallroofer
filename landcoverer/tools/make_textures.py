"""Draws the textures that the viewer did not have, into landcoverer/data/textures/generated.

    python landcoverer/tools/make_textures.py

All are seamless and made from noise and simple shapes, not from photos. The size and the look follow the viewer's
own ground textures: 128 x 128 pixels for 3 metres. A picture with the same name in landcoverer/data/textures/human
is used instead of one of these.
"""
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "landcoverer/data/textures/generated"
N = 128


def noise(seed, low=1, high=64, fall=1.0, stretch=(1, 1), n=N):
    """Seamless noise with waves between `low` and `high` per picture. Mean 0, spread 1."""
    f = np.fft.fft2(np.random.default_rng(seed).normal(size=(n, n)))
    ky, kx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij")
    k = np.hypot(kx * stretch[0], ky * stretch[1])
    v = np.fft.ifft2(f * np.where((k >= low) & (k <= high), np.maximum(k, 1.0)**-fall, 0)).real
    return v / v.std()


def blend(a, b, t):
    t = np.clip(t, 0, 1)[..., None]
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def strokes(im, count, colours, length, width, seed, upright=0.0):
    """Short lines like blades of grass, wrapped around the edges."""
    rng = np.random.default_rng(seed)
    out = im.copy()
    for _ in range(count):
        x, y, a = rng.uniform(0, N), rng.uniform(0, N), rng.uniform(0, np.pi) if rng.random() > upright else rng.normal(np.pi / 2, 0.3)
        t = np.arange(0, rng.uniform(0.5, 1) * length, 0.5)
        c = np.array(colours[rng.integers(len(colours))]) * rng.uniform(0.8, 1.15)
        for w in range(width):
            i, j = (y + t * np.sin(a)).astype(int) % N, (x + w + t * np.cos(a)).astype(int) % N
            out[i, j] = out[i, j] * 0.25 + c * 0.75
    return out


def dots(im, count, colours, seed, r=(0.6, 1.4)):
    rng = np.random.default_rng(seed)
    out = im.copy()
    yy, xx = np.mgrid[-3:4, -3:4]
    for _ in range(count):
        x, y, s = rng.integers(N), rng.integers(N), rng.uniform(*r)
        m = np.hypot(xx, yy) <= s
        out[(y + yy[m]) % N, (x + xx[m]) % N] = np.array(colours[rng.integers(len(colours))]) * rng.uniform(0.85, 1.1)
    return out


def save(name, im):
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(im, 0, 255).astype("u1")).save(OUT / f"{name}.png")


def main():
    grain = lambda s, k=1.0: noise(s, 12, 64, 0.3)[..., None] * k
    # meadow: long, uneven grass with some dry blades and a few flowers
    im = blend((78, 90, 44), (112, 116, 62), 0.5 + 0.28 * noise(1, 1, 10)) + grain(2, 5)
    im = strokes(im, 1500, [(132, 134, 78), (92, 108, 48), (70, 88, 38), (156, 146, 92)], 11, 1, 3)
    save("meadow", dots(im, 34, [(214, 206, 170), (204, 176, 70), (150, 128, 168)], 4, (0.5, 1.0)))
    # bare rock: smooth granite, grey with a little red, darker cracks and lichen
    im = blend((126, 120, 114), (158, 150, 143), 0.5 + 0.3 * noise(5, 1, 12)) + grain(6, 7)
    crack = np.abs(noise(7, 1, 5, 1.5))
    im = im * (1 - 0.30 * np.clip(1 - crack / 0.05, 0, 1))[..., None]
    save("rock", blend(im, (150, 154, 132), 0.55 * np.clip(noise(8, 4, 30, 0.8) - 1.3, 0, 1)))
    # mossy rock: the same rock with cushions of moss
    moss = blend((62, 76, 32), (102, 112, 50), 0.5 + 0.3 * noise(9, 6, 50, 0.6)) + grain(10, 6)
    im = blend((116, 112, 106), (148, 142, 134), 0.5 + 0.3 * noise(11, 1, 12)) + grain(12, 7)
    save("mossy_rock", blend(im, moss, 0.5 + 1.6 * (noise(13, 3, 26, 1.0) + 0.45)))
    # sand
    save("sand", blend((186, 168, 134), (204, 188, 156), 0.5 + 0.25 * noise(14, 1, 24)) + grain(15, 5))
    # gravel of squares and ball fields
    im = blend((142, 134, 124), (166, 158, 146), 0.5 + 0.25 * noise(38, 1, 16)) + grain(39, 9)
    save("gravel", dots(im, 500, [(118, 112, 104), (186, 178, 166), (150, 140, 126)], 40, (0.4, 0.9)))
    # the floor of a reed bed: mud, old straw and green shoots
    im = blend((74, 70, 48), (98, 92, 62), 0.5 + 0.3 * noise(16, 1, 12)) + grain(17, 5)
    im = strokes(im, 650, [(160, 146, 100), (134, 122, 80), (112, 104, 66)], 16, 1, 18)
    save("reed_bed", strokes(im, 420, [(90, 108, 48), (112, 124, 60)], 6, 1, 19))
    # marsh: wet moss in olive and rust, tufts of sedge, and dark water between them
    im = blend((74, 78, 40), (116, 104, 56), 0.5 + 0.32 * noise(41, 1, 9)) + grain(42, 6)
    im = blend(im, (112, 66, 44), 0.35 * np.clip(noise(43, 5, 24) - 0.6, 0, 1))
    im = strokes(im, 900, [(146, 138, 84), (104, 112, 54), (84, 90, 44), (164, 150, 98)], 8, 1, 44, 0.3)
    save("marsh", blend(im, (58, 56, 40), np.clip(0.8 * (noise(45, 6, 24, 0.6) - 1.0), 0, 0.6)))
    # bare garden soil
    save("soil", dots(blend((78, 62, 46), (106, 86, 64), 0.5 + 0.3 * noise(20, 2, 40, 0.7)) + grain(21, 7), 60, [(128, 112, 92), (60, 48, 36)], 22))
    # water of a shallow bay, 8 m: olive grey with soft ripples
    ripple = noise(23, 3, 30, 1.1, (0.7, 1.4))
    im = blend((66, 80, 74), (84, 98, 88), 0.5 + 0.22 * noise(24, 1, 5) + 0.2 * ripple)
    save("water", im + np.clip(ripple - 1.4, 0, 2)[..., None] * 14)
    # surfaces for sports, 2 m
    save("tartan", blend((158, 74, 52), (178, 90, 64), 0.5 + 0.2 * noise(25, 2, 20)) + grain(26, 9))
    save("court_red", blend((146, 76, 58), (160, 88, 68), 0.5 + 0.2 * noise(27, 1, 14)) + grain(28, 5))
    save("court_grey", blend((122, 128, 116), (136, 140, 128), 0.5 + 0.2 * noise(29, 1, 14)) + grain(30, 6))
    im = blend((70, 104, 40), (90, 124, 50), 0.5 + 0.25 * noise(31, 1, 16)) + grain(32, 5)
    save("pitch_grass", strokes(im, 1300, [(84, 120, 46), (104, 138, 60), (64, 96, 36)], 4, 1, 33))
    save("concrete", blend((150, 148, 142), (168, 166, 158), 0.5 + 0.25 * noise(34, 1, 20)) + grain(35, 5))
    # planks across the way one walks, 2 m
    row = np.arange(N) // 8
    rng = np.random.default_rng(36)
    im = np.array((138, 124, 104)) * rng.uniform(0.85, 1.12, 16)[row][:, None, None] + noise(37, 1, 60, 0.6, (0.12, 1))[..., None] * 8
    save("planks", np.where((np.arange(N) % 8 == 0)[:, None, None], 52, im))
    # grey, weathered pine, 2 m, grain upwards, with knots; for boards, posts and poles
    big = 256
    v = 0.5 + 0.17 * noise(46, 1, 120, 0.7, (1, 12), big) + 0.12 * noise(47, 1, 60, 0.8, (1, 40), big)
    rng, (y, x) = np.random.default_rng(48), np.mgrid[:big, :big]
    for _ in range(40):
        r = np.hypot(((x - rng.integers(big) + big // 2) % big - big // 2) / 1.3, ((y - rng.integers(big) + big // 2) % big - big // 2) / 2.0)
        v -= 0.4 * np.exp(-r**2)
    save("wood_weathered", blend((76, 69, 58), (152, 142, 124), v))
    save("galvanised", blend((158, 163, 166), (196, 200, 202), 0.5 + 0.3 * noise(49, 1, 40)))
    # wire fence, 1 m, see-through
    a = np.zeros((N, N))
    y, x = np.mgrid[:N, :N]
    for v in ((x + y) % 16, (x - y) % 16):
        a[v < 2] = 255
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack((np.full((N, N, 3), (112, 118, 112)), a)).astype("u1")).save(OUT / "wire.png")
    a = np.where((x % 13 < 2) | (y % 13 < 2), 255, 0)
    Image.fromarray(np.dstack((np.full((N, N, 3), (214, 214, 208)), a)).astype("u1")).save(OUT / "net.png")


if __name__ == "__main__":
    main()
