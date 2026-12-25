"""Makes the plant models that the viewer did not have, into landcoverer/data/models/generated.

    python landcoverer/tools/make_models.py

They are simple: stems are tubes, leaves are cards with a picture that is drawn here from leaf shapes, not from photos.
A better model with the same name in landcoverer/data/models/human is used instead of one of these.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from landcoverer.gltf import Material, Model, Part, write  # noqa: E402

OUT = ROOT / "landcoverer/data/models/generated"
PICTURES = OUT / "textures"
SIZE = 256


# ---- pictures
def finish(im, name, size=SIZE, whole=False):
    """Smaller, with the leaf colour spread under the transparent part so that no dark edge shows."""
    if not whole:                    # no empty margins, so that a twig is not lost in the smaller pictures for far away
        box = im.getbbox()
        im = im.crop((box[0], box[1], box[2], im.height))
    a = np.asarray(im.resize((size, size), Image.LANCZOS))
    near = ndimage.distance_transform_edt(a[..., 3] < 200, return_distances=False, return_indices=True)
    out = np.dstack((a[..., :3][tuple(near)], np.where(a[..., 3] > 115, 255, 0).astype("u1")))
    PICTURES.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(PICTURES / f"{name}.png")


LEAF = dict(round=[(0, 0), (0.35, 0.12), (0.52, 0.45), (0.38, 0.82), (0, 1), (-0.38, 0.82), (-0.52, 0.45), (-0.35, 0.12)],
            heart=[(0, 0.08), (0.25, 0), (0.5, 0.2), (0.48, 0.5), (0.2, 0.82), (0, 1), (-0.2, 0.82), (-0.48, 0.5), (-0.5, 0.2), (-0.25, 0)],
            narrow=[(0, 0), (0.09, 0.25), (0.1, 0.5), (0, 1), (-0.1, 0.5), (-0.09, 0.25)],
            needle=[(0.03, 0), (0.03, 1), (-0.03, 1), (-0.03, 0)])


def leaf(draw, x, y, size, angle, colour, shape, rng):
    c, s = np.cos(angle), np.sin(angle)
    k = rng.uniform(0.72, 1.25)
    pts = [(x + size * (px * c - py * s), y + size * (px * s + py * c)) for px, py in LEAF[shape]]
    draw.polygon(pts, fill=tuple(int(np.clip(v * k + rng.uniform(-6, 6), 0, 255)) for v in colour) + (255,))
    if size > 40 and shape != "needle":
        draw.line([(x, y), (x - size * 0.95 * s, y + size * 0.95 * c)], fill=tuple(int(min(255, v * k * 1.25)) for v in colour) + (255,), width=3)


def twig_picture(name, colour, shape, size, count, seed, droop=False, bark=(82, 66, 50), flowers=None):
    """A leafy twig that starts at the lower middle of the picture."""
    rng = np.random.default_rng(seed)
    n = SIZE * 4
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    spots = []
    for i in range(9):
        side = rng.uniform(-1, 1)
        base = np.array([n / 2 + side * 20, n * 0.98 - i * n * 0.05])
        tip = np.array([n / 2 + side * n * (0.46 - 0.03 * i), n * rng.uniform(0.05, 0.5)]) if i else np.array([n / 2, n * 0.08])
        d.line([tuple(base), tuple(tip)], fill=(*bark, 255), width=9 if i == 0 else 6)
        spots += [base + (tip - base) * t for t in rng.uniform(0.25, 1.02, count // 9)]
    rng.shuffle(spots)
    for p in spots:
        a = rng.uniform(-0.5, 0.5) if droop else np.pi + rng.normal(0, 1.1)
        q = p + rng.normal(0, n * 0.035, 2)
        leaf(d, *np.clip(q, size * 0.55, n - size * 0.6), size * rng.uniform(0.7, 1.15), a, colour, shape, rng)
    for c in flowers or ():
        for _ in range(26):
            x, y = rng.uniform(n * 0.12, n * 0.88), rng.uniform(n * 0.06, n * 0.6)
            blossom(d, x, y, rng.uniform(26, 40), c, rng)
    finish(im, name)


def blossom(d, x, y, r, colour, rng):
    k = rng.uniform(0.85, 1.12)
    c = tuple(int(min(255, v * k)) for v in colour) + (255,)
    for i in range(6):
        a = i * np.pi / 3 + rng.uniform(0, 1)
        px, py = x + r * 0.55 * np.cos(a), y + r * 0.45 * np.sin(a)
        d.ellipse((px - r * 0.5, py - r * 0.42, px + r * 0.5, py + r * 0.42), fill=c)
    d.ellipse((x - r * 0.28, y - r * 0.24, x + r * 0.28, y + r * 0.24), fill=(150, 100, 30, 255) if sum(colour) > 420 else (225, 190, 60, 255))


def stalk_picture(name, blades, colours, seed, plume=None, flowers=None, lean=0.12, width=13, tall=(0.55, 0.97)):
    """Blades or stalks that stand up from the lower edge."""
    rng = np.random.default_rng(seed)
    n = SIZE * 4
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i in range(blades):
        x, h = rng.uniform(0.06, 0.94) * n, rng.uniform(*tall) * n
        bend = rng.normal(0, lean) * n
        w = width * rng.uniform(0.7, 1.3)
        t = np.linspace(0, 1, 9)
        cx, cy = np.clip(x + bend * t**2, 0.02 * n, 0.98 * n), n - h * t
        k = rng.uniform(0.65, 1.25)
        c = tuple(int(np.clip(v * k, 0, 255)) for v in colours[rng.integers(len(colours))]) + (255,)
        half = w * (1 - t * 0.85)
        d.polygon([*zip(cx - half, cy), *zip((cx + half)[::-1], cy[::-1])], fill=c)
        if plume and rng.random() < 0.16:
            tip = np.array((cx[-1], max(cy[-1], n * 0.05)))
            for _ in range(38):
                q = tip + (rng.normal(0, 14), rng.uniform(-10, 110))
                leaf(d, *q, rng.uniform(20, 48), np.pi + rng.normal(0, 0.5), plume, "narrow", rng)
        if flowers and rng.random() < 0.6:
            blossom(d, cx[-1], np.clip(cy[-1], n * 0.05, n), rng.uniform(26, 44), flowers[rng.integers(len(flowers))], rng)
    finish(im, name)


def noise(size, seed, octaves=5, stretch=(1, 1)):
    """Seamless noise, 0 to 1."""
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(size, size)))
    ky, kx = np.meshgrid(np.fft.fftfreq(size) * size, np.fft.fftfreq(size) * size, indexing="ij")
    k = np.hypot(ky * stretch[1], kx * stretch[0])
    f *= np.where(k > 0, 1 / np.maximum(k, 1.0)**1.2, 0) * (k < 2**octaves)
    v = np.fft.ifft2(f).real
    return (v - v.min()) / np.ptp(v)


def bark_picture(name, dark, light, seed, stretch=(0.35, 2.2)):
    v = noise(128, seed, 6, stretch)[..., None] ** 1.2
    v = np.clip(v * 1.5 - 0.25, 0, 1)
    PICTURES.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.array(dark) * (1 - v) + np.array(light) * v).astype("u1")).save(PICTURES / f"{name}.png")


# ---- shapes
class Shape:
    def __init__(self, name):
        self.name, self.parts = name, {}

    def add(self, material, p, n, uv, index):
        rows = self.parts.setdefault(material.name, (material, [], [], [], []))
        start = sum(map(len, rows[1]))
        for goal, v in zip(rows[1:], (p, n, uv, np.asarray(index) + start)):
            goal.append(np.asarray(v))

    def tube(self, material, line, radii, sides=6, repeat=1.0):
        line, radii = np.asarray(line, float), np.asarray(radii, float)
        way = np.gradient(line, axis=0)
        way /= np.linalg.norm(way, axis=1)[:, None]
        side = np.cross(way, (0.3, 0.1, 1.0))
        side /= np.linalg.norm(side, axis=1)[:, None]
        other = np.cross(way, side)
        a = np.linspace(0, 2 * np.pi, sides + 1)
        n = side[:, None] * np.cos(a)[None, :, None] + other[:, None] * np.sin(a)[None, :, None]
        p = line[:, None] + n * radii[:, None, None]
        far = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
        uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, sides + 1)[None], far[:, None] * repeat / 2), -1)
        q = np.arange((len(line) - 1) * (sides + 1)).reshape(-1, sides + 1)[:, :-1].ravel()
        w = sides + 1
        self.add(material, p.reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), np.column_stack((q, q + 1, q + w, q + 1, q + w + 1, q + w)).ravel())

    def card(self, material, base, up, side, normal, centre=None):
        """A picture from `base` along `up`, as wide as `side`. The light comes from `normal`, or from the crown's centre.

        It is there twice, once for each side: a two-sided material would turn the light around on the back."""
        p = np.array([base - side / 2, base + side / 2, base + side / 2 + up, base - side / 2 + up])
        if centre is not None:
            n = (p - centre) + np.asarray(normal)
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-6)[:, None]
        else:
            n = np.tile(normal, (4, 1))
        self.add(material, p, n, [(0, 1), (1, 1), (1, 0), (0, 0)], (0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2))

    def save(self):
        parts = [Part(m, np.concatenate(p), np.concatenate(n), np.concatenate(u), np.concatenate(i)) for m, p, n, u, i in self.parts.values()]
        write(OUT / f"{self.name}.gltf", [Model(self.name, parts)])
        print(f"{self.name}: {sum(len(p.index) for p in parts) // 3} triangles, {parts and np.ptp(np.concatenate([p.positions for p in parts]), axis=0).round(1)}")


leaves = lambda name: Material(name, PICTURES / f"{name}.png", cutout=True, cutoff=0.22)
bark = lambda name: Material(name, PICTURES / f"{name}.png")


def tree(name, height, radius, bottom, seed, foliage, wood, limbs=9, cards=300, card=2.4, top=0.55, droop=0.0, trunk=0.28):
    """A leafy tree with a crown like an egg: the widest place is at the share `top` from below."""
    rng = np.random.default_rng(seed)
    s, wood, foliage = Shape(name), bark(wood), leaves(foliage)
    t = np.linspace(0, 1, 7)
    stem = np.column_stack((np.cumsum(rng.normal(0, 0.12, 7)) * t, t * height * 0.82, np.cumsum(rng.normal(0, 0.12, 7)) * t))
    s.tube(wood, stem, trunk * (1 - t * 0.88) * (1 + 0.5 * np.exp(-t * 30)), 7)
    centre = np.array((0, bottom + (height - bottom) * 0.45, 0))

    def wide(y):
        u = (y - bottom) / (height - bottom)
        return radius * np.sqrt(np.clip(np.where(u < top, 1 - ((top - u) / top)**2 * 0.92, 1 - ((u - top) / (1 - top))**2), 0, 1))
    ends = []
    for i in range(limbs):
        y0 = bottom * 0.8 + (height * 0.7 - bottom * 0.8) * i / limbs
        a = i * 2.4 + rng.uniform(-0.3, 0.3)
        y1 = min(y0 + (height - y0) * rng.uniform(0.25, 0.55), height * 0.93)
        r = wide(y1) * 0.8
        start = np.array([np.interp(y0, stem[:, 1], stem[:, k]) for k in range(3)])
        end = np.array((r * np.cos(a), y1, r * np.sin(a)))
        mid = (start + end) / 2 + (0, -0.08 * r, 0)
        s.tube(wood, [start, mid, end], [trunk * 0.42 * (1 - i / limbs * 0.5), trunk * 0.25, 0.02], 5)
        ends += [mid, end]
    lumps = rng.normal(size=(14, 3))
    lumps /= np.linalg.norm(lumps, axis=1)[:, None]
    for i in range(cards):
        y = bottom + (height - bottom) * rng.beta(1.5, 1.35)
        a = i * 2.39996 + rng.uniform(-0.2, 0.2)
        way = np.array((np.cos(a), (y - centre[1]) / radius, np.sin(a)))
        way /= np.linalg.norm(way)
        depth = rng.uniform(0.5, 0.9) * (1 + 0.14 * np.max(lumps @ way) - 0.08)
        base = np.array((np.cos(a) * wide(y) * depth, y, np.sin(a) * wide(y) * depth))
        up = way + rng.normal(0, 0.45, 3) + (0, 0.25 - droop * 1.7, 0)
        up /= np.linalg.norm(up)
        side = np.cross(up, rng.normal(size=3))
        side /= np.linalg.norm(side)
        size = card * rng.uniform(0.75, 1.2)
        base = base - up * size * 0.3
        base[1] = max(base[1], bottom * 0.8)
        s.card(foliage, base, up * size, side * size, (0, radius * 1.1, 0), centre)
    s.save()


def shrub(name, height, radius, seed, foliage, cards=26, card=0.8, flat=1.0, wood=None):
    rng = np.random.default_rng(seed)
    s, m = Shape(name), leaves(foliage)
    centre = np.array((0, height * 0.2, 0))
    for i in range(cards):
        a, u = i * 2.39996, (i + 0.5) / cards
        r = radius * np.sqrt(u) * 0.72
        base = np.array((np.cos(a) * r, height * 0.02, np.sin(a) * r))
        tall = height * np.sqrt(max(1 - (r / radius)**2 * flat, 0.12)) * rng.uniform(0.85, 1.05)
        up = np.array((np.cos(a) * r * 0.45, tall, np.sin(a) * r * 0.45))
        b = rng.uniform(0, np.pi)
        s.card(m, base, up, np.array((np.cos(b), 0, np.sin(b))) * card * rng.uniform(0.85, 1.2), (0, height * 0.7, 0), centre)
    s.save()


def tuft(name, height, width, cards, spread, seed, picture):
    """Reeds, grass and flowers: upright cards over a patch of ground. All of it is lit like the ground."""
    rng = np.random.default_rng(seed)
    s, m = Shape(name), leaves(picture)
    for i in range(cards):
        a, r = i * 2.39996, spread * np.sqrt((i + 0.5) / cards)
        b = i * np.pi * 0.382 + rng.uniform(-0.3, 0.3)
        s.card(m, np.array((np.cos(a) * r, -0.03, np.sin(a) * r)), np.array((rng.normal(0, 0.06), 1, rng.normal(0, 0.06))) * height * rng.uniform(0.82, 1.0),
               np.array((np.cos(b), 0, np.sin(b))) * width, (0, 1, 0))
    s.save()


def block(name, seed, size):
    """A rounded stone."""
    rng = np.random.default_rng(seed)
    s = Shape(name)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 11), np.linspace(-0.75, np.pi / 2, 6))
    n = np.stack((np.cos(v) * np.cos(u), np.sin(v), np.cos(v) * np.sin(u)), -1)
    bumps = rng.normal(size=(8, 3))
    r = 1 + 0.16 * np.sin(n @ bumps.T * 1.7).sum(-1) / 2
    p = n * r[..., None] * size
    p[:, -1] = p[:, 0]
    q = np.array([i * 11 + j for i in range(5) for j in range(10)])
    s.add(bark("stone"), p.reshape(-1, 3), n.reshape(-1, 3), np.stack((u / np.pi * 1.5, v), -1).reshape(-1, 2), np.column_stack((q, q + 11, q + 1, q + 1, q + 11, q + 12)).ravel())
    s.save()


def hedge(name):
    """One metre of clipped hedge, 1 m wide and 1.2 m high; the rows are made of these."""
    rng = np.random.default_rng(5)
    s, m, solid = Shape(name), leaves("leaves_hedge"), bark("hedge_side")
    w, h, x = 0.42, 1.12, 0.5
    for p, n in ((((-x, 0, w), (x, 0, w), (x, h, w), (-x, h, w)), (0, 0.2, 1)), (((x, 0, -w), (-x, 0, -w), (-x, h, -w), (x, h, -w)), (0, 0.2, -1)),
                 (((-x, h, w), (x, h, w), (x, h, -w), (-x, h, -w)), (0, 1, 0)), (((x, 0, w), (x, 0, -w), (x, h, -w), (x, h, w)), (1, 0.2, 0)),
                 (((-x, 0, -w), (-x, 0, w), (-x, h, w), (-x, h, -w)), (-1, 0.2, 0))):
        s.add(solid, np.array(p, float), np.tile(np.array(n) / np.linalg.norm(n), (4, 1)), [(0, 1), (1, 1), (1, 0), (0, 0)], (0, 1, 2, 0, 2, 3))
    for i in range(12):
        z = (-1, 1)[i % 2] * w
        base = np.array((rng.uniform(-0.45, 0.45), rng.uniform(0.0, 0.85), z * 0.93))
        s.card(m, base, np.array((rng.normal(0, 0.1), 0.42, z * 0.35)), np.array((0.55, rng.normal(0, 0.1), 0)), (0, 0.5, 0), np.array((base[0], 0.4, 0)))
    s.save()


def main():
    twig_picture("leaves_linden", (74, 102, 42), "heart", 120, 210, 1)
    twig_picture("leaves_alder", (54, 78, 38), "round", 105, 230, 2)
    twig_picture("leaves_willow", (104, 124, 78), "narrow", 190, 340, 3)
    twig_picture("leaves_shrub", (76, 106, 44), "round", 84, 300, 4)
    twig_picture("leaves_shrub_red", (112, 44, 46), "round", 80, 320, 5, bark=(70, 40, 36))
    twig_picture("leaves_shrub_brown", (128, 84, 44), "round", 74, 320, 6, bark=(84, 60, 40), flowers=[(196, 122, 52)])
    twig_picture("leaves_hedge", (62, 92, 36), "round", 74, 420, 7)
    twig_picture("leaves_mountain_pine", (52, 74, 40), "needle", 130, 1500, 8, bark=(76, 56, 42))
    twig_picture("leaves_juniper", (66, 88, 62), "needle", 90, 1700, 9)
    stalk_picture("reed", 58, [(88, 104, 48), (74, 94, 44), (112, 112, 62)], 10, plume=(108, 94, 66), width=9, tall=(0.6, 0.96))
    stalk_picture("tall_grass", 80, [(128, 134, 66), (104, 122, 56), (156, 146, 84)], 11, width=6, lean=0.16, tall=(0.35, 0.95))
    stalk_picture("flowers_yellow", 80, [(84, 112, 44), (96, 122, 50)], 12, flowers=[(236, 190, 40), (242, 214, 92)], width=6, tall=(0.4, 0.93))
    stalk_picture("flowers_orange", 80, [(92, 104, 44), (108, 112, 52)], 13, flowers=[(214, 118, 38), (190, 88, 34), (226, 160, 52)], width=6, tall=(0.4, 0.93))
    stalk_picture("flowers_mixed", 70, [(88, 116, 48), (100, 124, 54)], 14, flowers=[(238, 232, 214), (222, 200, 120), (188, 120, 168), (150, 130, 196)], width=6, tall=(0.4, 0.93))
    stalk_picture("flowers_meadow", 60, [(118, 130, 60), (98, 120, 52)], 15, flowers=[(240, 238, 228), (232, 196, 60), (150, 120, 180)], width=5, lean=0.14, tall=(0.35, 0.93))
    bark_picture("bark_grey", (66, 58, 50), (124, 114, 102), 20)
    bark_picture("bark_dark", (46, 40, 34), (92, 82, 70), 21)
    bark_picture("bark_willow", (74, 64, 50), (138, 124, 100), 22)
    bark_picture("stone", (104, 100, 96), (164, 158, 152), 23, (1, 1))
    v = noise(128, 24, 7)[..., None]
    v = np.clip((v - 0.3) * 2, 0, 1)
    Image.fromarray(((1 - v) * (30, 46, 20) + v * (84, 116, 48)).astype("u1")).save(PICTURES / "hedge_side.png")

    tree("linden", 17.5, 4.6, 2.4, 1, "leaves_linden", "bark_grey", 10, 330, 2.6, 0.38, trunk=0.32)
    tree("alder", 15.5, 2.9, 2.6, 2, "leaves_alder", "bark_dark", 9, 270, 2.1, 0.42, trunk=0.2)
    tree("willow", 12.5, 5.6, 1.5, 3, "leaves_willow", "bark_willow", 10, 360, 2.7, 0.5, droop=0.55, trunk=0.36)
    shrub("mountain_pine", 1.5, 1.5, 4, "leaves_mountain_pine", 30, 1.1)
    shrub("juniper", 2.2, 0.8, 5, "leaves_juniper", 20, 0.8, 0.7)
    shrub("shrub_green", 1.5, 1.0, 6, "leaves_shrub", 20, 1.05)
    shrub("shrub_red", 0.9, 0.7, 7, "leaves_shrub_red", 14, 0.75)
    shrub("shrub_brown", 0.8, 0.7, 8, "leaves_shrub_brown", 14, 0.75)
    shrub("shrub_low", 0.7, 0.7, 9, "leaves_shrub", 14, 0.75)
    tuft("reed", 2.1, 1.7, 9, 1.15, 10, "reed")
    tuft("tall_grass", 0.7, 0.9, 6, 0.5, 11, "tall_grass")
    for n, h in (("flowers_yellow", 0.5), ("flowers_orange", 0.55), ("flowers_mixed", 0.5), ("flowers_meadow", 0.6)):
        tuft(n, h, 0.6, 6, 0.4, 12, n)
    block("boulder", 13, 0.5)
    hedge("hedge")


if __name__ == "__main__":
    main()
