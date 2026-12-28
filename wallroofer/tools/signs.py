"""The signs of the petrol stations: logos and flat shapes in the chains' own colours of the early 2000s.

Used by make_textures.py. Lengths are metres from the top left corner of a sign. The marks belong to their owners;
they are here only to show the stations as they were. The logos of ABC, Esso and Neste Oil come from the files in tools/logos.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

LOGOS = Path(__file__).parent / "logos"

SHARP = 3                                   # drawn this many times larger and then scaled down
AMBER, ORANGE, YELLOW, OLIVE = (238, 160, 24), (228, 116, 36), (252, 232, 24), (236, 206, 24)
GREEN, DARK, WHITE = (74, 176, 44), (28, 28, 30), (240, 240, 236)
NAVY, NESTE_GREEN, NESTE_SKY = (24, 32, 124), (106, 178, 32), (92, 160, 212)
ESSO_BLUE, ESSO_RED = (22, 62, 140), (206, 30, 46)
LED, LED_OFF = (255, 60, 56), (52, 22, 24)
FONT = "DejaVuSans-Bold.ttf"
SEGMENTS = dict(zip("0123456789", ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgedc", "abc", "abcdefg", "abcfgd")))


class Sheet:
    """A sign being drawn: w and h in metres, px pixels a metre."""

    def __init__(self, w, h, back, px=256):
        self.k = px * SHARP
        self.size = round(w * px), round(h * px)
        self.im = Image.new("RGB", (self.size[0] * SHARP, self.size[1] * SHARP), back)
        self.d = ImageDraw.Draw(self.im)

    def p(self, points):
        return [(float(x) * self.k, float(y) * self.k) for x, y in points]

    def box(self, x0, y0, x1, y1, fill, corner=0.0, line=None, width=0.0):
        self.d.rounded_rectangle([*self.p([(x0, y0)])[0], *self.p([(x1, y1)])[0]], corner * self.k, fill, line, round(width * self.k))

    def disc(self, x, y, rx, ry, fill, line=None, width=0.0):
        self.d.ellipse([*self.p([(x - rx, y - ry)])[0], *self.p([(x + rx, y + ry)])[0]], fill, line, round(width * self.k))

    def shape(self, points, fill, line=None, width=0.0):
        self.d.polygon(self.p(points), fill)
        if line:
            self.stroke([*points, points[0], points[1]], line, width)

    def stroke(self, points, colour, width):
        q, r = self.p(points), width * self.k / 2
        self.d.line(q, colour, round(2 * r), joint="curve")
        for x, y in q:
            self.d.ellipse([x - r, y - r, x + r, y + r], colour)

    def text(self, x, y, words, size, fill, wide=None, slant=0.0, anchor="mm", line=None):
        """Words with their middle at x, y (anchor lm: their left end), squeezed to a width if one is given."""
        try:
            font = ImageFont.truetype(FONT, 200)
        except OSError:                                         # not on this computer; the letters look a little different
            font = ImageFont.load_default(200)
        a, b, c, e = font.getbbox(words)
        im = Image.new("L", (c - a + 60, e - b + 60))
        ImageDraw.Draw(im).text((30 - a, 30 - b), words, 255, font)
        s = size * self.k / (e - b)
        w = (wide * self.k if wide else (c - a) * s) * im.width / (c - a)
        im = im.resize((max(1, round(w)), max(1, round(im.height * s))), Image.LANCZOS)
        if slant:
            more = round(slant * im.height)
            im = im.transform((im.width + more, im.height), Image.AFFINE, (1, slant, -more, 0, 1, 0), Image.BICUBIC)
        X, Y = x * self.k - (im.width / 2 if anchor == "mm" else 30 * w / im.width), y * self.k - im.height / 2
        self.im.paste(Image.new("RGB", im.size, fill), (round(X), round(Y)), im)

    def logo(self, name, x, y, width, colour=None):
        """A logo with its left top corner at x, y, as it is or in one colour."""
        im = name if isinstance(name, Image.Image) else Image.open(LOGOS / f"{name}.png").convert("RGBA")
        w = round(width * self.k)
        im = im.resize((w, round(w * im.height / im.width)), Image.LANCZOS)
        self.im.paste(Image.new("RGB", im.size, colour) if colour else im.convert("RGB"), (round(x * self.k), round(y * self.k)), im.getchannel("A"))

    def price(self, x, y, digits, size, lit=LED, off=LED_OFF, back=(16, 12, 14)):
        """A price in seven segments, its left top corner at x, y; the last digit is smaller."""
        w, gap = 0.52 * size, 0.2 * size
        whole = 3 * w + 0.7 * w + 4 * gap
        if back:
            self.box(x, y, x + whole + gap, y + 1.36 * size, back)
        at = x + gap
        for i, c in enumerate(digits.replace(".", "")):
            s = 0.7 if i == 3 else 1.0
            self.digit(at, y + 0.18 * size, c, size * s, lit, off)
            at += w * s + gap
            if i == 0:
                self.disc(at - 0.45 * gap, y + 1.16 * size, 0.08 * size, 0.08 * size, lit)
        return whole + gap

    def digit(self, x, y, c, size, lit, off):
        w, h, t = 0.52 * size, size, 0.13 * size
        lines = dict(a=((0, 0), (w, 0)), b=((w, 0), (w, h / 2)), c=((w, h / 2), (w, h)), d=((0, h), (w, h)), e=((0, h / 2), (0, h)),
                     f=((0, 0), (0, h / 2)), g=((0, h / 2), (w, h / 2)))
        for on in (False, True):
            for name, ((x0, y0), (x1, y1)) in lines.items():
                if (name in SEGMENTS[c]) == on and (on or off):
                    self.stroke([(x + x0, y + y0), (x + x1, y + y1)], lit if on else off, t)

    def done(self):
        return np.asarray(self.im.resize(self.size, Image.LANCZOS))


def abc_word():
    """Only the letters of the ABC logo: what is yellow in its lower part, without the mark of a registered name."""
    im = Image.open(LOGOS / "abc.png").convert("RGB").crop((50, 398, 456, 572))
    r, g, b = np.moveaxis(np.asarray(im, float), 2, 0)
    amount = np.clip((r - 70) / 170, 0, 1) * np.clip((g - 60) / 150, 0, 1)
    yellow = (r > 200) & (g > 205) & (b < 110)
    yellow[105:, 386:] = False
    near = yellow.copy()
    for _ in range(2):                                          # the soft edge of the letters
        near[1:] |= near[:-1].copy()
        near[:-1] |= near[1:].copy()
        near[:, 1:] |= near[:, :-1].copy()
        near[:, :-1] |= near[:, 1:].copy()
    near[105:, 386:] = False
    out = Image.new("RGBA", im.size, YELLOW)
    out.putalpha(Image.fromarray((255 * amount * near).astype(np.uint8)))
    return out.crop(out.getchannel("A").getbbox())


def fuel(s, x, y, w, rows, colour, size):
    """Rows of prices: name and price."""
    for i, (name, price) in enumerate(rows):
        s.text(x + 0.06 * w, y + size * (0.68 + 1.75 * i), name, 0.62 * size, colour, anchor="lm")
        s.price(x + 0.36 * w, y + size * 1.75 * i, price, size)


PRICES = [("95", "1.159"), ("98", "1.189"), ("D", "0.829")]


def abc_tall():
    s = Sheet(1.5, 5.4, AMBER)
    for x in (0.2, 1.3):
        s.stroke([(x, 0), (x, 5.4)], (176, 112, 16), 0.012)
    s.box(0.22, 0.1, 1.28, 1.7, OLIVE)
    s.logo("abc", 0.24, 0.22, 1.02)
    s.text(0.75, 1.92, "Deli", 0.26, GREEN, slant=0.2)
    s.box(0.2, 2.2, 1.3, 3.42, (32, 140, 62))
    fuel(s, 0.2, 2.3, 1.1, PRICES, WHITE, 0.22)
    s.text(0.75, 3.66, "CarWash", 0.17, WHITE, 0.92)
    s.box(0.45, 3.86, 1.05, 4.22, (20, 122, 84))
    s.text(0.75, 4.0, "S-Etukortti", 0.08, WHITE, 0.52)
    return s.done()


def abc_low():
    s = Sheet(1.6, 3.9, AMBER)
    for x in (0.24, 1.36):
        s.stroke([(x, 0), (x, 3.9)], (176, 112, 16), 0.012)
    for y in (1.5, 2.9, 3.52):
        s.stroke([(0, y), (1.6, y)], (176, 112, 16), 0.012)
    s.box(0.26, 0.1, 1.34, 1.46, OLIVE)
    s.logo("abc", 0.275, 0.13, 1.05)
    s.box(0.24, 1.98, 1.36, 2.86, (70, 186, 84))
    fuel(s, 0.24, 2.08, 1.12, [("95", "1.149"), ("D", "0.819")], WHITE, 0.22)
    s.box(0.24, 2.97, 1.36, 3.46, WHITE)
    s.shape([(0.3, 3.22), (0.46, 3.05), (0.62, 3.22), (0.46, 3.39)], (24, 110, 190))
    s.text(0.98, 3.13, "MEILTÄ SAAT", 0.07, (40, 50, 80), 0.6)
    s.text(0.98, 3.29, "BONUSTA", 0.11, (40, 50, 80), 0.62)
    return s.done()


def abc_letters_sign():
    s = Sheet(2.4, 1.2, DARK)
    s.logo(abc_word(), 0.1, 0.13, 2.2)
    return s.done()


def abc_deli():
    s = Sheet(3.0, 0.6, YELLOW)
    s.box(0.0, 0.0, 1.35, 0.6, DARK)
    s.logo(abc_word(), 0.1, 0.05, 1.15)
    s.text(2.15, 0.3, "Deli", 0.4, GREEN, slant=0.2)
    return s.done()


def abc_automat():
    s = Sheet(1.6, 0.4, ORANGE)
    s.text(0.8, 0.2, "Automat", 0.24, WHITE, 1.35, slant=0.2)
    return s.done()


def neste_tall(mirrored=False):
    """The tall pylon. Its outline is the shape "neste_pylon" in petrol.py; seen from behind, the drop is the other way round."""
    s, white = Sheet(1.7, 7.4, NAVY), (214, 218, 222)
    arc = lambda x, y, r, a, b: [(x + r * np.cos(t), y + r * np.sin(t)) for t in np.radians(np.linspace(a, b, 40))]
    s.shape([(0.04, 7.4), *arc(0.73, 0.73, 0.69, 180, 270), (1.42, 0.04), (1.42, 0.31), (1.66, 0.31), (1.66, 7.4)], white)
    s.box(0.1, 0.95, 1.6, 7.4, NAVY)
    big = [*arc(0.751, 0.74, 0.65, 0, 270), (1.373, 0.09)]      # both drops are circles with one square corner
    small = [*arc(1.234, 0.72, 0.366, 0, 270), (1.6, 0.354)]
    for q in (big, small):
        s.shape(q, white, white, 0.12)
    s.shape(small, NESTE_SKY)
    s.shape(big, NESTE_GREEN)
    lens = Image.new("L", s.im.size, 0), Image.new("L", s.im.size, 0)
    for im, q in zip(lens, (big, small)):
        ImageDraw.Draw(im).polygon(s.p(q), 255)
    s.im.paste(white, (0, 0), Image.fromarray(np.minimum(*map(np.asarray, lens))))
    if mirrored:
        s.im = ImageOps.mirror(s.im)
        s.d = ImageDraw.Draw(s.im)
    s.stroke([(0.1, 1.44), (1.6, 1.44)], (12, 16, 70), 0.012)
    s.logo("neste_oil", 0.17, 1.64, 1.36, WHITE)
    s.stroke([(0.1, 2.0), (1.6, 2.0)], (12, 16, 70), 0.012)
    s.box(0.3, 2.3, 1.4, 2.54, YELLOW)
    s.text(0.85, 2.42, "24 h", 0.11, NAVY)
    s.box(0.6, 3.02, 1.1, 3.55, None, 0.08, WHITE, 0.07)
    s.box(0.68, 3.3, 1.02, 3.42, WHITE)
    for x in (0.66, 1.04):
        s.stroke([(x, 3.55), (x, 3.66)], WHITE, 0.09)
    for i in range(6):
        s.disc(0.38 + 0.19 * i, 4.15, 0.075, 0.075, ORANGE)
    return s.done()


def neste_prices():
    s = Sheet(1.4, 2.25, NAVY)
    for i, (name, price) in enumerate((("95", "1.159"), ("98", "1.189"), ("D", "0.829"))):
        s.text(0.16, 0.36 + 0.33 * i, name, 0.12, WHITE, anchor="lm")
        s.price(0.55, 0.22 + 0.33 * i, price, 0.22, back=None, off=None)
    s.stroke([(0, 1.4), (1.4, 1.4)], (14, 20, 90), 0.012)
    return s.done()


def neste_way(mirrored=False):
    """The low sign at the driveway; its arrow points the same way on both sides."""
    s = Sheet(1.5, 2.0, NAVY)
    s.shape([(1.5 - x if mirrored else x, y) for x, y in ((0.09, 0.4), (0.31, 0.22), (0.31, 0.58))], NESTE_GREEN)
    s.logo("neste_oil", 0.11 if mirrored else 0.39, 0.34, 1.0, WHITE)
    return s.done()


def neste_wash():
    s = Sheet(1.5, 2.7, (28, 66, 168))
    s.text(0.12, 0.24, "QUICK", 0.13, NESTE_GREEN, 0.66, anchor="lm")
    s.text(1.1, 0.24, "wash", 0.15, (244, 150, 40), 0.5, slant=0.2)
    s.stroke([(0.14 + 0.06 * i, 0.4 - 0.05 * np.sin(np.pi * i / 20)) for i in range(21)], (244, 150, 40), 0.022)
    for y in (0.62, 1.3, 1.95):
        s.stroke([(0, y), (1.5, y)], (20, 48, 130), 0.01)
    return s.done()


def esso_tall():
    s = Sheet(1.7, 5.4, (150, 154, 158))
    s.box(0.04, 0.04, 1.66, 1.84, WHITE)
    s.logo("esso", 0.11, 0.42, 1.48)
    s.box(0.04, 1.94, 1.66, 2.5, (244, 172, 40))
    s.text(0.85, 2.22, "Kahvio", 0.24, ESSO_RED, 1.1)
    s.box(0.04, 2.6, 1.66, 3.1, ESSO_RED, 0, WHITE, 0.03)
    s.text(0.45, 2.85, "24 h", 0.2, WHITE)
    s.box(0.04, 3.2, 1.66, 3.76, ESSO_BLUE, 0, WHITE, 0.03)
    s.text(0.85, 3.48, "Autopesu", 0.22, WHITE, 1.2)
    for i, (name, price) in enumerate((("95", "1.159"), ("D", "0.829"))):
        y = 3.86 + 0.76 * i
        s.box(0.04, y, 1.66, y + 0.66, ESSO_BLUE, 0, WHITE, 0.03)
        s.text(0.14, y + 0.33, name, 0.16, WHITE, anchor="lm")
        s.price(0.62, y + 0.11, price, 0.32, WHITE, None, None)
    return s.done()


def esso_word():
    s = Sheet(1.6, 0.6, ESSO_RED)
    s.text(0.8, 0.3, "ESSO", 0.3, WHITE, 1.15)
    return s.done()


def esso_strip(left, right):
    s = Sheet(8.0, 0.8, ESSO_BLUE, 128)
    for word, x in ((left, 1.4), (right, 5.6)) if right == "TigerWash" else ((left, 2.4), (right, 6.4)):
        s.text(x, 0.4, word, 0.3 if word != "TigerWash" else 0.44, WHITE)
    rng = np.random.default_rng(4)
    for x in (4.0, 4.25, 7.2, 7.5, 7.75) if right == "TigerWash" else (0.25, 0.5, 0.8, 4.0, 4.25):
        s.disc(x, 0.2 + 0.4 * rng.random(), *[0.07 + 0.05 * rng.random()] * 2, (96, 170, 224))
    return s.done()


SIGNS = {                                                   # width and height in metres
    "sign_abc_tall": (1.5, 5.4, abc_tall), "sign_abc_low": (1.6, 3.9, abc_low), "sign_abc_letters": (2.4, 1.2, abc_letters_sign),
    "sign_abc_deli": (3.0, 0.6, abc_deli), "sign_abc_automat": (1.6, 0.4, abc_automat),
    "sign_neste_tall": (1.7, 7.4, neste_tall), "sign_neste_tall_back": (1.7, 7.4, lambda: neste_tall(True)),
    "sign_neste_prices": (1.4, 2.25, neste_prices), "sign_neste_wash": (1.5, 2.7, neste_wash),
    "sign_neste_way": (1.5, 2.0, neste_way), "sign_neste_way_back": (1.5, 2.0, lambda: neste_way(True)),
    "sign_esso_tall": (1.7, 5.4, esso_tall), "sign_esso_word": (1.6, 0.6, esso_word),
    "sign_esso_service": (8.0, 0.8, lambda: esso_strip("Pikahuolto", "TigerWash")),
    "sign_esso_wash": (8.0, 0.8, lambda: esso_strip("TigerWash", "Huolto")),
}
