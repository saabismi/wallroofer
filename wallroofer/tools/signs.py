"""The signs of the petrol stations, drawn as flat shapes in the chains' own colours of the early 2000s.

Used by make_textures.py. Lengths are metres from the top left corner of a sign. The marks belong to their owners;
they are here only to show the stations as they were.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SHARP = 3                                   # drawn this many times larger and then scaled down
AMBER, ORANGE, YELLOW, OLIVE = (238, 160, 24), (228, 116, 36), (246, 222, 40), (236, 206, 24)
GREEN, DARK, WHITE, PAPER = (74, 176, 44), (28, 28, 30), (240, 240, 236), (214, 216, 226)
NAVY, NESTE_GREEN, NESTE_SKY = (24, 36, 128), (92, 200, 40), (60, 152, 204)
ESSO_BLUE, ESSO_RED = (22, 62, 140), (206, 30, 46)
LED, LED_OFF = (255, 60, 56), (52, 22, 24)
FONT = "DejaVuSans-Bold.ttf"
SEGMENTS = dict(zip("0123456789", ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgedc", "abc", "abcdefg", "abcfgd")))


class Sheet:
    """A sign being drawn: w and h in metres, px pixels a metre."""

    def __init__(self, w, h, back, px=160):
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


def curve(points, closed=False, n=8):
    """A smooth line through the points."""
    p = np.asarray(points, float)
    q = np.vstack([p[-1:], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.arange(n)[:, None] / n
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
    return np.vstack([*out, p[:1] if closed else p[-1:]])


# The ABC mark in the units of a sketch 300 wide: thumb, the lines between the fingers, and the letters as strokes of a brush.
HAND = [(178, 12), (196, 17), (203, 40), (200, 66), (208, 88), (230, 116), (237, 146), (234, 172), (254, 184), (250, 212), (234, 238), (208, 252),
        (188, 257), (172, 246), (156, 253), (132, 254), (108, 246), (90, 231), (85, 214), (92, 200), (80, 188), (77, 166), (89, 150), (84, 134), (92, 115),
        (96, 96), (108, 83), (130, 80), (147, 88), (153, 72), (148, 50), (153, 26), (164, 14)]
FINGERS = [[(97, 104), (114, 126), (144, 131), (168, 115), (166, 97), (147, 88)], [(89, 150), (114, 158), (148, 152), (168, 140)],
           [(92, 200), (120, 208), (150, 200), (165, 184)], [(95, 228), (125, 236), (155, 232)], [(172, 246), (166, 236)],
           [(187, 148), (190, 170), (208, 184), (234, 172)], [(128, 96), (118, 104)]]
LETTERS = [[(10, 96), (28, 56), (46, 12)], [(46, 12), (52, 50), (56, 92)], [(22, 64), (56, 58)],
           [(88, 14), (81, 52), (75, 90)], [(76, 18), (98, 8), (114, 16), (110, 34), (86, 48)], [(86, 48), (108, 50), (116, 66), (102, 84), (75, 90)],
           [(178, 30), (170, 12), (152, 16), (138, 44), (138, 74), (152, 90), (172, 80)], [(208, 8), (199, 62)], [(194, 90), (195, 90.5)]]


def abc_letters(s, x, y, width, edge=True):
    k = width / 220
    lines = [curve(np.asarray(q, float) * k + (x, y)) if len(q) > 2 else np.asarray(q, float) * k + (x, y) for q in LETTERS]
    for colour, w in (((DARK, 25),) if edge else ()) + ((YELLOW, 13),):
        for q in lines:
            s.stroke(q, colour, w * k)


def abc_mark(s, x, y, width):
    """The thumb in its circle over the letters. x, y: left top corner; the height is 1.24 times the width."""
    k = width / 300
    at = lambda q: np.asarray(q, float) * k + (x, y)
    s.shape(at([(4, 240), (36, 236), (264, 236), (298, 240), (299, 371), (1, 371)]), GREEN, DARK, 5 * k)
    s.disc(x + 160 * k, y + 150 * k, 133 * k, 133 * k, ORANGE, DARK, 5 * k)
    s.shape(at([(30, 371), (30, 290), (90, 262), (240, 262), (270, 290), (270, 371)]), GREEN)
    s.shape(curve(at(HAND), True), PAPER, DARK, 5 * k)
    for q in FINGERS:
        s.stroke(curve(at(q)) if len(q) > 2 else at(q), DARK, 4 * k)
    abc_letters(s, x + 38 * k, y + 266 * k, 225 * k)


def fuel(s, x, y, w, rows, colour, size):
    """Rows of prices: name and price."""
    for i, (name, price) in enumerate(rows):
        s.text(x + 0.06 * w, y + size * (0.68 + 1.75 * i), name, 0.62 * size, colour, anchor="lm")
        s.price(x + 0.36 * w, y + size * 1.75 * i, price, size)


PRICES = [("95E", "1.159"), ("98E", "1.189"), ("D", "0.829")]


def abc_tall():
    s = Sheet(1.5, 5.4, AMBER)
    for x in (0.2, 1.3):
        s.stroke([(x, 0), (x, 5.4)], (176, 112, 16), 0.012)
    s.box(0.22, 0.1, 1.28, 1.7, OLIVE)
    abc_mark(s, 0.24, 0.24, 1.02)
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
    abc_mark(s, 0.28, 0.13, 1.05)
    s.box(0.24, 1.98, 1.36, 2.86, (70, 186, 84))
    fuel(s, 0.24, 2.08, 1.12, [("95", "1.149"), ("D", "0.819")], WHITE, 0.22)
    s.box(0.24, 2.97, 1.36, 3.46, WHITE)
    s.shape([(0.3, 3.22), (0.46, 3.05), (0.62, 3.22), (0.46, 3.39)], (24, 110, 190))
    s.text(0.98, 3.13, "MEILTÄ SAAT", 0.07, (40, 50, 80), 0.6)
    s.text(0.98, 3.29, "BONUSTA", 0.11, (40, 50, 80), 0.62)
    return s.done()


def abc_letters_sign():
    s = Sheet(2.4, 1.2, DARK)
    abc_letters(s, 0.12, 0.1, 2.24, False)
    return s.done()


def abc_deli():
    s = Sheet(3.0, 0.6, YELLOW)
    s.box(0.0, 0.0, 1.35, 0.6, DARK)
    abc_letters(s, 0.16, 0.05, 1.05, False)
    s.text(2.15, 0.3, "Deli", 0.4, GREEN, slant=0.2)
    return s.done()


def abc_automat():
    s = Sheet(1.6, 0.4, ORANGE)
    s.text(0.8, 0.2, "Automat", 0.24, WHITE, 1.35, slant=0.2)
    return s.done()


# The letters of Neste as strokes on a grid 1 wide and 1.2 high.
NESTE = {"N": [[(0, 1.2), (0, 0), (0.75, 0), (1, 0.25), (1, 1.2)]], "E": [[(1, 0), (0, 0), (0, 1.2), (1, 1.2)], [(0, 0.6), (0.9, 0.6)]],
         "S": [[(1, 0), (0, 0), (0, 0.6), (1, 0.6), (1, 1.2), (0, 1.2)]], "T": [[(0, 0), (1, 0)], [(0.5, 0), (0.5, 1.2)]],
         "O": [[(0, 0), (1, 0), (1, 1.2), (0, 1.2), (0, 0), (0.1, 0)]], "I": [[(0.15, 0), (0.15, 1.2)]], "L": [[(0, 0), (0, 1.2), (0.85, 1.2)]]}


def neste_words(s, x, y, width, colour, words="NESTE OIL"):
    step = [0.7 if c == " " else 0.75 if c == "I" else 1.45 for c in words]
    k, at = width / (sum(step) - 0.45), 0.0
    for c, w in zip(words, step):
        for q in NESTE.get(c, ()):
            s.stroke([(x + (at + a) * k, y + b * k) for a, b in q], colour, 0.24 * k)
        at += w


def neste_tall():
    s = Sheet(1.7, 7.4, NAVY)
    for x in (0.03, 1.67):
        s.stroke([(x, 0), (x, 7.4)], WHITE, 0.035)
    neste_words(s, 0.24, 1.72, 1.22, WHITE)
    s.box(0.3, 2.3, 1.4, 2.52, YELLOW)
    s.text(0.85, 2.41, "24 h", 0.1, NAVY)
    s.box(0.6, 3.02, 1.1, 3.55, None, 0.08, WHITE, 0.07)
    s.box(0.68, 3.3, 1.02, 3.42, WHITE)
    for x in (0.66, 1.04):
        s.stroke([(x, 3.55), (x, 3.66)], WHITE, 0.09)
    for i in range(6):
        s.disc(0.38 + 0.19 * i, 4.15, 0.075, 0.075, ORANGE)
    return s.done()


def neste_prices():
    s = Sheet(1.5, 1.7, NAVY)
    fuel(s, 0.12, 0.2, 1.3, [("95", "1.159"), ("98", "1.189"), ("D", "0.829")], WHITE, 0.26)
    return s.done()


def neste_way():
    s = Sheet(1.7, 0.62, NAVY)
    s.shape([(0.12, 0.31), (0.36, 0.12), (0.36, 0.5)], NESTE_GREEN)
    neste_words(s, 0.48, 0.24, 1.05, WHITE)
    return s.done()


def esso_oval(s, x, y, w):
    s.disc(x, y, 0.5 * w, 0.39 * w, WHITE, ESSO_BLUE, 0.055 * w)
    s.text(x - 0.21 * w, y - 0.015 * w, "E", 0.34 * w, ESSO_RED, 0.2 * w)
    for i, c in enumerate("sso"):
        s.text(x + (-0.045 + 0.135 * i) * w, y + 0.03 * w, c, 0.24 * w, ESSO_RED, 0.145 * w)


def esso_tall():
    s = Sheet(1.7, 5.4, (150, 154, 158))
    s.box(0.04, 0.04, 1.66, 1.84, WHITE)
    esso_oval(s, 0.85, 0.94, 1.42)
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
    s = Sheet(8.0, 0.8, ESSO_BLUE)
    for word, x in ((left, 1.4), (right, 5.6)) if right == "TigerWash" else ((left, 2.4), (right, 6.4)):
        s.text(x, 0.4, word, 0.3 if word != "TigerWash" else 0.44, WHITE)
    rng = np.random.default_rng(4)
    for x in (4.0, 4.25, 7.2, 7.5, 7.75) if right == "TigerWash" else (0.25, 0.5, 0.8, 4.0, 4.25):
        s.disc(x, 0.2 + 0.4 * rng.random(), *[0.07 + 0.05 * rng.random()] * 2, (96, 170, 224))
    return s.done()


SIGNS = {                                                   # width and height in metres
    "sign_abc_tall": (1.5, 5.4, abc_tall), "sign_abc_low": (1.6, 3.9, abc_low), "sign_abc_letters": (2.4, 1.2, abc_letters_sign),
    "sign_abc_deli": (3.0, 0.6, abc_deli), "sign_abc_automat": (1.6, 0.4, abc_automat),
    "sign_neste_tall": (1.7, 7.4, neste_tall), "sign_neste_prices": (1.5, 1.7, neste_prices), "sign_neste_way": (1.7, 0.62, neste_way),
    "sign_esso_tall": (1.7, 5.4, esso_tall), "sign_esso_word": (1.6, 0.6, esso_word),
    "sign_esso_service": (8.0, 0.8, lambda: esso_strip("Pikahuolto", "TigerWash")),
    "sign_esso_wash": (8.0, 0.8, lambda: esso_strip("TigerWash", "Huolto")),
}
