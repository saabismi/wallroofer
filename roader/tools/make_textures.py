"""Draws the textures that are not in the human folder:  python make_textures.py ../roader/data/textures/generated"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

N = 256
rng = np.random.default_rng(5)
noise = lambda s: (lambda a: (a - a.mean()) / a.std())(gaussian_filter(rng.normal(size=(N, N)), s, mode="wrap"))


def save(name, colour, layers, joints=None):
    a = np.array(colour, float) + sum(layers)[..., None]
    if joints is not None:
        a[joints] *= 0.72
    Image.fromarray(np.clip(a, 0, 255).astype("u1")).save(Path(sys.argv[1]) / f"{name}.png")


speckle = lambda: 11 * noise(0.8) + 7 * noise(2.0)
joint = np.zeros((N, N), bool)
joint[:, 0:2] = joint[:, 128:130] = True               # stones are 1 m long, the texture covers 2 m
joint = joint | joint.T
save("granite_salmon", (203, 146, 124), [speckle()], joint)
save("granite_grey", (150, 148, 144), [speckle()], joint)
save("concrete", (156, 154, 148), [3 * noise(0.7) + 5 * noise(12)])
save("railing_steel", (118, 124, 126), [2 * noise(1.0)])
brick = np.zeros((N, N), bool)                           # paving stones of 10 x 20 cm, the texture covers 1.2 m
for row in range(12):
    y = int(round(row * N / 12))
    brick[y:y + 1] = True
    for k in range(6):
        brick[y:int(round((row + 1) * N / 12)), int(round(((k + 0.5 * (row % 2)) * N / 6) % N))] = True
save("paving_grey", (158, 153, 143), [4 * noise(0.8) + 4 * noise(6)], brick)
save("marking_white", (222, 222, 214), [5 * noise(0.8) + 5 * noise(5)])
save("marking_yellow", (214, 170, 58), [5 * noise(0.8) + 5 * noise(5)])
save("railing_light", (226, 228, 229), [1.5 * noise(1.0)])
save("pipe_dark", (24, 24, 22), [2 * noise(1.0)])                 # inside a pipe under a road
