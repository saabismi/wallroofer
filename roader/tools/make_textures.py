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
save("granite_red", (166, 98, 78), [speckle()], joint)
save("granite_grey", (150, 148, 144), [speckle()], joint)
save("concrete", (156, 154, 148), [3 * noise(0.7) + 5 * noise(12)])
save("railing_steel", (118, 124, 126), [2 * noise(1.0)])
