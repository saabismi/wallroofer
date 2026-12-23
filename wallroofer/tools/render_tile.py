#!/usr/bin/env python3
"""Pictures of finished tiles, made with Blender's Python module (pip install bpy).

Usage: python render_tile.py TILE.gltf OUTPUT_PREFIX [--view AZIMUTH ELEVATION X Y RADIUS] ...

X, Y and RADIUS are metres from the tile centre. Without --view, two overviews are made.
"""
import argparse
import math

import bpy
from mathutils import Vector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("prefix")
    ap.add_argument("--view", nargs=5, type=float, action="append")
    ap.add_argument("--terrain", help="a terrain preview to show under the tile")
    ap.add_argument("--blend", help="also save a .blend file with packed textures")
    a = ap.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=a.tile)
    scene = bpy.context.scene
    objs = [o for o in scene.objects if o.type == "MESH"]
    if a.terrain:
        bpy.ops.import_scene.gltf(filepath=a.terrain)
    if a.blend:
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=a.blend, compress=True)
    heights = sorted((o.matrix_world @ v.co).z for o in objs for v in o.data.vertices)
    w = scene.world = bpy.data.worlds.new("sky")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.76, 0.95, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = 2.9, 0.03
    sun.rotation_euler = (math.radians(50), 0, math.radians(-38))
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    cam.data.lens, cam.data.clip_end = 40, 5000
    for o in (sun, cam):
        scene.collection.objects.link(o)
    scene.camera = cam
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces = 8, True, 2
    scene.render.resolution_x, scene.render.resolution_y = 1200, 750
    scene.view_settings.view_transform = "Standard"
    z = heights[len(heights) // 3]
    for i, (azimuth, elevation, x, y, r) in enumerate(a.view or [(200, 40, 0, 0, 95), (20, 40, 0, 0, 95)]):
        az, el = math.radians(azimuth), math.radians(elevation)
        d = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
        cam.location = Vector((x, y, z)) + d * r * 2.4
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = f"{a.prefix}_{i + 1}.png"
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
