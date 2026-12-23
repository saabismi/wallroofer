#!/usr/bin/env python3
"""Pictures of finished road tiles, made with Blender's Python module (pip install bpy).

Usage: python render_tile.py TILES_FOLDER 4_5 OUTPUT_PREFIX [--view AZIMUTH ELEVATION X Y DISTANCE] ... [--with BUILDINGS.gltf] [--grass GRASS.png]

X and Y are metres from the tile centre, DISTANCE is from the camera to that point.
"""
import argparse
import math
from pathlib import Path

import bpy
from mathutils import Vector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("tile")
    ap.add_argument("prefix")
    ap.add_argument("--view", nargs=5, type=float, action="append")
    ap.add_argument("--with", dest="extra", action="append", default=[])
    ap.add_argument("--grass")
    a = ap.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    i, j = a.tile.split("_")
    for f in sorted(a.folder.glob(f"t{int(i):02d}_{int(j):02d}_*.gltf")):
        bpy.ops.import_scene.gltf(filepath=str(f))
    for f in a.extra:
        bpy.ops.import_scene.gltf(filepath=f)
    scene = bpy.context.scene
    land = next(o for o in scene.objects if "_terrain" in o.name)
    if a.grass:
        m = bpy.data.materials.new("grass")
        m.use_nodes = True
        t = m.node_tree
        image, place, scale = (t.nodes.new(k) for k in ("ShaderNodeTexImage", "ShaderNodeTexCoord", "ShaderNodeMapping"))
        image.image = bpy.data.images.load(str(Path(a.grass).resolve()))
        scale.inputs["Scale"].default_value = (1 / 3,) * 3
        t.links.new(place.outputs["Object"], scale.inputs["Vector"])
        t.links.new(scale.outputs["Vector"], image.inputs["Vector"])
        t.links.new(image.outputs["Color"], t.nodes["Principled BSDF"].inputs["Base Color"])
        t.nodes["Principled BSDF"].inputs["Roughness"].default_value = 1
        land.data.materials[0] = m
    w = scene.world = bpy.data.worlds.new("sky")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.76, 0.95, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle, sun.rotation_euler = 2.9, 0.03, (math.radians(48), 0, math.radians(-38))
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    cam.data.lens, cam.data.clip_end = 32, 5000
    for o in (sun, cam):
        scene.collection.objects.link(o)
    scene.camera = cam
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces = 8, True, 2
    scene.render.resolution_x, scene.render.resolution_y = 1200, 750
    scene.render.image_settings.file_format, scene.render.image_settings.quality = "JPEG", 88
    scene.view_settings.view_transform = "Standard"
    points = [land.matrix_world @ v.co for v in land.data.vertices]
    for n, (azimuth, elevation, x, y, r) in enumerate(a.view or [(200, 45, 0, 0, 190)]):
        z = min(points, key=lambda p: (p.x - x)**2 + (p.y - y)**2).z
        az, el = math.radians(azimuth), math.radians(elevation)
        d = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
        cam.location = Vector((x, y, z + 1)) + d * r
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = f"{a.prefix}_{n + 1}.jpg"
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
