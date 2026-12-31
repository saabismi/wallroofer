"""Run with: python -m pytest wallroofer/tests"""
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import laspy
import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from wallroofer import cli, domes, doors, extras, geometry, gltf, roofs, scans, site

SLOPE = math.tan(math.radians(20))


def cloud(shape, height, density=0.6, noise=0.05, seed=1):
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = shape.bounds
    xy = rng.uniform((x0, y0), (x1, y1), (int((x1 - x0) * (y1 - y0) * density), 2))
    xy = xy[[shape.contains(Point(p)) for p in xy]]
    return np.column_stack((xy, height(*xy.T) + rng.normal(0, noise, len(xy))))


HOUSE = box(0, 0, 16, 10)
RIDGE = {
    "flat": lambda x, y: 6 + 0 * x,
    "shed": lambda x, y: 5 + SLOPE * y,
    "gable": lambda x, y: 8 - SLOPE * abs(y - 5),
    "hip": lambda x, y: 8 - SLOPE * np.maximum(abs(y - 5), abs(x - 8) - 3),
}


@pytest.mark.parametrize("kind", RIDGE)
def test_simple_roof_from_sparse_points(kind):
    cells = roofs.fit(HOUSE, cloud(HOUSE, RIDGE[kind]))
    assert [c.roof.kind for c in cells] == [kind]
    x, y = np.array([2.0, 8, 14]), np.array([2.0, 5, 8])
    assert np.allclose(cells[0].roof.z(x, y), RIDGE[kind](x, y), atol=0.15)


def test_tree_points_do_not_change_the_roof():
    points = cloud(HOUSE, RIDGE["gable"])
    points[:12, 2] += np.linspace(1, 6, 12)
    cells = roofs.fit(HOUSE, points)
    assert [c.roof.kind for c in cells] == ["gable"]
    assert cells[0].roof.a == pytest.approx(8, abs=0.15)


def test_two_heights_give_two_parts():
    shape = Polygon([(0, 0), (30, 0), (30, 12), (15, 12), (15, 20), (0, 20)])
    cells = roofs.fit(shape, cloud(shape, lambda x, y: np.where(x < 15, 9.0, 5.0)))
    assert sorted(round(c.roof.a) for c in cells) == [5, 9]
    assert sum(c.polygon.area for c in cells) == pytest.approx(shape.area)


def test_too_few_points():
    assert roofs.fit(HOUSE, np.zeros((3, 3))) == []


@pytest.fixture
def area(tmp_path):
    """Two houses, one of them without points, on ground at 10 m."""
    shapes = [HOUSE, box(40, 0, 46, 6)]
    building = cloud(HOUSE, lambda x, y: 10 + RIDGE["gable"](x, y))
    ground = cloud(box(-20, -20, 70, 40), lambda x, y: 10 + 0 * x, noise=0)
    las = laspy.create(point_format=1, file_version="1.2")
    las.header.scales = [0.01] * 3
    las.x, las.y, las.z = np.vstack((building, ground)).T
    las.classification = np.r_[np.full(len(building), 6), np.full(len(ground), 2)].astype(np.uint8)
    las.write(tmp_path / "points.las")
    gpd.GeoDataFrame(dict(name=["a", "b"], LUOKKA=[42211.0, 42261.0]), geometry=shapes, crs=3067).to_file(tmp_path / "plan.gpkg")
    return tmp_path


def run(area, *extra):
    cli.run(cli.settings([str(area / "points.las"), str(area / "plan.gpkg"), str(area / "out"), "-j", "1",
                          "--id-attribute", "name", "--use-source", str(area / "plan.gpkg"), *extra]))
    return {b["id"]: b for b in json.loads((area / "out/report.json").read_text(encoding="utf-8"))}


def test_command_writes_a_tile(area):
    report = run(area)
    assert report["a"]["roof_source"] == "point cloud"
    assert report["b"]["roof_source"] == "assumed from the style"
    manifest = json.loads((area / "out/tiles/manifest.json").read_text(encoding="utf-8"))
    (tile,) = manifest["tiles"].values()
    doc = json.loads((area / "out/tiles" / tile["files"]["buildings"]).read_text(encoding="utf-8"))
    assert doc["nodes"][0]["name"].endswith("-col")
    assert all((area / "out/tiles" / i["uri"]).exists() for i in doc["images"])
    top = max(a["max"][1] for a in doc["accessors"] if "max" in a)
    assert 17.8 < top < 20                                  # ridge at 18 m, plus a chimney


def test_door_on_the_low_side_of_a_slope_is_at_the_ground(area):
    las = laspy.read(area / "points.las")
    x, y, z = (np.array(a) for a in (las.x, las.y, las.z))
    low = (np.asarray(las.classification) == 2) & (y < 3)
    las.z = np.where(low, 7.0, z)                           # 3 m lower in front of the house
    las.write(area / "points.las")
    assert entrance(area, (-15, 12131))["bearing"] == 180
    report = {b["id"]: b for b in json.loads((area / "out/report.json").read_text(encoding="utf-8"))}["a"]
    (door,) = [f for p in report["parts"] for f in p["features"] if f["kind"] == "door"]
    assert 7.0 < report["ground"] + door["z0"] < 7.6


def test_hand_edits_survive_a_new_run(area):
    run(area)
    file = area / "out/buildings/a.json"
    spec = json.loads(file.read_text(encoding="utf-8"))
    spec.update(style="13_omakotitalo_1930", overrides={"parts.0.wall": "brick_red"})
    file.write_text(json.dumps(spec), encoding="utf-8")
    assert run(area)["a"]["style"] == "13_omakotitalo_1930"
    assert json.loads(file.read_text(encoding="utf-8"))["overrides"] == {"parts.0.wall": "brick_red"}


GCPS = {"west": (0, 0, 0.5), "east": (12, 0, 0.5), "north": (0, 10, 6)}     # in the model: x, y, up


def own_model(area, turn=30.0, at=(38, -3), h=10.5, empties=True, eaves=0, **changes):
    """A box of 12 x 10 x 6 m with its bottom at 0.5 m as .glb, and the .csv with its control points on the map."""
    corners = np.array([[x, z, -y] for z, e in ((0.5, 0), (6, eaves)) for x in (-e, 12 + e) for y in (-e, 10 + e)], "<f4")
    corners = corners[[0, 4, 1, 5, 2, 6, 3, 7]]
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 7, 5], [4, 6, 7], [0, 5, 1], [0, 4, 5], [2, 3, 7], [2, 7, 6], [1, 5, 7], [1, 7, 3]], "<u2")
    raw = corners.tobytes() + faces.tobytes()
    nodes = [dict(mesh=0)] + [dict(name=k, translation=[x, z, -y]) for k, (x, y, z) in GCPS.items() if empties]
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes,
               meshes=[dict(primitives=[dict(attributes=dict(POSITION=0), indices=1)])], buffers=[dict(byteLength=len(raw))],
               bufferViews=[dict(buffer=0, byteLength=96), dict(buffer=0, byteOffset=96, byteLength=faces.nbytes)],
               accessors=[dict(bufferView=0, componentType=5126, count=8, type="VEC3", min=[0, 0.5, -10], max=[12, 6, 0]),
                          dict(bufferView=1, componentType=5123, count=faces.size, type="SCALAR")])
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    raw += bytes(-len(raw) % 4)
    (area / "Own hall.glb").write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(text) + len(raw)) + struct.pack("<I4s", len(text), b"JSON")
                                        + text + struct.pack("<I4s", len(raw), b"BIN\0") + raw)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    rows = {k: [at[0] + c * x - s * y, at[1] + s * x + c * y, h - 0.5 + z, x, y, z] for k, (x, y, z) in GCPS.items()}
    rows.update(changes)
    names = "id;E;N;H" + ("" if empties else ";x;y;z")
    lines = [";".join([k] + ["" if v is None else f"{v:.4f}".replace(".", ",") for v in r[:3 if empties else 6]]) for k, r in rows.items()]
    (area / "gcp.csv").write_text("\n".join([names, *lines]), encoding="utf-8")
    return "--own-model", str(area / "Own hall.glb"), str(area / "gcp.csv"), "--origin", "0", "0"


@pytest.mark.parametrize("empties", [True, False])
def test_own_model_is_placed_with_control_points(area, empties):
    report = run(area, *own_model(area, h=10.2, empties=empties))
    assert report["b"]["scan"] == "Own_hall" and "scan" not in report["a"]
    entry = json.loads((area / "out/tiles/models.json").read_text(encoding="utf-8"))["models"]["Own_hall"]
    assert entry["true"]["yaw_deg"] == pytest.approx(30, abs=0.01)
    assert entry["true"]["origin"] == pytest.approx([38, -3, 9.7], abs=0.001)
    assert entry["fit"]["dh_seam"] == pytest.approx(-0.2, abs=0.01)     # its bottom at 10.2 m comes down to the ground at 10 m
    assert entry["quality"]["rms_xy"] < 0.001
    assert (area / "out/tiles/models" / entry["file"]).read_bytes() == (area / "Own hall.glb").read_bytes()
    assert scans.Scan("x", entry).shape.area == pytest.approx(120, rel=0.25)
    assert manifest_of(area)["swaps"]["Own_hall"]["buildings"]["file"] == "swap_Own_hall_buildings.gltf"


def test_point_without_height_uses_the_ground(area):
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    low = {"west": [38, -3, None], "east": [38 + 12 * c, -3 + 12 * s, None], "north": [38 - 10 * s, -3 + 10 * c, 15.5]}
    run(area, *own_model(area, **low))
    entry = json.loads((area / "out/tiles/models.json").read_text(encoding="utf-8"))["models"]["Own_hall"]
    assert [p["h_source"] for p in entry["points"]] == ["dem", "dem", "given"]


def test_height_far_from_the_ground_is_not_fitted(area, caplog):
    run(area, *own_model(area, h=13))
    entry = json.loads((area / "out/tiles/models.json").read_text(encoding="utf-8"))["models"]["Own_hall"]
    assert entry["fit"]["dh_seam"] == 0 and "from the ground" in caplog.text


def test_eaves_do_not_disturb_the_terrain_fit(area):
    run(area, *own_model(area, h=10.2, eaves=0.9))
    entry = json.loads((area / "out/tiles/models.json").read_text(encoding="utf-8"))["models"]["Own_hall"]
    assert -0.21 < entry["fit"]["dh_seam"] < -0.1


def test_wrong_control_points_are_reported(area, caplog):
    run(area, *own_model(area, north=[34, 5.66, 15.5]))
    assert "check this point" in caplog.text
    options = own_model(area, extra=[1, 1, 1])
    with pytest.raises(SystemExit, match="empty called extra"):
        run(area, *options)
    (area / "gcp.csv").write_text("id,E,N\nwest,38,-3\neast,48,3\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="at least 3"):
        run(area, *options)


def test_hand_made_nudge_is_kept_and_a_removed_model_goes_away(area):
    options = own_model(area)
    run(area, *options)
    file = area / "out/tiles/models.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    data["models"]["Own_hall"]["nudge"] = [0.1, 0, 0]
    file.write_text(json.dumps(data), encoding="utf-8")
    run(area, *options)
    assert json.loads(file.read_text(encoding="utf-8"))["models"]["Own_hall"]["nudge"] == [0.1, 0, 0]
    assert "scan" not in run(area, *options[3:])["b"]
    assert not json.loads(file.read_text(encoding="utf-8"))["models"] and not manifest_of(area)["swaps"]


def entrance(area, *roads):
    lines = [LineString([(-60, y), (90, y)]) for y, _ in roads]
    gpd.GeoDataFrame(dict(LUOKKA=[float(c) for _, c in roads]), geometry=lines, crs=3067).to_file(area / "roads.gpkg")
    return run(area, "--road-source", str(area / "roads.gpkg"))["a"]["entrance"]


def test_entrance_faces_the_nearest_road_but_not_a_highway(area):
    assert entrance(area, (-15, 12131), (50, 12131))["bearing"] == 180
    assert entrance(area, (-15, 12112), (50, 12131))["bearing"] == 0
    assert entrance(area, (-15, 12112))["bearing"] == 0


def test_small_road_before_a_highway_gets_the_entrance(area):
    found = entrance(area, (-30, 12112), (-15, 12131), (60, 12131))
    assert found["bearing"] == 180 and not found["faces_highway"]


def test_short_wall_gets_the_entrance_between_two_highways(area):
    found = entrance(area, (-15, 12112), (24, 12112))
    assert found["bearing"] in (90, 270) and not found["faces_highway"]


def with_wing(length, at, wide=6, deep=4):
    return Polygon([(0, 0), (length, 0), (length, 11), (at + wide, 11), (at + wide, 11 + deep), (at, 11 + deep), (at, 11), (0, 11)])


@pytest.mark.parametrize("shape, wing", [
    (with_wing(36, 14), True),
    (with_wing(16, 5), False),                              # not a long building
    (with_wing(29, 12).union(box(8, -12, 25, 0)), False),   # long only along one edge
    (with_wing(36, 30), False),                             # an L shape, not a wing on the side
    (with_wing(36, 14, deep=1), False),                     # hardly stands out
    (with_wing(36, 8, wide=20), False),                     # too wide for an entrance wing
])
def test_long_building_has_its_entrance_in_the_wing(shape, wing):
    road = LineString([(-50, -10), (90, -10)])              # on the other side
    turned = lambda g: affinity.rotate(g, 33, origin=(0, 0))
    front = site.front_wall(turned(shape), [], turned(road))
    assert front["wing"] == wing
    assert wing == (front["L"] == pytest.approx(6))


def test_wing_beside_a_highway_is_not_used():
    front = site.front_wall(with_wing(36, 14), [], None, LineString([(-50, 30), (90, 30)]))
    assert site.outward(front) == pytest.approx([0, -1])


def test_wing_has_only_a_door_in_the_middle(area):
    gpd.GeoDataFrame(dict(name=["a"], LUOKKA=[42261.0]), geometry=[with_wing(36, 14, wide=9)], crs=3067).to_file(area / "plan.gpkg")
    report = run(area)["a"]
    assert report["entrance"]["in_wing"]
    found = [f for p in report["parts"] for f in p["features"] if "z0" in f]
    (door,) = [f for f in found if f["kind"] == "door"]
    assert (door["s0"] + door["s1"]) / 2 == pytest.approx(4.5, abs=0.02)
    beside = [f for f in found if f["side"] == door["side"] and f is not door and f["z0"] < door["z1"]]
    assert not beside


def slope(area, drop):
    """Rewrite the test area with ground that lies lower by drop south of the houses."""
    las = laspy.read(area / "points.las")
    y, z = np.array(las.y), np.array(las.z)
    las.z = np.where((np.asarray(las.classification) == 2) & (y < 5), 10.0 - drop, z)
    las.write(area / "points.las")


def openings(report, kind):
    return [f for p in report["parts"] for f in p["features"] if f["kind"] == kind]


def test_tall_plinth_becomes_a_storey_with_windows(area):
    before = openings(run(area)["a"], "window")
    slope(area, 4)
    after = run(area)["a"]
    extra = [f for f in openings(after, "window") if f["z0"] < 0]
    assert not [f for f in before if f["z0"] < 0] and extra
    assert all(f["z0"] > -4 for f in extra)                 # above the ground


def test_medium_plinth_gets_basement_windows(area):
    slope(area, 2)
    low = openings(run(area)["a"], "basement_window")
    assert low and all(-2 < f["z0"] < f["z1"] < 0.6 for f in low)


def test_red_planks_have_white_frames(area):
    def textures(wall, **extra):
        run(area)
        file = area / "out/buildings/a.json"
        spec = json.loads(file.read_text(encoding="utf-8"))
        spec.update(style="02_omakotitalo_1970", overrides={"parts.0.wall": wall, **extra})
        file.write_text(json.dumps(spec), encoding="utf-8")
        run(area)
        (doc,) = (area / "out/tiles").glob("*_buildings.gltf")
        return {m["name"] for m in json.loads(doc.read_text(encoding="utf-8"))["materials"]}
    white, brown = {"window_vent_white", "door_white_planks"}, {"window_vent_brown", "door_oak_planks"}
    assert white <= textures("planks_vertical_red") and not brown & textures("planks_vertical_red")
    assert brown <= textures("planks_vertical_red", **{"parts.0.frames_by_wall": False})
    assert brown <= textures("brick_white")


def edit(area, building, **changes):
    run(area)
    file = area / f"out/buildings/{building}.json"
    spec = json.loads(file.read_text(encoding="utf-8"))
    spec.update(changes)
    file.write_text(json.dumps(spec), encoding="utf-8")
    return run(area)[building]


def test_hip_roof_by_hand_is_a_pyramid_at_the_measured_height(area):
    hip = {"parts.0.roof.type": "hip", "parts.0.roof.pitch": 20}
    (small,) = edit(area, "b", overrides=hip)["parts"]      # 6 x 6 m, no points
    assert small["roof"] == "hip" and small["pitch"] == 20
    x, y, half = 43, 3, 3
    roof = site.default_roof(box(40, 0, 46, 6), dict(roof=dict(type="hip", pitch=20, thickness=0.2), plinth=0, storeys=1,
                                                     storey_h=3), (0, 1))
    assert roof.half == pytest.approx(0) and roof.z(x, y) == pytest.approx(roof.a)
    assert roof.z(x + half, y) == pytest.approx(3.2) == roof.z(x, y - half)
    (house,) = edit(area, "a", overrides=hip)["parts"]
    assert house["roof"] == "hip" and 6 < house["top"] < 9  # the measured ridge is at 8 m


def test_no_window_close_above_a_door(area):
    las = laspy.read(area / "points.las")
    x, y, z = (np.array(a) for a in (las.x, las.y, las.z))
    las.z = np.where((np.asarray(las.classification) == 2) & (y < 3), 8.5, z)
    las.write(area / "points.las")
    entrance(area, (-15, 12131))
    house = edit(area, "a", style="06_elementtitalo")
    spots = openings(house, "door"), openings(house, "window")
    assert spots[0]
    for d in spots[0]:
        for w in spots[1]:
            over = w["side"] == d["side"] and w["s0"] < d["s1"] and w["s1"] > d["s0"] and w["z0"] > d["z0"]
            assert not over or w["z0"] - d["z1"] >= 0.25


@pytest.mark.parametrize("room", [5.0, 7.7, 8.4, 9.2, 10.3, 13.0, 20.9])
def test_no_bare_strip_above_the_top_storey(room):
    n, each = site.storeys(dict(plinth=0.4, storey_h=2.8), 0.4 + room, None)
    assert n * each == pytest.approx(room) and 2.35 < each < 3.8


def test_outline_and_extras_by_hand(area):
    things = [dict(kind="chimney", at=[60, 5], rings=[[0, 1, "brick_red"], [30, 1, "brick_red"]]),
              dict(kind="block", corners=[[0, -4], [4, -4], [4, -2], [0, -2]], bottom=0, top=[1, 1, 3, 3], material="copper_dark"),
              {"kind": "pipe", "from": [0, 9, 3], "to": [9, 9, 3], "radius": 0.5, "material": "steel_blue_grey"},
              {"kind": "panel", "panes": [1.3, 1.0], "from": [1, 0], "to": [5, 0], "bottom": 1, "top": 2, "material": "glass_grid"}]
    b = edit(area, "b", outline=[[40, 0], [48, 0], [48, 6], [40, 6]], extras=things)
    assert b["area"] == 48 and b["extras"] == ["chimney", "block", "pipe", "panel"]
    (doc,) = (area / "out/tiles").glob("*_buildings.gltf")
    top = max(a["max"][1] for a in json.loads(doc.read_text(encoding="utf-8"))["accessors"] if "max" in a)
    assert top == pytest.approx(40, abs=0.2)                # 30 m above ground at 10 m
    b = edit(area, "b", extras=[dict(things[1], material="gold")])
    assert "no texture called gold" in b["failed"]          # left out; the other building is still made
    layer = gpd.read_file(area / "out/report.gpkg", layer="buildings").set_index("id")
    assert layer.status.to_dict() == {"a": "ok", "b": "not built"}


def test_steep_shed_roof_on_a_small_building_is_replaced(area):
    las = laspy.read(area / "points.las")
    shed = cloud(box(40, 0, 46, 6), lambda x, y: 11 + 0.8 * y)
    new = laspy.create(point_format=1, file_version="1.2")
    new.header.scales = [0.01] * 3
    new.x, new.y, new.z = (np.r_[np.array(getattr(las, a)), shed[:, i]] for i, a in enumerate("xyz"))
    new.classification = np.r_[np.array(las.classification), np.full(len(shed), 6)].astype(np.uint8)
    new.write(area / "points.las")
    (part,) = run(area)["b"]["parts"]
    assert part["roof"] == "shed" and part["pitch"] < 10 and 2 < part["eave"] < 3.4


def test_other_windows_on_the_other_sides(area):
    house = edit(area, "a", style="14_paivakoti", overrides={"parts.0.roof.type": "flat"})
    names = {f["side"]: set() for f in openings(house, "window")}
    for f in openings(house, "window"):
        names[f["side"]].add(round(f["s1"] - f["s0"], 1))
    assert {3.0} in names.values() and any(v <= {1.4, 2.1} for v in names.values())


def test_report_layers_for_qgis(area):
    edit(area, "a", overrides={"parts.0.wall": "brick_red"})
    path = area / "out/report.gpkg"
    layer = gpd.read_file(path, layer="buildings").set_index("id")
    assert layer.status.to_dict() == {"a": "ok", "b": "roof assumed"} and layer.crs.to_epsg() == 3067
    assert layer.edited.to_dict() == {"a": "yes", "b": ""}
    assert layer.geometry["a"].equals(HOUSE) and "roof shape" in layer.assumed["b"]
    parts = gpd.read_file(path, layer="roof_parts")
    assert parts[parts.building == "a"].union_all().symmetric_difference(HOUSE).area < 0.1
    looks = gpd.read_file(path, layer="layer_styles")
    assert set(looks.f_table_name) == {"buildings", "roof_parts"} and looks.useAsDefault.all()


def test_terrain_preview_is_not_in_the_manifest(area):
    run(area, "--terrain")
    (file,) = (area / "out/tiles").glob("*_terrain_preview.gltf")
    doc = json.loads(file.read_text(encoding="utf-8"))
    heights = [a for a in doc["accessors"] if "max" in a][0]
    assert heights["min"][1] == pytest.approx(10, abs=0.01)
    assert "terrain" not in (area / "out/tiles/manifest.json").read_text(encoding="utf-8")


def test_parapet_stands_out_beside_a_touching_building():
    """Flush with its own wall, it would flicker in the viewer where the neighbour is lower."""
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    spec = dict(id="a", style="08_kampus")
    mesh, _ = site.build(HOUSE, roofs.fit(HOUSE, cloud(HOUSE, RIDGE["flat"])), 0.0, 1.0, lambda x, y: 0.0, "42221",
                         [box(16, -1, 30, 11)], None, None, spec, library, rules)
    points = np.array(mesh.v)
    rim = points[points[:, 2] > points[:, 2].max() - 0.01]
    assert rim[:, 0].max() == pytest.approx(16.04, abs=0.005)


def test_interrupted_write_keeps_the_old_files(tmp_path, monkeypatch):
    old = {tmp_path / "tile.bin": b"old", tmp_path / "tile.gltf": "old"}
    gltf.save(old)
    write = Path.write_bytes

    def stop(path, data):
        write(path, data[:1])
        if path.name.startswith("tile.gltf"):
            raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_bytes", stop)
    with pytest.raises(KeyboardInterrupt):
        gltf.save({p: "newer" for p in old})
    assert [p.read_text() for p in old] == ["old", "old"]


def test_roof_part_with_a_narrow_neck_becomes_two():
    neck = Polygon([(0, 0), (6, 0), (6, 4.9998), (16, 4.9998), (16, 0), (22, 0), (22, 10), (16, 10), (16, 5), (6, 5), (6, 10), (0, 10)])
    assert [round(p.area) for p in site.pieces(neck)] == [60, 60]
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    fitted = dict(points=30, median_error=0.05, within_30cm=1.0)
    cells = [roofs.Cell(neck, np.arange(30), roofs.Roof("flat", 6.0), 0.0, 6.0, fitted)]
    _, facts = site.build(box(0, 0, 22, 10), cells, 0.0, 1.0, lambda x, y: 0.0, "42221", [], None, None,
                          dict(id="a", style=None), library, rules)
    assert len(facts["parts"]) == 2


def test_narrow_wall_pieces_share_an_eave_or_get_no_overhang():
    # an end wall 0.3 m thick runs 1.2 m past the front, in line with a bay 3 m away
    bay = Polygon([(0, 0), (0.3, 0), (0.3, 1.2), (3.3, 1.2), (3.3, 0), (8, 0), (8, 1.2), (12, 1.2), (12, 10), (0, 10)])
    roof = site.roof_outline(bay, 0.6)
    assert roof.bounds == pytest.approx((-0.6, -0.6, 12.6, 10.6))
    assert roof.contains(box(0, -0.5, 8.5, 5))              # straight from the wall to the bay
    # the same wall with nothing in line with its end: only its own width is covered
    alone = Polygon([(0, 0), (0.3, 0), (0.3, 1.2), (12, 1.2), (12, 10), (0, 10)])
    roof = site.roof_outline(alone, 0.6)
    assert roof.intersection(box(-1, -1, 13, 0.55)).area == pytest.approx(0.3 * 0.55, abs=0.01)
    plain = box(0, 0, 12, 10)
    assert site.roof_outline(plain, 0.6).equals(plain.buffer(0.6, join_style="mitre"))


def test_needle_along_a_wall_is_left_out():
    needle = Polygon([(0, 0), (6, 0), (6, 6), (0, 6), (0, 9), (-0.001, 9), (-0.001, 0)])
    (part,) = site.pieces(needle)
    assert part.bounds == pytest.approx((0, 0, 6, 6), abs=0.003)


def scan(area, *corners, name="scan"):
    """A models.json with one scan that covers a rectangle in map coordinates."""
    x0, y0, x1, y1 = corners
    rows = [[j, [[0, int(2 * (x1 - x0))]]] for j in range(int(2 * (y1 - y0)))]
    entry = dict(file="scan.glb", footprint=dict(cell=0.5, origin_e=x0, origin_n=y0, rows=rows))
    data = dict(version=1, crs=dict(epsg=3067, origin_e=0.0, origin_n=0.0), models={name: entry})
    (area / "models.json").write_text(json.dumps(data), encoding="utf-8")
    return "--scans", str(area / "models.json"), "--origin", "0", "0", "--tile-size", "30"


def manifest_of(area):
    return json.loads((area / "out/tiles/manifest.json").read_text(encoding="utf-8"))


def test_building_under_a_scan_goes_to_its_own_file(area):
    report = run(area, *scan(area, 30, -10, 60, 20))        # over building b only
    assert report["b"]["scan"] == "scan" and "scan" not in report["a"]
    manifest = manifest_of(area)
    assert set(manifest["tiles"]) == {"0_0"}
    swap = manifest["swaps"]["scan"]["buildings"]
    assert swap["pos"] == [45, 0, -5]
    doc = json.loads((area / "out/tiles" / swap["file"]).read_text(encoding="utf-8"))
    x = [v for a in doc["accessors"] if "max" in a for v in (a["min"][0], a["max"][0])]
    assert -6 < min(x) < -4.9 and 0.9 < max(x) < 2          # 40 to 46 m east, with overhangs
    assert doc["nodes"][0]["name"] == "swap_scan_buildings-col"
    report = run(area, *scan(area, 30, -10, 42, 20))        # a third of the building: it stays
    assert "scan" not in report["b"] and set(manifest_of(area)["tiles"]) == {"0_0", "3_0"} and not manifest_of(area)["swaps"]


def test_scans_need_the_same_projection(area):
    options = scan(area, 30, -10, 60, 20)
    data = json.loads((area / "models.json").read_text(encoding="utf-8"))
    data["crs"]["epsg"] = 3879
    (area / "models.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit, match="another epsg"):
        run(area, *options)


def test_one_tile_keeps_the_others_in_the_manifest(area):
    grid = "--origin", "0", "0", "--tile-size", "30"
    run(area, *grid)
    before = manifest_of(area)
    assert set(before["tiles"]) == {"0_0", "3_0"}
    low, high = np.split(np.array(before["tiles"]["0_0"]["bounds"]["buildings"]), 2)
    assert low[0] == pytest.approx(-15, abs=1) and high[0] == pytest.approx(1, abs=1) and 17.8 < high[1] < 20
    run(area, *grid, "--tile", "3_0")
    assert manifest_of(area) == before
    run(area, "--origin", "0", "0", "--tile-size", "50", "--tile", "0_0", "--area-file", str(area / "other.json"))
    assert set(manifest_of(area)["tiles"]) == {"0_0"}       # another grid: nothing to keep


KUISTI = box(11, 7.5, 15, 10)
FRONT_HOUSE = Polygon([(5, 0), (15, 0), (15, 10), (11, 10), (11, 7.5), (5, 7.5)])      # 10 x 7.5 m and the porch


def detached(ground=0.0, below=1.0, **extra):
    """A small house with a closed porch, the points of its steep roof split into two heights."""
    steep = math.tan(math.radians(48))
    body = box(5, 0, 15, 7.5)
    points = cloud(body, lambda x, y: 8.2 + 0.3 * (x > 10) - steep * abs(y - 3.75), density=1)
    halves = [c for s in (box(5, 0, 10, 7.5), box(10, 0, 15, 7.5))
              for c in roofs.fit(s, points[[s.contains(Point(p)) for p in points[:, :2]]])]
    halves[1].polygon = halves[1].polygon.union(KUISTI)
    halves[1].points[:, :2] += np.array((12.5, 3.75)) - halves[1].polygon.centroid.coords[0]
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    _, facts = site.build(FRONT_HOUSE, halves, ground, below, lambda x, y: ground, "42211", [], LineString([(-40, -9), (60, -9)]),
                          None, dict(id="a", style=None, **extra), library, rules)
    return facts


def test_detached_house_has_one_roof_and_its_door_in_the_porch():
    facts = detached()
    assert facts["style"] == "01_rintamamiestalo"
    main, porch = facts["parts"]
    assert main["roof"] == "gable" and 8.1 < main["top"] < 8.6 and main["area"] == pytest.approx(75, abs=0.5)
    assert porch["porch"] and porch["top"] < main["top"] - 2 and porch["shape"].equals(KUISTI)
    count = lambda part, kind: sum(f.get("count", 1) for f in part["features"] if f["kind"] == kind)
    assert count(porch, "door") == 1 and count(main, "door") == 0


def test_detached_house_has_one_storey_and_one_inside_the_roof():
    for ground in (0.0, 1.5):                               # also when the ground was measured on the uphill side
        main = detached(ground, 3.0)["parts"][0]
        assert main["storeys"] == 1 and main["eave"] >= 3.35
        levels = {round(f["z0"], 1) for f in main["features"] if f["kind"] == "window"}
        assert levels == {1.5, 4.3}
        assert sum(round(f["z0"], 1) == 4.3 for f in main["features"] if f["kind"] == "window") == 2     # one in each gable


def test_basement_doors_have_no_steps_and_line_up_with_the_low_windows(area):
    edit(area, "a", style="16_rivitalo_1950", overrides={
        "site.entrance": None, "site.back_doors.bays": [0, 2], "site.back_doors.basement": True, "parts.0.plinth": 0.75})
    slope(area, 1.5)
    gpd.GeoDataFrame(dict(LUOKKA=[12131.0]), geometry=[LineString([(-60, 40), (90, 40)])], crs=3067).to_file(area / "roads.gpkg")
    report = run(area, "--road-source", str(area / "roads.gpkg"))["a"]
    doors, low = openings(report, "door"), openings(report, "basement_window")
    assert len(doors) == 2 and len({d["side"] for d in doors}) == 1 and len({d["z0"] for d in doors}) == 1
    for d in doors:
        assert d["ground"] == d["z0"] and 8.5 <= report["ground"] + d["z0"] < 8.6
        assert d["s1"] - d["s0"] == pytest.approx(1.0) and d["z1"] == pytest.approx(low[0]["z1"], abs=0.01)


def garage(points, footprint=box(0, 0, 16, 6), ground=lambda x, y: 0.0):
    """A row of garages with a road on its south side."""
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    cells = roofs.fit(footprint, points)
    _, facts = site.build(footprint, cells, 0.0, 3.0, ground, "42261", [], LineString([(-40, -9), (60, -9)]), None,
                          dict(id="g", style="12_talousrakennus"), library, rules)
    return facts


def garage_doors(facts):
    return [f for p in facts["parts"] for f in p["features"] if f["kind"] == "door"]


def test_garage_doors_are_under_the_high_side_of_the_roof():
    place = box(0, 0, 16, 6)
    for slope, bearing in ((0.15, 0), (-0.15, 180)):        # the road is in the south both times
        facts = garage(cloud(place, lambda x, y: 3.2 + slope * (y - 3), density=1))
        assert facts["parts"][0]["roof"] == "shed" and facts["entrance"]["bearing"] == bearing
        assert len(garage_doors(facts)) >= 5
    few = garage(np.array([(x, y, 3.2 + 0.15 * (y - 3)) for x, y in ((1, 1), (4, 5), (7, 2), (9, 4), (12, 1), (15, 5), (6, 3))]))
    assert few["entrance"]["bearing"] == 0                  # too few points for the shape, enough for the direction
    assert garage(np.empty((0, 3)))["entrance"]["bearing"] == 180                                       # none: the road decides


def test_garage_floor_is_level_with_the_yard():
    facts = garage(cloud(box(0, 0, 16, 6), lambda x, y: 1.8 + 0.15 * (y - 3), density=1), ground=lambda x, y: -1.5 if y > 3 else 0.0)
    assert facts["ground"] == -1.5
    assert all(0 < d["z0"] < 0.1 and d["ground"] == 0 for d in garage_doors(facts))


def test_large_building_gets_as_many_roof_parts_as_it_needs():
    whole = box(0, 0, 130, 40)
    high = lambda x: 5 + 2.5 * (np.floor(np.asarray(x) / 10) % 3)       # thirteen steps
    cells = roofs.fit(whole, cloud(whole, lambda x, y: high(x), density=0.5))
    assert 12 <= len(cells) <= 16
    for x in range(5, 130, 10):
        c = next(c for c in cells if c.polygon.contains(Point(x, 20.3)))
        assert float(c.roof.z(x, 20.3)) == pytest.approx(float(high(x)), abs=0.15)


def test_auditorium_takes_the_place_of_the_roof_there(area):
    hall = dict(kind="auditorium", at=[15.0, -6.0], bottom=0, material="brick_red", trim="trim_dark", side_top=[[6, 5], [12, 13]],
                profile=[[6, 3, "metal_green"], [6, 4, "felt_black"], [9, 4, "metal_green"], [12, 12, ""]], **{"from": 60, "to": 120})
    before = run(area)["a"]["area"]
    edit(area, "a", extras=[hall])
    report = run(area)["a"]
    taken = extras.instead_of([hall])
    assert taken.area == pytest.approx(math.pi * 144 / 6, rel=0.01)
    assert report["extras"] == ["auditorium"] and report["edited"]
    assert before - report["area"] == pytest.approx(HOUSE.intersection(taken).area, abs=1.5)
    edit(area, "a", extras=[dict(hall, material="nothing")])
    assert "failed" in run(area)["a"]


def test_tall_building_with_a_large_low_hall_is_not_a_shop():
    whole = box(0, 0, 60, 30)
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    for tall, style in ((14.0, "08_kampus"), (4.5, "10_kauppa")):
        cells = roofs.fit(whole, cloud(whole, lambda x, y: np.where(np.asarray(x) < 35, 4.0, tall), density=0.5))
        _, facts = site.build(whole, cells, 0.0, 1.0, lambda x, y: 0.0, "42222", [], None, None, dict(id="g", style=None), library, rules)
        assert facts["style"] == style


def test_roof_parts_end_at_the_walls():
    whole = Polygon([(0, 0), (12, 0), (12, 14), (40, 14), (40, 18), (12, 18), (12, 32), (0, 32)])     # a corridor beside a hall
    cells = roofs.fit(whole, cloud(whole, lambda x, y: np.where(x < 12, 9 + 0.2 * x, 5.0)))
    corridor = box(12, 14, 40, 18)
    low = [c for c in cells if c.polygon.representative_point().within(corridor)]
    assert sum(c.polygon.intersection(corridor).area for c in low) == pytest.approx(corridor.area, abs=0.5)
    assert all(c.roof.z(x, 16) == pytest.approx(5, abs=0.15) for c in low for x in (13, 38))
    assert sum(c.polygon.area for c in cells) == pytest.approx(whole.area, abs=0.1)


def test_roofs_and_passages_by_hand(area):
    corners = lambda *b: [list(p) for p in box(*b).exterior.coords[:-1]]
    before = run(area)["a"]
    flat = [dict(outline=corners(0, 0, 6, 10), type="flat", height=7.5)]
    report = edit(area, "a", roofs=flat)
    assert report["edited"] and report["area"] == pytest.approx(before["area"], abs=0.1)
    (part,) = [p for p in report["parts"] if p["roof"] == "flat"]
    assert part["area"] == pytest.approx(60, abs=0.5) and part["eave"] == pytest.approx(7.5, abs=0.3)
    report = edit(area, "a", roofs=[], passages=[dict(outline=corners(6, -1, 10, 11), height=3.0)])
    assert "failed" not in report
    inside = [f for kind in ("door", "window") for f in openings(report, kind) if f["z0"] < 2.9 and f["s0"] < 9.9 and f["s1"] > 6.1]
    assert not [f for f in inside if f["side"] in ("front", "back")]


def test_a_road_through_a_building_gets_a_tunnel(area):
    lane, pillar = box(4, -1, 9, 11), shapely.Point(6.5, 5)
    rows = dict(kind=["passage", "pillar"], floor=[9.6, None], top=[9.8, None], clear=[3.0, None], name=["Road", None], radius=[None, 0.3])
    gpd.GeoDataFrame(rows, geometry=[lane, pillar], crs=3067).to_file(area / "passages.geojson", driver="GeoJSON")
    report = run(area, "--passage-source", str(area / "passages.geojson"))
    a, b = report["a"], report["b"]
    assert a["passages"] == [dict(name="Road", clear=3.0, wanted=3.0)] and "passages" not in b
    inside = [f for kind in ("door", "window") for f in openings(a, kind) if f["z0"] < 2.7 and f["s0"] < 8.9 and f["s1"] > 4.1]
    assert not [f for f in inside if f["side"] in ("front", "back")]


def test_a_tunnel_stays_under_the_roof():
    item = dict(area=box(10, -1, 18, 12), floor=0.0, clear=4.5, name="", pillars=[dict(at=[14, 5], radius=0.35)])
    mesh, report = building(height=9.0, given=dict(passages=[item]))
    pillar = [mesh.v[i] for f, m in zip(mesh.f, mesh.m) if m == "concrete_smooth" for i in f if math.dist(mesh.v[i][:2], (14, 5)) < 0.4]
    assert max(q[2] for q in pillar) == pytest.approx(4.5)
    front = [f for f, m in zip(mesh.f, mesh.m) if all(abs(mesh.v[i][1]) < 0.01 and 10.1 < mesh.v[i][0] < 17.9 for i in f)]
    assert min(mesh.v[i][2] for f in front for i in f) >= 4.49       # nothing in the opening
    beside = dict(item, area=item["area"].union(box(9, -3, 40, 0)))  # it goes on along the wall
    mesh, _ = building(height=9.0, given=dict(passages=[beside]))
    assert min(mesh.v[i][2] for f in mesh.f if all(abs(mesh.v[i][1]) < 0.01 and mesh.v[i][0] > 18.1 for i in f) for i in f) < 0
    assert building(height=4.0, given=dict(passages=[item]))[1]["passages"][0]["clear"] == pytest.approx(3.6)
    low = building(height=2.6, given=dict(passages=[item]), style="12_talousrakennus")[1]
    assert low["passages"][0]["clear"] == 0


def test_large_round_building_without_points_is_a_water_tower():
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    ring = lambda r: Polygon([(r * math.cos(a), r * math.sin(a)) for a in np.arange(12) * math.pi / 6])
    make = lambda shape, cells=(), **o: site.build(shape, list(cells), 5.0, 1.0, lambda x, y: 5.0, "", [], None, None,
                                                   dict(id="w", style=None, overrides=o), library, rules)
    mesh, facts = make(ring(18))
    assert facts["style"] == "17_vesitorni" and facts["parts"][0]["eave"] == 42
    assert len(openings(facts, "door")) == 1 and len({w["side"] for w in openings(facts, "window")}) == 12
    heights = np.array(mesh.v)[:, 2]
    assert heights.min() == pytest.approx(4) and heights.max() == pytest.approx(5 + 46)       # 1 m below the ground to the top
    _, facts = make(ring(18), **{"parts.0.water_tower.tank_top": 38, "parts.0.water_tower.stairs": None})
    assert facts["parts"][0]["eave"] == 38
    assert make(ring(5))[1]["style"] != "17_vesitorni"                                   # a small tank
    assert make(ring(18), roofs.fit(ring(18), cloud(ring(18), RIDGE["flat"])))[1]["style"] != "17_vesitorni"


def test_parking_garage_opens_where_the_ground_is_lower():
    library = geometry.Library(Path(cli.__file__).parent / "data")
    shape = box(0, 0, 27, 17)
    slope = lambda x, y: 5.0 if y > 2 else 2.5                  # level with the deck behind, a storey lower in front
    cells = roofs.fit(shape, cloud(shape, RIDGE["flat"]))
    deck = float(cells[0].roof.z(13, 8))
    mesh, facts = site.build(shape, cells, 5.0, 4.0, lambda x, y: slope(x, y) - 5.0 + deck, "", [], None, None,
                             dict(id="p", style="18_pysakointitalo", overrides={}), library, [dict(style="08_kampus", when={}, why="", confidence=0.5)])
    assert facts["style"] == "18_pysakointitalo" and facts["parts"][0]["eave"] == pytest.approx(deck - 5, abs=0.01)
    bays = openings(facts, "opening")
    assert len(bays) == 5 and len({f["side"] for f in bays}) == 1
    gate, = openings(facts, "door")
    assert gate["side"] != bays[0]["side"]
    assert np.array(mesh.v)[:, 2].max() == pytest.approx(deck + 1.0, abs=0.01)
    _, facts = site.build(shape, cells, deck - 3, 4.0, lambda x, y: deck - 3, "", [], None, None,
                          dict(id="p", style="18_pysakointitalo", overrides={}), library, [dict(style="08_kampus", when={}, why="", confidence=0.5)])
    assert not openings(facts, "door") and len({f["side"] for f in openings(facts, "opening")}) == 4      # nowhere level with the deck


def test_two_halves_of_a_gable_meet_at_the_ridge():
    whole = box(0, 0, 50, 14)
    for other in (0.44, 0.3):                               # the same slope on both sides, or a gentler one behind the ridge
        points = cloud(whole, lambda x, y: np.where(y < 7, 13 - 0.44 * (7 - y), 13 - other * (y - 7)), density=0.7)
        xy, z = points[:, :2], points[:, 2]
        halves = []
        for shape in (box(0, 0, 50, 7.8), box(0, 7.8, 50, 14)):                          # cut a little past the ridge
            index = np.flatnonzero(shapely.contains_xy(shape, *xy.T))
            cost, roof = roofs.fit_one(xy[index], z[index], shape, 1.0, only="shed")
            halves.append(roofs.Cell(shape, index, roof, cost))
        gap = lambda cells: abs(np.diff([float(min(cells, key=lambda c: c.polygon.distance(Point(25, y))).roof.z(25, y))
                                         for y in np.arange(5, 9, 0.02)])).max()
        cells = roofs.join_ridges(halves, xy, z, 1.0)
        assert gap(halves) > 0.3 and gap(cells) < 0.05
        assert len(cells) == (1 if other == 0.44 else 2) and sum(c.polygon.area for c in cells) == pytest.approx(700, abs=0.1)
        assert sorted(np.concatenate([c.index for c in cells])) == list(range(len(z)))


def test_real_step_between_two_roofs_stays_and_a_low_one_is_sheet_metal():
    whole = box(0, 0, 40, 14)
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    for step, brick in ((0.85, False), (2.5, True)):
        cells = roofs.fit(whole, cloud(whole, lambda x, y: np.where(y < 7, 10 + 0.3 * y, 12.1 - step - 0.3 * (y - 7)), density=1))
        assert len(cells) == 2
        mesh, _ = site.build(whole, cells, 0.0, 1.0, lambda x, y: 0.0, "42222", [], None, None, dict(id="g", style="08_kampus"), library, rules)
        inside = {m for f, m in zip(mesh.f, mesh.m) if all(5 < mesh.v[k][1] < 9 for k in f)}
        assert ("brick_red" in inside) == brick


def test_cutting_and_joining_never_lose_a_piece():
    yard = Polygon([(0, 0), (30, 0), (30, 20), (0, 20)], [[(10, 5), (20, 5), (20, 15), (10, 15)]])
    for x in (5, 10, 15, 20.0004):                          # also right along the walls of the courtyard
        assert sum(p.area for p in roofs.divide(yard, [LineString([(x, -99), (x, 99)])])) == pytest.approx(500, abs=0.01)
    a, b = box(0, 0, 5, 5), box(5, 0, 9, 5)
    assert roofs.complete([box(0, 0, 9, 5)], [a, b])
    assert not roofs.complete([Polygon()], [a]) and not roofs.complete([a, Polygon()], [a]) and not roofs.complete([a], [a, b])


def test_one_failing_roof_does_not_stop_the_others(area, monkeypatch):
    real = roofs.fit
    def broken(shape, points, *more):
        if shape.bounds[0] < 20:
            raise ValueError("no such roof")
        return real(shape, points, *more)
    monkeypatch.setattr(roofs, "fit", broken)
    report = run(area)
    assert "no such roof" in report["a"]["failed"] and "failed" not in report["b"]


def test_connected_buildings_share_their_wall():
    shapes = [box(0, 0, 40, 12), box(40, 0, 50, 12), box(50, 0, 60, 12), box(0, 20, 10, 30), box(60, 11.5, 70, 20)]
    links = site.connected(shapes)
    assert [sorted(k) for k in links] == [[1], [0, 2], [1], [], []]          # half a metre is not a shared wall
    walls, areas = ["brick_red", "brick_white", "panel_white", "render_white", "render_white"], [g.area for g in shapes]
    assert site.shared_walls(links, walls, areas, set()) == {1: ("brick_red", 0), 2: ("brick_red", 0)}
    assert site.shared_walls(links, walls, areas, {2}) == {0: ("panel_white", 2), 1: ("panel_white", 2)}
    assert site.shared_walls(links, walls, areas, {0, 1, 2}) == {}


def test_neighbour_in_another_tile_gives_the_same_wall(area):
    las = laspy.read(area / "points.las")
    las.x, las.y = np.array(las.x) + 100, np.array(las.y)
    las.write(area / "points.las")
    shapes = [box(100, 0, 148, 16), box(148, 0, 170, 10)]                   # a shop and its outbuilding, one tile each
    shapes.append(box(0, 0, 5, 5).buffer(0))                                # sets where the grid begins
    gpd.GeoDataFrame(dict(name=["a", "b", "c"], LUOKKA=[42221.0, 42261.0, 42261.0]), geometry=shapes, crs=3067).to_file(area / "plan.gpkg")
    (b,) = run(area, "--tile-size", "150", "--tile", "15_0").values()
    assert (b["id"], b["wall"], b["wall_from"]) == ("b", "render_white", "a")
    assert not (area / "out/buildings/a.json").exists()                     # only studied, not built
    spec = json.loads((area / "out/buildings/b.json").read_text(encoding="utf-8"))
    (area / "out/buildings/b.json").write_text(json.dumps(dict(spec, overrides={"parts.0.wall": "brick_red"})), encoding="utf-8")
    both = run(area)
    assert both["a"]["wall"] == both["b"]["wall"] == "brick_red"


def test_building_without_its_points(area):
    b = edit(area, "a", use_points=False)
    assert (b["points"], b["roof_source"], b["edited"]) == (0, "assumed from the style", True)


def test_year_of_a_building():
    for value in (19641231, 19641231.0, "19641231", "31.12.1964", "1964-12-31", "1964", 1964.0):
        assert doors.year_of(value) == 1964
    for value in (None, float("nan"), "", "19000101", 1900, "unknown"):
        assert doors.year_of(value) is None


def test_missing_year_comes_from_the_nearest_building():
    shapes = [box(0, 0, 10, 10), box(12, 0, 22, 10), box(300, 0, 310, 10)]
    assert doors.register(shapes, ["1955", None, None], ["0121", None, "1911"]) == [
        (1955, "register", "0121"), (1955, "nearest building", ""), (None, None, "1911")]


def test_doors_fit_the_period():
    library = geometry.Library(Path(cli.__file__).parent / "data")

    def door(style, year, purpose=""):
        spec = dict(id="x", style=style, overrides={})
        resolved = library.resolve(spec)
        return doors.furnish(resolved, spec, (year, "register", purpose), library.door_rules)["door"]

    assert door("07_kerrostalo_1990", 1955, "0121") == "oak_glass"
    assert door("06_elementtitalo", 1972) == "metal_brown"
    assert door("07_kerrostalo_1990", 1993, "0121") == "glass"
    assert door("08_kampus", 1973, "0840") == "metal_brown_double"
    assert door("04_rivitalo", 1964, "0112") == "oak_planks"
    assert door("01_rintamamiestalo", 1950, "0110") == "white_planks"
    assert door("12_talousrakennus", 1960, "1911") == "garage_planks"
    assert door("12_talousrakennus", 1995, "1911") == "garage"
    assert door("05_kerrostalo_1950", None) == "oak_glass"                      # the middle of the style's years
    for rule in library.door_rules["rules"]:
        assert {rule["door"], *rule["when"]["door"]} <= set(library.doors)
    for texture, *_ in library.windows.values():
        for colour in ("white", "brown", "dark", "red", "blue"):
            assert library.opening_texture(texture, dict(frames=colour)) in library.materials
    for texture, *_ in [*library.doors.values(), *library.windows.values()]:
        assert texture in library.materials and library.texture(texture).exists()


def test_register_frames_and_door_by_hand(area):
    plan = gpd.read_file(area / "plan.gpkg")
    plan["VALMISTUNUTYYYYMMDD"], plan["KAYTTOTARKOITUS_KOODI"] = ["19721231", None], ["0110", "1911"]
    plan.to_file(area / "plan.gpkg")
    report = run(area)
    assert (report["a"]["year"], report["a"]["year_from"], report["a"]["door"]) == (1972, "register", "oak_planks")
    assert (report["b"]["year"], report["b"]["year_from"]) == (1972, "nearest building")
    b = edit(area, "a", year=1950, overrides={"parts.0.frames": "red", "site.entrance.type": "metal_brown"})
    assert (b["year"], b["door"], b["edited"]) == (1950, "metal_brown", True)
    (gltf_file,) = (area / "out/tiles").glob("*_buildings.gltf")
    used = {m["name"] for m in json.loads(gltf_file.read_text(encoding="utf-8"))["materials"]}
    assert "door_metal_brown" in used and any(m.startswith("window_") and m.endswith("_red") for m in used)
    with pytest.raises(SystemExit, match="no attribute VUOSI"):
        run(area, "--year-attribute", "VUOSI")


def test_building_can_be_left_out(area):
    run(area)
    file = area / "out/buildings/b.json"
    file.write_text(json.dumps(dict(json.loads(file.read_text(encoding="utf-8")), leave_out=True)), encoding="utf-8")
    assert set(run(area)) == {"a"} and json.loads(file.read_text(encoding="utf-8"))["leave_out"]


def tall_with_low_wing(area):
    """A building of 20 x 12 m with a flat roof at 15 m, and a low wing in front of its long side."""
    whole = box(0, 0, 20, 12).union(box(5, -8, 15, 0))
    top = lambda x, y: np.where(np.asarray(y) > 0, 25.0, 14.0)
    points = np.vstack((cloud(whole, top), cloud(box(-20, -20, 70, 40), lambda x, y: 10 + 0 * x, noise=0)))
    las = laspy.create(point_format=1, file_version="1.2")
    las.header.scales = [0.01] * 3
    las.x, las.y, las.z = points.T
    las.classification = np.where(points[:, 2] > 12, 6, 2).astype(np.uint8)
    las.write(area / "points.las")
    gpd.GeoDataFrame(dict(name=["a"], LUOKKA=[42221.0]), geometry=[whole], crs=3067).to_file(area / "plan.gpkg")


def test_wall_above_a_low_wing_has_windows(area):
    tall_with_low_wing(area)
    b = run(area)["a"]
    tall = max(b["parts"], key=lambda p: p["top"])
    low = min(b["parts"], key=lambda p: p["top"])
    assert low["top"] < 5 and tall["top"] > 14
    longest = [f for f in tall["features"] if f["kind"] == "window"]
    walls = {f["side"] for f in longest}
    lowest = {w: min(f["z0"] for f in longest if f["side"] == w) for w in walls}
    assert any(z > low["top"] + 0.6 for z in lowest.values())                  # clear of the low roof and its parapet


def test_part_without_openings(area):
    tall_with_low_wing(area)
    before = run(area)["a"]
    wing = lambda b: min(b["parts"], key=lambda p: p["top"])["features"]
    assert any(f["kind"] in ("window", "door") for f in wing(before))
    b = edit(area, "a", areas=[dict(outline=[[5, -9], [15, -9], [15, 0], [5, 0]], wall="granite_black", openings=False)])
    assert not [f for f in wing(b) if f["kind"] not in ("drainpipe", "flashing")]
    assert any(f["kind"] == "door" for p in b["parts"] for f in p["features"])  # the entrance moved


def test_roof_does_not_shoot_up_beyond_its_points():
    whole = box(0, 0, 30, 10)
    corner = cloud(box(0, 0, 6, 10), lambda x, y: 4 + 0.45 * np.asarray(x))     # points only at one end
    for c in roofs.fit(whole, corner):
        assert c.roof.z(*np.asarray(c.polygon.exterior.coords).T).max() < corner[:, 2].max() + roofs.BEYOND + 0.01


def test_thin_strip_joins_the_roof_beside_it():
    points = cloud(box(0, 0, 40, 10), lambda x, y: np.where(np.asarray(x) < 20, 12.0, 8.0))
    tall, low = roofs.Cell(shapely.union_all([box(0, 0, 20, 10), box(19, -0.45, 40, 0)]), np.flatnonzero(points[:, 0] < 20), roofs.Roof("flat", 12.0), 0.0), \
        roofs.Cell(box(20, 0, 40, 10), np.flatnonzero(points[:, 0] >= 20), roofs.Roof("flat", 8.0), 0.0)
    a, b = roofs.thin_strips([tall, low], points[:, :2], points[:, 2], 1.0)
    assert b.polygon.bounds[1] == pytest.approx(-0.45, abs=0.03) and b.polygon.area == pytest.approx(200 + 9, abs=0.5)
    assert a.polygon.area + b.polygon.area == pytest.approx(tall.polygon.area + low.polygon.area, abs=0.1)


def test_no_windows_where_no_room_fits():
    part = site.SitePart.__new__(site.SitePart)
    part.polygon, part.building = box(0, 0, 20, 0.5), []
    part.walls = {"w": dict(p=np.array((0.0, 0.0)), u=np.array((1.0, 0.0)), L=20.0)}
    behind = site.SitePart.__new__(site.SitePart)
    behind.polygon, behind.under = box(0, 0.5, 20, 10), lambda x, y: 6.0
    part.building = [part, behind]
    assert part.has_room("w", 4, 5, 5.0) and not part.has_room("w", 4, 5, 8.0)  # below and above the roof behind the thin part


HALL = box(0, 0, 40, 30)
SHELL = lambda x, y: 6 + 2.5 * np.maximum(0, 1 - ((np.asarray(x) - 18) / 12) ** 2 - ((np.asarray(y) - 14) / 7) ** 2)


def test_dome_is_found_in_the_points():
    points = cloud(HALL, SHELL, density=4)
    (dome,) = domes.find(HALL, points)
    assert dome.centre == pytest.approx((18, 14), abs=0.4) and sorted(dome.half) == pytest.approx([7, 12], abs=0.7)
    assert dome.base == pytest.approx(6, abs=0.1) and dome.height == pytest.approx(2.5, abs=0.25)
    grid = dome.grid()
    assert np.abs(grid[..., 2] - SHELL(grid[..., 0], grid[..., 1])).max() < 0.35
    cells = roofs.fit(HALL, domes.without(points, [dome]))
    assert [c.roof.kind for c in cells] == ["flat"]                             # the roof goes on under it


@pytest.mark.parametrize("kind", ["flat", "gable", "hip"])
def test_other_roofs_are_not_domes(kind):
    block = lambda x, y: np.where((np.abs(np.asarray(x) - 18) < 9) & (np.abs(np.asarray(y) - 14) < 5),
                                  RIDGE[kind](np.asarray(x) - 10, np.asarray(y) - 9) + 2, 6.0)
    assert domes.find(HALL, cloud(HALL, block, density=4)) == []


def test_dome_in_a_whole_run(area):
    building = cloud(HALL, lambda x, y: 10 + SHELL(x, y), density=4)
    ground = cloud(box(-20, -20, 70, 50), lambda x, y: 10 + 0 * x, noise=0)
    las = laspy.create(point_format=1, file_version="1.2")
    las.header.scales = [0.01] * 3
    las.x, las.y, las.z = np.vstack((building, ground)).T
    las.classification = np.r_[np.full(len(building), 6), np.full(len(ground), 2)].astype(np.uint8)
    las.write(area / "points.las")
    gpd.GeoDataFrame(dict(name=["a"], LUOKKA=[42231.0]), geometry=[HALL], crs=3067).to_file(area / "plan.gpkg")
    b = run(area)["a"]
    assert len(b["domes"]) == 1 and b["domes"][0]["height"] == pytest.approx(2.5, abs=0.25)
    assert [p["roof"] for p in b["parts"]] == ["flat"]


def test_dome_is_drawn_smooth():
    mesh = geometry.Mesh()
    domes.draw(mesh, domes.Dome((0.0, 0.0), (1.0, 0.0), (8.0, 5.0), 6.0, 2.0, 2.0, 2.0), 5.0, "felt_black", 10.0)
    z = np.array(mesh.v)[:, 2]
    assert z.max() == pytest.approx(18) and z.min() == pytest.approx(15)        # above the ground at 10
    top = [(f, n) for f, n in zip(mesh.f, mesh.n) if n]
    assert all(np.cross(np.subtract(mesh.v[f[1]], mesh.v[f[0]]), np.subtract(mesh.v[f[2]], mesh.v[f[0]]))[2] > 0 for f, _ in top)
    assert all(q[2] > 0 for _, n in top for q in n)


def test_part_of_a_building_has_its_own_materials(area):
    cut = [[8, -1], [17, -1], [17, 11], [8, 11]]
    las = laspy.read(area / "points.las")
    roof = np.asarray(las.classification) == 6
    las.z = np.where(roof, 16.0, np.array(las.z))                           # one flat roof
    las.write(area / "points.las")
    b = edit(area, "a", areas=[dict(outline=cut, wall="render_white", roof="metal_red")])
    assert len(b["parts"]) == 2 and b["edited"]
    (gltf_file,) = (area / "out/tiles").glob("*_buildings.gltf")
    used = {m["name"] for m in json.loads(gltf_file.read_text(encoding="utf-8"))["materials"]}
    assert {"render_white", "metal_red", b["wall"]} <= used
    edit(area, "a", areas=[dict(facing=[135, 225], wall="concrete_light")])  # only the south wall
    used = {m["name"] for m in json.loads(gltf_file.read_text(encoding="utf-8"))["materials"]}
    assert {"concrete_light", b["wall"]} <= used and "metal_red" not in used
    flat = roofs.Cell(HOUSE, np.arange(9), roofs.Roof("flat", 6), 0.0)
    strip = dict(outline=box(15, 0, 16, 10))
    assert site.cut_areas(flat, [strip]) == [HOUSE]                             # too narrow for a part of its own


def test_trees_over_a_small_building_do_not_lift_its_roof():
    r = np.random.default_rng(4)
    roof = np.c_[r.uniform(0, 7, 400), r.uniform(0, 5, 400), 13 + r.normal(0, 0.03, 400)]
    tree = np.c_[r.uniform(0, 7, 700), r.uniform(0, 5, 700), r.uniform(20, 28, 700)]
    kept = roofs.without_trees(shapely.box(0, 0, 7, 5), np.vstack([roof, tree]))
    assert len(kept) > 350 and kept[:, 2].max() < 16
    sparse = np.vstack([roof[:20], tree[:20]])
    assert len(roofs.without_trees(shapely.box(0, 0, 7, 5), sparse)) == 40        # too few points to tell


def test_a_dome_does_not_depend_on_the_order_of_the_points():
    r = np.random.default_rng(5)
    xy = r.uniform((0, 0), (50, 30), (20000, 2))
    share = ((xy[:, 0] - 20) / 11) ** 2 + ((xy[:, 1] - 15) / 8) ** 2
    points = np.c_[xy, 4 + 2.5 * np.maximum(0, 1 - share) + r.normal(0, 0.1, len(xy))]
    for seed in range(3):
        assert len(domes.find(shapely.box(0, 0, 50, 30), points[np.random.default_rng(seed).permutation(len(points))])) == 1


def test_a_measured_tall_round_building_is_a_water_tower():
    import json
    from pathlib import Path
    rules = json.loads((Path(site.__file__).parent / "data" / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    tank = shapely.Point(0, 0).buffer(17)
    cells = roofs.fit(tank, np.c_[np.random.default_rng(1).uniform(-11, 11, (400, 2)), np.full(400, 42.0)])
    for height, style in ((0.0, "17_vesitorni"), (37.0, None)):
        spec = {}
        site.choose(tank, cells, height, "", spec, rules)
        assert (spec["style"] == "17_vesitorni") == (style is not None)


def test_a_hip_roof_on_a_dense_cloud_is_not_a_dome():
    r = np.random.default_rng(6)
    xy = r.uniform((-8, -4), (8, 4), (1500, 2))
    z = 6.5 + 0.29 * np.minimum(4 - np.abs(xy[:, 1]), 8 - np.abs(xy[:, 0])) + r.normal(0, 0.03, 1500)
    assert domes.find(shapely.box(-8, -4, 8, 4), np.c_[xy, z]) == []


def test_arched_roof_is_found_and_other_roofs_stay():
    hall = box(0, 0, 60, 20)
    arch = roofs.fit(hall, cloud(hall, lambda x, y: 11 - 5 * ((y - 10) / 10) ** 2))
    assert [c.roof.kind for c in arch] == ["arch"]
    assert arch[0].roof.z(30, 10) == pytest.approx(11, abs=0.1) and arch[0].roof.z(30, 0) == pytest.approx(6, abs=0.15)
    gable = roofs.fit(hall, cloud(hall, lambda x, y: 11 - 0.5 * np.abs(y - 10)))
    assert [c.roof.kind for c in gable] == ["gable"]
    hip = roofs.fit(hall, cloud(hall, lambda x, y: 11 - 0.5 * np.maximum(np.abs(y - 10), np.abs(x - 30) - 20)))
    assert "arch" not in {c.roof.kind for c in hip}


def test_window_bands_are_joined():
    row = [dict(kind="window", texture="t", s0=3.0 * i, s1=3.0 * i + 3, z0=1.0, z1=2.5) for i in range(4) if i != 2]
    out = site.joined(row + [dict(kind="door", texture="d", s0=6.5, s1=8, z0=0, z1=2.1)])
    windows = [o for o in out if o["kind"] == "window"]
    assert [(o["s0"], o["s1"], o["repeat"]) for o in windows] == [(0, 6, 2), (9, 12, 1)] and len(out) == 3


def test_arched_roof_from_the_style():
    part = dict(plinth=0.3, storeys=1, storey_h=5.0, roof=dict(type="arch", pitch=30, thickness=0.2))
    roof = site.default_roof(box(0, 0, 60, 20), part, (0, -1))
    assert roof.z(30, 10) == pytest.approx(5.5 + 10 * math.tan(math.radians(30))) and roof.z(5, 0) == pytest.approx(5.5)
    assert roof.pitch == pytest.approx(30)


def test_tall_building_of_a_low_class_gets_all_its_storeys():
    office, hall = dict(plinth=0.3, storey_h=3.4), dict(plinth=0.3, storey_h=6.6)
    assert site.most_storeys("42221", office, 25.9) is None and site.storeys(office, 25.9, None)[0] >= 7
    assert site.most_storeys("42221", office, 11.0) == 2                        # not clearly more than its class says
    assert site.most_storeys("42241", hall, 30.0) == 2 and site.most_storeys("42222", office, 11.0) is None


def test_arch_between_flat_strips_is_found():
    hall = box(0, 0, 80, 36)
    top = lambda x, y: np.where((np.abs(y - 18) < 14) & (x < 70), 11 + 3.7 * (1 - ((y - 18) / 14) ** 2), 11.0)
    cells = roofs.fit(hall, cloud(hall, top, density=2, noise=0.02))
    (arch,) = [c for c in cells if c.roof.kind == "arch"]
    assert {c.roof.kind for c in cells} == {"arch", "flat"} and len(cells) <= 4
    assert arch.polygon.bounds == pytest.approx((0, 4, 70, 32), abs=0.8) and arch.roof.a == pytest.approx(14.7, abs=0.05)
    assert sum(c.polygon.area for c in cells) == pytest.approx(hall.area, abs=0.5)


def test_windows_of_one_side_only(area):
    glass = dict(pattern=["ribbon"], bay=3.0, band=True, sill=0.5)
    b = edit(area, "a", overrides={"parts.0.windows": None, "site.entrance": None}, areas=[dict(facing=[135, 225], windows=glass)])
    assert len({w["side"] for w in openings(b, "window")}) == 1
    b = edit(area, "a", overrides={"parts.0.windows": glass}, areas=[dict(facing=[135, 225], windows=None)])
    assert len({w["side"] for w in openings(b, "window")}) == 3


def test_stripes_are_pieces_of_the_wall():
    library = geometry.Library(Path(cli.__file__).parent / "data")
    spec = dict(id="s", style="20_lasitalo", overrides={"parts.0.wall": "panel_white", "parts.0.stripes": dict(material="curtain_blue", width=2.0, gap=1.0, low=1.0)})
    cells = roofs.fit(HOUSE, cloud(HOUSE, RIDGE["flat"]))
    mesh, _ = site.build(HOUSE, cells, 0.0, 0.5, lambda x, y: 0.0, "42222", [], None, None, spec, library, [dict(style="08_kampus", when={}, why="", confidence=0.5)])
    def size(material):
        faces = [np.array([mesh.v[i] for i in f]) for f, m in zip(mesh.f, mesh.m) if m == material]
        return sum(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) / 2 for p in faces), min(p[:, 2].min() for p in faces)
    stripes, foot = size("curtain_blue")
    assert foot == pytest.approx(1.0) and stripes == pytest.approx(2 * (5 + 3) * 2.0 * (6.35 - 1.0), rel=0.03)      # 5 on the long walls, 3 on the short ones
    assert size("panel_white")[0] > 0


def test_things_on_the_roof_leave_the_roof_alone(area):
    las = laspy.read(area / "points.las")
    xy, roof = np.c_[np.array(las.x), np.array(las.y)], np.asarray(las.classification) == 6
    las.z = np.where(roof, np.where(np.hypot(*(xy - (6, 5)).T) < 3, 22.0, 16.0), np.array(las.z))      # a round hall on a flat roof
    las.write(area / "points.las")
    drum = dict(kind="drum", at=[6, 5], radius=3, bottom=5.9, top=9, tilt=[90, 45], rise=1.0, material="render_white", roof="glass_roof", trim="trim_white",
                slots=dict(material="glass_grid", width=0.5, count=8, low=6.5, high=8))
    b = edit(area, "a", extras=[drum])
    assert [(p["roof"], round(p["eave"])) for p in b["parts"]] == [("flat", 6)] and b["extras"] == ["drum"]
    (doc,) = (area / "out/tiles").glob("*_buildings.gltf")
    doc = json.loads(doc.read_text(encoding="utf-8"))
    assert max(a["max"][1] for a in doc["accessors"] if "max" in a) == pytest.approx(10 + 9 + 3 + 0.3, abs=0.1)      # 45 degrees up to the east edge
    assert {"glass_roof", "glass_grid"} <= {m["name"] for m in doc["materials"]}


def canopy_mesh(**item):
    library, mesh = geometry.Library(Path(cli.__file__).parent / "data"), geometry.Mesh()
    extras.add(mesh, [dict(dict(kind="canopy", at=[100, 50], bearing=90, length=[6, 4], thickness=0.2, material="metal_white", trim="trim_white"), **item)],
               np.array((100.0, 50.0)), 10.0, library)
    return mesh, np.array(mesh.v)


def test_canopy_is_an_arched_slab_on_the_roof():
    mesh, v = canopy_mesh(span=10, height=20, rise=2)
    assert v[:, 2].max() == pytest.approx(32) and v[:, 2].min() == pytest.approx(29.8)
    assert np.ptp(v[:, 0]) == pytest.approx(10) and np.ptp(v[:, 1]) == pytest.approx(6)           # the span runs east
    top = [(f, n) for f, n, m in zip(mesh.f, mesh.n, mesh.m) if m == "metal_white" and n and n[0][2] > 0]
    assert all(np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]])[2] > 0 for f, _ in top)
    _, v = canopy_mesh(profile=[[-6, 21], [-4, 20], [0, 22], [4, 20], [6, 21]], walls=dict(material="glass_grid", bottom=18, inset=1, half=4))
    assert v[:, 2].max() == pytest.approx(32) and v[:, 2].min() == pytest.approx(28)


def test_parking_garage_with_several_levels():
    library = geometry.Library(Path(cli.__file__).parent / "data")
    shape = Polygon(box(0, 0, 40, 30).exterior.coords, [box(12, 10, 28, 20).exterior.coords])
    cells = roofs.fit(shape, cloud(shape, lambda x, y: 9 + 0 * x))
    mesh, facts = site.build(shape, cells, 0.0, 1.0, lambda x, y: 0.0, "", [], None, None,
                             dict(id="p", style="18_pysakointitalo", overrides={"parts.0.parking.levels": 3}), library, [dict(style="08_kampus", when={}, why="", confidence=0.5)])
    gaps = openings(facts, "opening")
    assert len(gaps) == 3 * 8 and len({f["side"] for f in gaps}) == 8           # three storeys, also round the courtyard
    assert {round(f["z0"]) for f in gaps} == {1, 4, 7} and np.array(mesh.v)[:, 2].max() == pytest.approx(10.0, abs=0.1)


def test_buildings_outside_the_own_area_vary():
    rules = json.loads((Path(cli.__file__).parent / "data/style_rules.json").read_text(encoding="utf-8"))["rules"]
    library, office = geometry.Library(Path(cli.__file__).parent / "data"), box(0, 0, 40, 14)
    cells, walls = roofs.fit(office, cloud(office, lambda x, y: 12 + 0 * x)), []
    for i in range(40):
        spec = dict(id=f"E{378000 + 7 * i}_N6673000", overrides={})
        _, rule = site.choose(office, cells, 0.0, "42222", spec, rules, True)
        walls.append(site.usual_wall(spec, library.resolve(spec), rule))
        assert spec["style"] == "19_toimisto" and walls[-1] == site.usual_wall(spec, library.resolve(spec), rule)
    assert len(set(walls)) == 4 and walls.count("brick_red") < 15
    spec = dict(id="E1_N1", overrides={"parts.0.wall": "brick_grey"})
    _, rule = site.choose(office, cells, 0.0, "42222", spec, rules, True)
    assert site.usual_wall(spec, library.resolve(spec), rule) == "brick_grey"      # a choice by hand wins
    spec = dict(id="E1_N1")
    _, rule = site.choose(office, cells, 0.0, "42222", spec, rules)
    assert spec["style"] == "08_kampus" and site.usual_wall(spec, library.resolve(spec), rule) == "brick_red"


def test_roof_colours_from_a_photo():
    spec = importlib.util.spec_from_file_location("roof_colours", Path(__file__).parents[1] / "tools/roof_colours.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    seen = {"white": (222, 244, 241), "red": (162, 125, 86), "brown": (126, 126, 101), "dark": (92, 102, 94), "grey": (139, 151, 131), "blue": (125, 150, 149), "hidden": (52, 64, 57)}
    assert {name: tool.kind(rgb) for name, rgb in seen.items()} == {name: name for name in seen}         # medians of real roofs
    away = tool.lean((1000.0, 0.0), np.array([50.0]), np.array([(0.0, 0.0, 2000.0), (9000.0, 0.0, 2000.0)]))
    assert away[0] == pytest.approx((25.0, 0.0))                                # away from the nearest camera
    points = np.array([(50.0, 50.0, 30.0), (0.0, 0.0, 0.0)])
    assert tool.shadows(points, (90, 45))(np.array([(35.0, 50.0, 0.0), (65.0, 50.0, 0.0)])).tolist() == [True, False]
    roof = (np.array((162.0, 125, 86)), 50, 0.9)
    found = tool.classes([None, roof, roof, roof], np.array([(0, 0), (9, 0), (0, 9), (9, 9)]), ["42211"] * 4)
    assert found[0] == ("red", "its neighbours") and found[1] == ("red", "its own roof")
    read = dict(style="a", suggested_style="a", source="roof material: orthophoto", overrides={"parts.0.roof.material": "felt_grey"})
    assert not site.by_hand(read) and site.by_hand(dict(read, overrides={"parts.0.wall": "brick_red"}))


def test_tree_over_a_low_building():
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    shape, rng = box(0, 0, 8, 5), np.random.default_rng(1)
    spots = rng.uniform((0, 0), (8, 5), (60, 2))
    leaves, roof = np.column_stack((spots, rng.uniform(4, 16, 60))), np.column_stack((spots, np.full(60, 8.0)))
    top = lambda points: max(p["top"] for p in site.build(shape, roofs.fit(shape, points), 0.0, 1.0, lambda x, y: 0.0, "42261", [], None, None,
                                                          dict(id="t", style=None), library, rules)[1]["parts"])
    assert top(leaves) < 4 and top(roof) == pytest.approx(8, abs=0.2)          # a high shed is kept when its roof is clear
    good = roofs.Cell(box(0, 0, 9, 8), np.arange(90), roofs.Roof("flat", 4.0), 0.0, 4.0, dict(points=90, within_30cm=0.95))
    tree = roofs.Cell(box(9, 0, 12, 8), np.arange(30), roofs.Roof("flat", 17.0), 0.0, 17.0, dict(points=30, within_30cm=0.2))
    assert [c.roof.a for c in site.without_tree_tops([good, tree], 0.0, 9.5)] == [4.0, 4.0]


def test_mansard_roof_with_steep_skirts():
    shape = Polygon([(0, 0), (15, 0), (15, 11), (16.5, 11), (16.5, 18), (-1.5, 18), (-1.5, 11), (0, 11)])
    plane = lambda x, y: 14.5 - 0.12 * y
    def height(x, y):
        inside = (x > 0.4) & (x < 14.6) & (y > 1.2) & (y < 17.2)
        return np.where(inside, plane(x, y), 11.8)
    points = cloud(shape, height, 12, 0.02)
    cell, = roofs.fit(shape, points)
    r = cell.roof
    assert r.kind == "mansard" and r.foot == pytest.approx(11.8, abs=0.1) and r.pitch == pytest.approx(6.8, abs=0.3)
    assert r.z(7, 9) == pytest.approx(plane(7, 9), abs=0.05) and r.z(-1.8, 17) == pytest.approx(11.8, abs=0.1)
    moved = r.moved(100, 50, 2)
    assert moved.z(107, 59) == pytest.approx(r.z(7, 9) + 2) and moved.z(98.2, 67) == pytest.approx(r.z(-1.8, 17) + 2)
    library = geometry.Library(Path(cli.__file__).parent / "data")
    mesh, facts = site.build(shape, [cell], 0.0, 1.0, lambda x, y: 0.0, "42212", [], None, None, dict(id="m", style="07_kerrostalo_1990"), library,
                             [dict(style="08_kampus", when={}, why="", confidence=0.5)])
    assert facts["parts"][0]["roof"] == "mansard" and facts["parts"][0]["eave"] == pytest.approx(11.6, abs=0.15)
    assert np.array(mesh.v)[:, 2].max() == pytest.approx(plane(7, 1.2), abs=0.15)
    assert roofs.fit(shape, cloud(shape, plane, 12, 0.02))[0].roof.kind == "shed"        # no skirts, no mansard


def test_painted_planks_have_one_colour():
    part = dict(wall="planks_vertical_red", band=dict(material="planks_vertical_brown", low=1, high=2), gable_wall="planks_horizontal_white")
    site.one_colour(part)
    assert part == dict(wall="planks_vertical_red", gable_wall="planks_vertical_red")
    brick = dict(wall="brick_white", band=dict(material="planks_vertical_brown", low=1, high=2), gable_wall="planks_vertical_brown")
    site.one_colour(brick)
    assert "band" in brick and brick["gable_wall"] == "planks_vertical_brown"


def test_balconies_chosen_for_one_wall():
    library = geometry.Library(Path(cli.__file__).parent / "data")
    shape = box(0, 0, 24, 12)
    areas = [dict(outline=shape, facing=[80, 100], wall="render_brown", balconies=dict(bays=[-1]))]
    _, facts = site.build(shape, roofs.fit(shape, cloud(shape, lambda x, y: 12 + 0 * x)), 0.0, 1.0, lambda x, y: 0.0, "42212", [], None, None,
                          dict(id="b", style="07_kerrostalo_1990", overrides={"site.balconies": None}), library,
                          [dict(style="08_kampus", when={}, why="", confidence=0.5)], areas=areas)
    found = openings(facts, "loggia")
    assert len(found) >= 3 and len({f["side"] for f in found}) == 1 and min(f["s0"] for f in found) > 6      # the right end of the east wall


def test_rules_can_ask_for_the_year():
    rules = [{"when": {"min_year": 1967, "max_year": 1985}, "style": "06_elementtitalo", "why": "", "confidence": 1}, {"when": {}, "style": "08_kampus", "why": "", "confidence": 1}]
    shape = shapely.box(0, 0, 30, 12)
    styles = [site.choose(shape, [], 0, "42212", {"id": "a"}, rules, year=y)[1]["style"][:2] for y in (1975, 1985, None)]
    assert styles == ["06", "08", "08"]


def test_photo_looks_keep_roofs_and_hand_edits():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import photo_looks
    roof = {"parts.0.roof.material": "felt_red"}
    look = {"id": "a", "overrides": {"parts.0.wall": "brick_red"}}
    read = {"id": "a", "style": None, "overrides": roof, "source": "roof material: orthophoto"}
    assert photo_looks.merge(read, look)["overrides"] == {**roof, "parts.0.wall": "brick_red"}
    assert photo_looks.merge({"id": "a", "style": None, "overrides": {"parts.0.wall": "brick_white"}}, look) is None


def test_stairs_beside_a_building_are_drawn(area):
    across = lambda x, y, z: [(x - 1, y, z), (x + 1, y, z)]
    rows = [dict(id=i, keep=keep, kind="stairs", builder=builder) for i, keep, builder in (("a", "yes", "building"), ("b", "yes", "path"), ("c", "check", "building"))]
    lines = [shapely.MultiLineString([across(x, -6, 10.0), across(x, -3, 11.6)]) for x in (5, 15, 25)]
    gpd.GeoDataFrame(rows, geometry=lines, crs=3067).to_file(area / "stairs.geojson", driver="GeoJSON")
    run(area)
    before, = (json.loads(f.read_text(encoding="utf-8")) for f in (area / "out/tiles").glob("*_buildings.gltf"))
    run(area, "--stairs-source", str(area / "stairs.geojson"))
    tiles = [json.loads(f.read_text(encoding="utf-8")) for f in (area / "out/tiles").glob("*_buildings.gltf")]
    after = next(d for d in tiles if "railing_light" in {m["name"] for m in d["materials"]})
    names = [{m["name"] for m in d["materials"]} for d in (before, after)]
    assert "railing_light" not in names[0] and {"railing_light", "concrete"} <= names[1]
    p = after["meshes"][0]["primitives"][[m["name"] for m in after["materials"]].index("concrete")]
    box_ = after["accessors"][p["attributes"]["POSITION"]]
    assert box_["max"][0] - box_["min"][0] == pytest.approx(2, abs=0.01) and box_["max"][1] == pytest.approx(11.6, abs=0.01)


def test_low_hip_roof_with_steep_skirts():
    shape = box(0, 0, 20, 17)
    height = lambda x, y: np.where((x > 0.6) & (x < 19.4) & (y > 0.6) & (y < 16.4),
                                   15 - 0.15 * np.maximum(np.abs(y - 8.5), np.abs(x - 10) - 1.5), 12.0)
    points = cloud(shape, height, 12, 0.02)
    r = roofs.fit(shape, points)[0].roof
    assert (r.kind, r.inner) == ("mansard", "hip") and r.foot == pytest.approx(12, abs=0.1)
    assert r.z(10, 8.5) == pytest.approx(15, abs=0.1) and r.z(3, 8.5) == pytest.approx(float(height(np.array(3), np.array(8.5))), abs=0.1)
    moved = r.moved(100, 50, 2)
    assert moved.z(110, 58.5) == pytest.approx(r.z(10, 8.5) + 2) and moved.z(104, 55) == pytest.approx(r.z(4, 5) + 2)
    covered = shapely.union_all([f for f, _ in r.faces()])
    assert covered.area == pytest.approx(Polygon(r.eaves).area, rel=0.01)        # no gaps between the low roof and the skirts
    # a low wing does not hide the skirts of the main part
    both = Polygon([(0, 0), (20, 0), (20, 5), (28, 5), (28, 12), (20, 12), (20, 17), (0, 17)])
    wing = lambda x, y: np.where(x > 20, 3.0, height(x, y))
    kinds = {c.roof.kind for c in roofs.fit(both, cloud(both, wing, 12, 0.02))}
    assert "mansard" in kinds and "hip" not in kinds


def test_floors_from_the_register():
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    shape = box(0, 0, 45, 11)
    def make(height, register, **spec):
        cell = roofs.Cell(shape, np.arange(900), roofs.Roof("flat", height), 0.0, height, dict(points=900, within_30cm=1.0))
        return site.build(shape, [cell], 0.0, 1.0, lambda x, y: 0.0, "42212", [], None, None, dict(id="f", style=None, **spec), library, rules,
                          known=(1964, "register", "0121"), outside=True, floors=register)[1]
    count = lambda facts: facts["parts"][0]["storeys"]
    assert make(15.9, 5)["style"] == "22_kerrostalo_1960"
    assert (count(make(15.9, None)), count(make(15.9, 5)), count(make(15.9, 5, floors=6))) == (6, 5, 6)
    assert count(make(6.0, 9)) == 2                         # a new tower in the register where a low house still stands
    windows = [f for f in make(15.9, 5)["parts"][0]["features"] if f["kind"] == "window"]
    rows = {round(f["z1"], 1) for f in windows if f["s1"] - f["s0"] > 1.3}                          # not those of the stairwells
    assert len(rows) == 5
    source = gpd.GeoDataFrame({"KERROSLUKU": [5, "3", None, 4], "origin": ["register", "register", "register", "own"]}, geometry=[shape] * 4)
    assert cli.floor_counts({}, source) == [5, 3, None, None]
    with pytest.raises(SystemExit):
        cli.floor_counts({"floors_attribute": "FLOORS"}, source)


def test_twins_share_a_dull_roof():
    import photo_looks as looks
    roof = lambda a, b: dict(overrides={"parts.0.roof.material": a, "parts.0.roof.sloped_material": b})
    files = dict(a=roof("gravel_grey", "felt_grey"), b=roof("gravel_grey", "felt_grey"), c=roof("gravel_brown", "felt_brown"), d=roof("felt_red", "tile_red"))
    looks.same_roofs(files, {"g": list(files)})
    assert files["c"] == files["a"] and files["d"] == roof("felt_red", "tile_red")


def test_a_building_that_was_gone_in_the_old_survey_ignores_its_points():
    source = gpd.GeoDataFrame({"points": ["2008", "2013"]}, geometry=[box(0, 0, 40, 20)] * 2, crs=3067)
    grid = np.stack(np.meshgrid(np.arange(0.5, 40), np.arange(0.5, 20)), -1).reshape(-1, 2)
    roof, crane = np.c_[grid, np.full(len(grid), 9.0)], np.c_[10 + grid[:40, 0] / 10, grid[:40, 1], np.linspace(20, 63, 40)]
    assert cli.was_gone(source, 0, crane, source.geometry[0])
    assert not cli.was_gone(source, 0, roof, source.geometry[0])
    assert not cli.was_gone(source, 1, crane, source.geometry[1])            # the new survey shows buildings that still stand


def test_trees_on_an_old_lot_are_no_roof():
    cell = lambda share, points: SimpleNamespace(fit=dict(points=points, within_30cm=share))
    assert cli.poor_roof([cell(0.1, 80), cell(0.9, 10)])
    assert not cli.poor_roof([cell(0.95, 80), cell(0.1, 10)])
    assert not cli.poor_roof([]) and not cli.poor_roof(ValueError("no roof"))


def test_round_outlines_follow_the_arcs_and_keep_the_ids(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("round_outlines", Path(__file__).parents[1] / "tools" / "round_outlines.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    points = np.array(tool.arc((0, 10), (10, 0), (0, -10)))
    assert np.allclose(np.hypot(*points.T), 10) and len(points) > 6
    assert np.allclose(tool.arc((0, 0), (1, 0), (2, 0)), [(1, 0), (2, 0)])                      # on one line
    corners = lambda y, xy: "".join(f"<g:pos>{a} {b + y}</g:pos>" for a, b in xy)
    patches = "".join(f"""<g:PolygonPatch><g:exterior><g:Ring><g:curveMember><g:Curve><g:segments>
        <g:Arc>{corners(y, [(0, 10), (10, 0), (0, -10)])}</g:Arc>
        <g:LineStringSegment>{corners(y, [(0, -10), (-20, -10), (-20, 10), (0, 10)])}</g:LineStringSegment>
        </g:segments></g:Curve></g:curveMember></g:Ring></g:exterior></g:PolygonPatch>""" for y in (0, 100))
    (tmp_path / "r.gml").write_text(f'<a xmlns:g="http://www.opengis.net/gml">{patches}</a>')
    old = [Polygon([(0, y + 10), (10, y), (0, y - 10), (-20, y - 10), (-20, y + 10)]) for y in (0, 100)]
    gpd.GeoDataFrame({"origin": ["register", "own"]}, geometry=old, crs=3067).to_file(tmp_path / "f.gpkg")
    monkeypatch.setattr(sys, "argv", ["round_outlines", *(str(tmp_path / f) for f in ("f.gpkg", "r.gml", "o.gpkg"))])
    tool.main()
    new = gpd.read_file(tmp_path / "o.gpkg")
    assert abs(new.area[0] - 400 - np.pi * 50) < 4 and new.area[1] == old[1].area                # the hand-made outlines stay
    assert cli.building_ids(new) == [cli.building_id(cli.clean(g)) for g in old]


def building(shape=None, height=9.0, terrain=lambda x, y: 0.0, given=None, style="06_elementtitalo", **options):
    """One building with a flat roof, on its own: (mesh, report)."""
    shape = shape or box(0, 0, 40, 11)
    library = geometry.Library(Path(cli.__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    cell = roofs.Cell(shape, np.arange(900), roofs.Roof("flat", height), 0.0, height, dict(points=900, within_30cm=1.0))
    spec = dict(id="t", style=style, overrides=options.pop("overrides", {}))
    return site.build(shape, [cell], 0.0, options.pop("below", 1.0), terrain, "42212", [], None, None, spec, library, rules, outside=True, given=given, **options)


def found(report, *kinds):
    return [f for p in report["parts"] for f in p["features"] if f["kind"] in kinds]


SOUTH = {"from": [0, 0], "to": [40, 0]}


def test_windows_go_where_the_file_says():
    row = {"floors": 2, "openings": [{"type": "small", "at": [5.0, 21.5]}, {"type": "recessed_balcony", "from": 30, "to": 34}]}
    given = dict(facades=[dict(SOUTH, rows=[row, {"floors": 3, "openings": []}])], doors=[{"at": [12, 0], "type": "glass"}])
    report = building(given=given)[1]
    south = [f for f in found(report, "window", "loggia") if f["side"] == "wall0" and f["source"] == "set by hand"]
    assert sorted((f["kind"], round((f["s0"] + f["s1"]) / 2, 1)) for f in south) == [("loggia", 32.0), ("window", 5.0), ("window", 21.5)]
    top = max(f["z1"] for f in south)
    assert not [f for f in found(report, "window", "loggia") if f["side"] == "wall0" and f["z0"] > top]
    assert [f["at"] for f in found(report, "door")] == [[12.0, 0.0]]


def test_a_strip_repeats_its_series():
    from wallroofer import facades
    strip = {"from": 0, "to": 12.4, "sill": 1.0, "height": 1.2, "series": [["small", 2], ["panel_white", 1]]}
    openings, sections = facades.series(strip, {"small": 0})
    assert len(openings) == len(sections) == 4 and sections[-1]["to"] == pytest.approx(12.4)
    assert facades.floors_of({"floors": [2, -1]}, 5) == {1, 2, 3, 4} and facades.floors_of({}, 2) == {0, 1}


def test_a_stretch_goes_round_a_bend():
    from wallroofer import facades
    bent = Polygon([(0, 0), (10, -2), (20, 0), (20, 10), (0, 10)])
    whole = facades.Stretch({"facing": [160, 200]}, bent)
    assert whole.length == pytest.approx(2 * math.hypot(10, 2))
    second = dict(p=np.array([10.0, -2.0]), u=np.array([10, 2]) / math.hypot(10, 2), L=math.hypot(10, 2))
    assert whole.place(second) == pytest.approx(math.hypot(10, 2))
    with pytest.raises(ValueError):
        facades.Stretch({"facing": [100, 101]}, bent)


def test_recess_has_columns_and_a_wall_behind():
    given = dict(recesses=[dict(SOUTH, depth=2.0, floors=1, columns={"every": 5, "radius": 0.2, "material": "render_white"})], doors=[{"at": [20, 0], "type": "glass"}])
    mesh, report = building(given=given)
    assert found(report, "recess")[0]["depth"] == 2.0 and len(found(report, "column")) >= 7
    assert found(report, "door")[0]["at"] == [20.0, 2.0]


def test_doors_from_the_map_choose_the_front():
    spots = [dict(at=[x, 11], source="canopy", weight=1.0) for x in (8, 20, 32)]
    doors_ = [f for f in found(building(given=dict(door_spots=spots))[1], "door") if f["source"] != "rule"]
    assert sorted(f["at"] for f in doors_) == [[8.0, 11.0], [20.0, 11.0], [32.0, 11.0]]


def test_flats_are_mirrored_at_every_stairwell():
    spots = [dict(at=[x, 11], source="canopy", weight=1.0) for x in (10, 30)]
    report = building(given=dict(door_spots=spots))[1]
    side = found(report, "door")[0]["side"]
    middles = {round((f["s0"] + f["s1"]) / 2, 1) for f in found(report, "window") if f["side"] == side}
    assert {10.0, 30.0} <= middles                          # the small windows of the stairwells
    sides = [sum(0 < (m - 10) * way < 8 for m in middles) for way in (-1, 1)]
    assert sides[0] == sides[1] > 1


def test_steps_go_on_until_they_reach_the_ground():
    fall = lambda x, y: min(0.0, 0.5 * (y + 1.1)) if y < 0 else 0.0
    def reach(terrain):                                     # how far out from the wall the steps come
        mesh = building(terrain=terrain, given=dict(doors=[{"at": [20, 0], "type": "glass", "level": 0.7}]), below=6.0)[0]
        return -min(mesh.v[i][1] for f, m in zip(mesh.f, mesh.m) if m == "plinth_concrete" for i in f)
    level, sloping = reach(lambda x, y: 0.0), reach(fall)
    foot = fall(0, -sloping - 0.15)
    assert sloping > level + 0.5 and foot > -6              # more steps on the slope


def test_petrol_station_has_pumps_and_a_sign():
    mesh, report = building(box(0, 0, 22, 16), 5.6, style="23_huoltoasema_katos")
    assert len(found(report, "pump")) >= 2 and found(report, "column") and not found(report, "window", "door")


def extras_mesh(items):
    """Extras of a building that stands on the height 0, in map coordinates."""
    mesh = geometry.Mesh()
    extras.add(mesh, items, np.zeros(2), 0.0, geometry.Library(Path(cli.__file__).parent / "data"))
    return mesh


def test_a_sign_shows_its_picture_the_right_way_round_on_both_sides():
    mesh = extras_mesh([dict(kind="sign", at=[30, 5], bearing=90, material="sign_esso_tall", legs=[1.0, "trim_dark"])])
    faces = [(np.array([mesh.v[i] for i in f]), np.array(uv)) for f, uv, m in zip(mesh.f, mesh.uv, mesh.m) if m == "sign_esso_tall"]
    ways = set()
    for v, uv in faces:
        n = np.cross(v[1] - v[0], v[2] - v[0])
        assert min(q[2] for q in v) == pytest.approx(1.0) or n[2] == pytest.approx(0)
        right = np.cross((0, 0, 1), n / np.linalg.norm(n))      # to the right for someone who looks at this side
        a, b = np.argmin(uv[:, 0]), np.argmax(uv[:, 0])
        assert (v[b] - v[a]) @ right > 0 and v[np.argmax(uv[:, 1])][2] > v[np.argmin(uv[:, 1])][2]
        ways.add(round(float(np.sign(n[0]))))
    assert ways == {-1, 1}


def test_a_sign_cut_to_an_outline():
    mesh = extras_mesh([dict(kind="sign", at=[0, 0], bearing=180, material="sign_neste_tall", back="sign_neste_tall_back", shape="neste_pylon", depth=0.6),
                        dict(kind="sign", at=[9, 0], bearing=180, material="sign_neste_way", shape="portal", round_top="trim_neste_blue", depth=0.2)])
    faces = [(np.array([mesh.v[i] for i in f]), np.array(uv), m) for f, uv, m in zip(mesh.f, mesh.uv, mesh.m)]
    area = lambda name: sum(0.5 * np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0])) for v, _, m in faces if m == name)
    assert [area("sign_neste_tall"), area("sign_neste_tall_back")] == pytest.approx([1.7 * 7.4 - 0.24 * 0.27 - 0.73 ** 2 * (1 - np.pi / 4)] * 2, abs=0.01)
    for v, uv, m in faces:                                      # the step is on the right in front, so the back's picture has it on the left
        if m.startswith("sign_neste_tall"):
            front = m == "sign_neste_tall"
            assert np.allclose(uv[:, 0], 0.5 + (1 if front else -1) * v[:, 0] / 1.7) and np.allclose(v[:, 1], -0.3 if front else 0.3)
            assert np.cross(v[1] - v[0], v[2] - v[0])[1] * (1 if front else -1) < 0
    way = np.concatenate([v for v, _, _ in faces if v[0][0] > 5])
    low = way[way[:, 2] < 0.01]
    assert way[:, 2].max() == pytest.approx(2.0) and (abs(low[:, 0] - 9) > 0.6).all()      # it stands on two legs


def test_concrete_canopy_steps_down_to_its_columns():
    item = dict(kind="concrete_canopy", outline=[[30, 0], [54, 0], [54, 14], [30, 14]], bearing=90, top=5.0, edge=0.2, roof="gravel_brown",
                steps=[[2, 4.0], [4, 3.2]], ends=4, light="neon_blue", columns=dict(along=[-6, 0, 6], across=[-1.7, 1.7], radius=0.27))
    mesh = extras_mesh([item])
    v = np.array([mesh.v[i] for f, m in zip(mesh.f, mesh.m) if m == "concrete_light" for i in f])
    under = lambda x, y: v[(abs(v[:, 0] - x) < 0.8) & (abs(v[:, 1] - y) < 0.8)][:, 2]
    assert 3.2 in np.round(under(42 - 8, 7 - 3), 2) and 4.0 in np.round(under(42 - 8, 7 - 5), 2)
    assert v[:, 2].max() == pytest.approx(4.82, abs=0.03) and "neon_blue" in mesh.m and "gravel_brown" in mesh.m


def test_one_balcony_column_to_a_flat():
    shape = box(0, 0, 60, 12).union(box(12, -1, 16.5, 1)).union(box(20, -1, 24.5, 1)).union(box(27, -1, 32, 1))
    mesh, report = building(shape, 16, style="22_kerrostalo_1960")
    rails = [np.mean([mesh.v[i] for i in f], axis=0) for f, m in zip(mesh.f, mesh.m) if m == "railing_light"]
    for south in (True, False):
        columns = sorted({round(float(x), 1) for x, y, _ in rails if (y < 6) == south})
        assert all(c - a > 7 for a, c in zip(columns, columns[2:]))     # at most a pair, one on each side of a stairwell
    assert rails and found(report, "loggia")


def test_door_spots_from_a_base_map(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import door_spots
    wall = box(0, 0, 20, 10)
    middle, width, depth = door_spots.contact(box(8, -1.5, 10, 0), wall.exterior)
    assert (middle.x, middle.y) == pytest.approx((9, 0), abs=0.05) and width == pytest.approx(2, abs=0.1) and depth == pytest.approx(1.5)
    assert door_spots.contact(box(8, -5, 10, -3), wall.exterior) is None
    path = [np.array([(4, -9), (4, -0.1)]), np.array([(6, -9), (6, -0.1)])]
    ends = door_spots.path_ends(path, [wall], shapely.STRtree([wall]))
    assert [(i, round(p.x, 1)) for i, p in ends] == [(0, 5.0)]


def test_a_door_at_the_top_of_outdoor_stairs(area):
    houses = gpd.read_file(next(area.glob("*.gpkg")))
    x0, y0, x1, y1 = houses.geometry[0].bounds
    x = (x0 + x1) / 2
    across = lambda y, z: [(x - 1, y, z), (x + 1, y, z)]
    line = shapely.MultiLineString([across(y0 - 5, 10.0), across(y0 - 2, 11.6)])
    gpd.GeoDataFrame([dict(id="a", keep="yes", kind="stairs", builder="path")], geometry=[line], crs=houses.crs).to_file(area / "stairs.geojson", driver="GeoJSON")
    run(area, "--stairs-source", str(area / "stairs.geojson"))
    report = json.loads((area / "out/report.json").read_text(encoding="utf-8"))
    found = [o for b in (report["buildings"] if isinstance(report, dict) else report) for p in b.get("parts", []) for o in p["features"] if o.get("source") == "stairs"]
    assert len(found) == 1 and found[0]["level"] == pytest.approx(11.6, abs=0.02)
    assert found[0]["at"] == [pytest.approx(x, abs=0.1), pytest.approx(y0, abs=0.05)]
    assert found[0]["ground"] == pytest.approx(found[0]["z0"], abs=0.011)                 # so it has no steps of its own
