"""Small made-up landscape: a street over a path, a side street and a paved yard."""
import json
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import laspy
import numpy as np
import pytest
import rasterio
import shapely

from roader import bays, cli, gltf, islands, marks, network, paths, photo, refine, roads, second, shapes, yards

SIZE, X0, Y0 = 300, 1000.0, 2000.0


def vertices(folder, name):
    """Corner points of all triangles of a tile, in map coordinates."""
    g = json.loads((folder / f"{name}.gltf").read_text(encoding="utf-8"))
    raw = (folder / g["buffers"][0]["uri"]).read_bytes()
    i, j = (int(v) for v in name[1:].split("_")[:2])
    middle = np.array((X0 + (i + 0.5) * 150, Y0 + (j + 0.5) * 150))
    out = []
    for p in g["meshes"][0]["primitives"]:
        a = g["accessors"][p["attributes"]["POSITION"]]
        v = g["bufferViews"][a["bufferView"]]
        at = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        q = np.frombuffer(raw, "<f4", a["count"] * 3, at).reshape(-1, 3)
        out.append(np.column_stack((q[:, 0] + middle[0], middle[1] - q[:, 2], q[:, 1])))
    return np.vstack(out)


@pytest.fixture(scope="module")
def place(tmp_path_factory):
    folder = tmp_path_factory.mktemp("place")
    rng = np.random.default_rng(1)
    n = SIZE * 5
    x = X0 + (np.arange(n) + 0.5) / 5
    y = Y0 + SIZE - (np.arange(n) + 0.5) / 5
    gx, gy = np.meshgrid(x, y)
    photo = np.stack([np.full_like(gx, v) for v in (70, 100, 60)])
    street, path = np.abs(gy - 2075) < 4, np.abs(gx - 1075) < 1.6
    side, yard = (np.abs(gx - 1200) < 3) & (gy > 2075), (np.abs(gx - 1225) < 22) & (np.abs(gy - 2180) < 15)
    for where in (path, side, yard, street):
        photo[:, where] = np.array((118, 120, 122))[:, None]
    zebra = (np.abs(gx - 1150) < 1.5) & street & ((gy - 2075.25) % 1 < 0.5)
    centre = (np.abs(gy - 2075) < 0.1) & (gx > 1155) & ((gx % 4) < 1)
    photo[:, zebra | centre] = 215
    photo = np.clip(photo + rng.normal(0, 4, photo.shape), 0, 255).astype("uint8")
    with rasterio.open(folder / "photo.tif", "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8", crs="EPSG:3067",
                       transform=rasterio.transform.from_origin(X0, Y0 + SIZE, 0.2, 0.2)) as f:
        f.write(photo)
    line = shapely.LineString
    lines = [line([(1000, 2075), (1062, 2075)]), line([(1062, 2075), (1088, 2075)]), line([(1088, 2075), (1200, 2075)]), line([(1200, 2075), (1300, 2075)]), line([(1200, 2075), (1200, 2300)]), line([(1075, 2000), (1075, 2300)])]
    gpd.GeoDataFrame(dict(LUOKKA=[12131, 12131, 12131, 12131, 12141, 12314], VERSUH=[0, 1, 0, 0, 0, -1]), geometry=lines, crs="EPSG:3067").to_file(folder / "roads.gpkg")
    p = rng.uniform((X0, Y0), (X0 + SIZE, Y0 + SIZE), (40000, 2))
    z = 10 + 0.02 * (p[:, 0] - X0) + 0.8 * np.sin(p[:, 1] / 15) + rng.normal(0, 0.05, len(p))
    las = laspy.create(point_format=3, file_version="1.2")
    las.header.scales, las.header.offsets = (0.01,) * 3, (X0, Y0, 0)
    las.x, las.y, las.z = *p.T, z
    las.classification = np.full(len(p), 2, "u1")
    las.write(folder / "cloud.las")
    return folder


def go(place, out, *options):
    cli.run(cli.settings(["--map-origin", str(X0), str(Y0), *options, *(str(place / f) for f in ("cloud.las", "photo.tif", "roads.gpkg")), str(out)]))
    return json.loads((out / "checks.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def result(place):
    return place / "out", go(place, place / "out")


def layer(out, name):
    return gpd.read_file(out / "roads_report.gpkg", layer=name)


def test_terrain_stays_below_the_roads(result):
    checks = result[1]
    assert set(checks) == {"0_0", "0_1", "1_0", "1_1"}
    assert all(c["points"] > 100 and c["above"] == 0 for c in checks.values())


def test_neighbouring_tiles_meet(result):
    folder = result[0] / "tiles"
    a, b = (np.vstack([vertices(folder, f"{t}_{k}") for k in ("paved", "terrain")]) for t in ("t00_00", "t01_00"))
    a, b = (np.unique(v[np.abs(v[:, 0] - 1150) < 0.001][:, 1:].round(2), axis=0) for v in (a, b))
    assert len(a) > 20
    for one, other in ((a, b), (b, a)):
        assert np.hypot(*(one[:, None] - other[None]).transpose(2, 0, 1)).min(1).max() < 0.03


def test_edges_follow_the_photo(result):
    g = layer(result[0], "surfaces")
    g = g[g.kind == "lanes"].union_all()
    width = g.intersection(shapely.LineString([(1130, 2050), (1130, 2100)])).length
    assert abs(width - 8) < 0.9


def test_path_goes_under_the_street(result):
    assert min(result[1]["0_0"]["clearance"]) > 2.2
    assert len(layer(result[0], "bridges")) == 1


def test_yard_is_found(result):
    lots = layer(result[0], "parking")
    assert lots.intersects(shapely.Point(1225, 2180)).any()


def test_changes_made_by_hand(place, result, tmp_path):
    out = tmp_path / "out"
    (out / "roads").mkdir(parents=True)
    lots = layer(result[0], "parking")
    yard = lots[lots.intersects(shapely.Point(1225, 2180))].id.iloc[0]
    changes = {"E1144_N2075": {"width": 5.0}, "E1075_N2075": {"underpass.shape": "rectangular"}, yard: {"skip": True}}
    for name, change in changes.items():
        spec = json.loads((result[0] / "roads" / f"{name}.json").read_text(encoding="utf-8"))
        spec["overrides"] = change
        (out / "roads" / f"{name}.json").write_text(json.dumps(spec), encoding="utf-8")
    checks = go(place, out)
    assert all(c["above"] == 0 for c in checks.values())
    g = layer(out, "surfaces")
    lanes = g[g.kind == "lanes"].union_all()
    assert abs(lanes.intersection(shapely.LineString([(1130, 2050), (1130, 2100)])).length - 5) < 0.3
    assert "parking" not in set(gpd.list_layers(out / "roads_report.gpkg").name)      # it was the only one
    old, new = (vertices(o / "tiles", "t00_00_structures") for o in (result[0], out))
    assert new[:, 2].min() == pytest.approx(old[:, 2].min(), abs=0.5) and len(old) != len(new)
    assert json.loads((out / "roads" / "E1144_N2075.json").read_text(encoding="utf-8"))["overrides"]["width"] == 5.0


def test_wrong_settings_are_explained(place, capsys):
    for bad in (["-c", str(place / "none.toml"), "out"], ["only", "two"]):
        with pytest.raises(SystemExit):
            cli.settings(bad)
    assert "error" in capsys.readouterr().err


def test_a_parked_car_does_not_dent_a_lot():
    lot = shapely.box(0, 0, 40, 20).difference(shapely.box(10, 18.5, 12, 20))
    assert abs(shapes.squared(lot).area - 800) < 25


def test_the_sea_is_flat(place, tmp_path):
    sea = shapely.box(1000, 2200, 1060, 2300)
    gpd.GeoDataFrame(geometry=[sea], crs="EPSG:3067").to_file(tmp_path / "sea.gpkg")
    go(place, tmp_path / "out", "--sea-source", str(tmp_path / "sea.gpkg"), "--tile", "0_1")
    ground = vertices(tmp_path / "out" / "tiles", "t00_01_terrain")
    inside = shapely.contains_xy(sea.buffer(-4.5), *ground[:, :2].T)
    assert inside.any()
    assert np.ptp(ground[inside, 2]) < 1e-3


class Picture:
    """A photo of 60 x 60 m: asphalt everywhere except in the given shapes."""

    def __init__(self, *grass):
        n = int(60 / refine.STEP)
        self.transform = rasterio.transform.from_origin(0, 60, refine.STEP, refine.STEP)
        soft = self.paint(shapely.union_all(grass), n)
        self.hard, self.green = np.where(soft, -0.8, 0.8).astype("f4"), np.where(soft, 0.17, 0.05).astype("f4")
        self.dark = self.covered = np.zeros((n, n), bool)

    def paint(self, g, n=None):
        n = n or len(self.hard)
        return np.zeros((n, n), bool) if g.is_empty else rasterio.features.rasterize([g], (n, n), transform=self.transform).astype(bool)

    def pixels(self, at):
        return (60 - at[:, 1]) / refine.STEP - 0.5, at[:, 0] / refine.STEP - 0.5


def test_islands_and_slip_lanes_come_from_the_photo():
    island = shapely.Point(30, 30).buffer(4)
    slip = shapely.LineString([(12, 26), (12, 14), (24, 8), (48, 8), (48, 26)]).buffer(2)
    lanes = shapely.box(0, 24, 60, 36)
    grass = shapely.box(0, 0, 60, 24).union(shapely.box(0, 36, 60, 60)).difference(slip)
    islands, extra = refine.refine(Picture(grass, island), lanes, shapely.Polygon(), np.array([[30.0, 24.0]]))
    assert islands.symmetric_difference(island).area < 10
    assert extra.intersection(slip.difference(lanes)).area > 0.85 * slip.difference(lanes).area


def test_a_second_cloud_fills_the_holes_of_the_first(tmp_path):
    def cloud(name, z, keep):
        x, y = (v.ravel() + 0.5 for v in np.meshgrid(np.arange(100.0), np.arange(100.0)))
        ok = keep(x, y)
        las = laspy.create(point_format=3, file_version="1.2")
        las.header.scales = (0.01,) * 3
        las.x, las.y, las.z = x[ok], y[ok], np.full(ok.sum(), z)
        las.classification = np.full(ok.sum(), 2, "u1")
        las.write(tmp_path / name)
        return tmp_path / name
    first = cloud("a.las", 1.0, lambda x, y: (y > 20 + x / 5) & ~((x > 60) & (y > 60)))         # a slanted edge and a corner missing
    p = cli.read_points([first, cloud("b.las", 2.0, lambda x, y: x > -1)], {2}, (0, 0, 100, 100))[2]
    assert set(p[(p[:, 0] > 66) & (p[:, 1] > 66), 2]) == {2.0} and (p[p[:, 1] < 15, 2] == 2).sum() == 1500
    assert set(p[(p[:, 0] < 50) & (p[:, 1] > 40), 2]) == {1.0}


def test_crossing_and_centre_line_are_painted(result):
    paint = layer(result[0], "markings")
    zebra = paint[paint.kind == "zebra crossing"]
    assert len(zebra) == 1 and zebra.source.iloc[0] == "photo"
    assert abs(zebra.geometry.iloc[0].centroid.x - 1150) < 0.6 and 2 < zebra.geometry.iloc[0].bounds[2] - zebra.geometry.iloc[0].bounds[0] < 5
    names = [m["name"] for m in json.loads((result[0] / "tiles" / "t01_00_structures.gltf").read_text(encoding="utf-8"))["materials"]]
    assert "marking_white" in names
    lines = paint[paint.kind == "lines"].union_all()
    assert abs(lines.intersection(shapely.box(1160, 2000, 1190, 2100)).centroid.y - 2075) < 0.3
    assert lines.distance(shapely.Point(1150, 2075)) > 1.4                             # kept clear of the crossing


def test_marks_can_be_left_out(place, tmp_path):
    go(place, tmp_path / "out", "--no-marks", "--tile", "1_0")
    assert not list((tmp_path / "out" / "tiles").glob("*structures*")) or "marking_white" not in (tmp_path / "out" / "tiles" / "t01_00_structures.gltf").read_text(encoding="utf-8")


def test_a_median_is_opened_at_a_crossing():
    line = np.column_stack((np.arange(101.0), np.zeros(101)))
    road = network.Chain.__new__(network.Chain)
    road.xy, road.side = line, np.tile((0.0, 1.0), (101, 1))
    type(road).__len__ = getattr(type(road), "__len__", lambda self: len(self.xy))
    crossing = marks.Crossing(0, 50.0, 0.0, 3.0, [(-3.0, 3.0, 0.0)], 9.0, "photo")
    left = shapely.get_parts(islands.opened(shapely.box(10, 4, 90, 7), [road], [crossing]))
    assert len(left) == 2 and abs(left[0].distance(left[1]) - 3) < 0.01


def test_a_photo_can_be_given_as_map_sheets(place, tmp_path):
    with rasterio.open(place / "photo.tif") as src:
        for n, (r, c) in enumerate(((0, 0), (0, 700), (700, 0), (700, 700))):
            w = rasterio.windows.Window(c, r, src.width - 700 if c else 700, src.height - 700 if r else 700)
            with rasterio.open(tmp_path / f"sheet_{n}.tif", "w", **dict(src.profile, width=w.width, height=w.height, transform=src.window_transform(w))) as f:
                f.write(src.read(window=w))
    whole, sheets = marks.Detail([place / "photo.tif"]), marks.Detail([tmp_path])
    assert np.array_equal(whole.layers[0][0], sheets.layers[0][0]) and whole.layers[0][1].almost_equals(sheets.layers[0][1])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no .tif files"):
        marks.Detail([tmp_path / "empty"])


def test_a_gap_that_looks_like_asphalt_is_no_island():
    n = 120
    gx, gy = np.meshgrid((np.arange(n) + 0.5) / 2, 60 - (np.arange(n) + 0.5) / 2)
    grass, patch = shapely.Point(15, 30).buffer(3), shapely.Point(45, 30).buffer(3)
    where = np.s_[0:n, 0:n]
    photo = SimpleNamespace(light=np.full((n, n), 120.0), green=np.where(shapely.contains_xy(grass, gx, gy), 0.2, 0.0), dark=np.zeros((n, n), bool),
                            covered=np.zeros((n, n), bool), cut=lambda *gs: (where, [shapely.contains_xy(g, gx, gy) for g in gs]))
    assert islands.raised(photo, grass) and not islands.raised(photo, patch)
    photo.covered[:] = True
    assert islands.raised(photo, patch)                                                # not visible: kept


def test_the_other_half_of_a_divided_street_is_found(tmp_path):
    """The map has one line, at y = 30. The second carriageway is 7 to 13 m from it, and the crossing goes over both."""
    n, m = 500, 300
    gx, gy = np.meshgrid((np.arange(n) + 0.5) / 5, 60 - (np.arange(m) + 0.5) / 5)
    paved = (np.abs(gy - 30) < 3) | (np.abs(gy - 40) < 3)
    photo = np.where(paved, 120, 90)
    photo[paved & (np.abs(gx - 50) < 2) & (gy % 1 < 0.5)] = 215
    with rasterio.open(tmp_path / "photo.tif", "w", driver="GTiff", width=n, height=m, count=1, dtype="uint8", crs="EPSG:3067",
                       transform=rasterio.transform.from_origin(0, 60, 0.2, 0.2)) as f:
        f.write(photo.astype("u1"), 1)
    road = network.Chain.__new__(network.Chain)
    road.xy, road.side, road.kind = np.column_stack((np.arange(101.0), np.full(101, 30.0))), np.tile((0.0, 1.0), (101, 1)), "car"
    road.edges = SimpleNamespace(shift=np.zeros(101), lane=np.full((2, 101), 3.0))
    hard = lambda at: np.where((np.abs(at[..., 1] - 30) < 3) | (np.abs(at[..., 1] - 40) < 3), 1.0, -1.0)
    look = SimpleNamespace(hard=hard, shade=lambda at: np.zeros(at.shape[:-1]), sample=lambda layer, at: layer(at))
    crossing = marks.Crossing(0, 50.0, 0.0, 4.0, [(-3.0, 3.0, 0.0)], 9.0, "photo")
    lanes = shapely.box(0, 27, 100, 33)
    added, found = second.halves(SimpleNamespace(chains=[road], photo=look), marks.Detail([tmp_path / "photo.tif"]), [crossing], lanes)
    assert added.intersection(shapely.box(20, 37, 80, 43)).area > 0.9 * 360
    assert len(found) == 2 and found[0].parts[0][:2] == pytest.approx((7, 13), abs=1)


def test_lines_between_parking_spots(tmp_path):
    n = 300
    gx, gy = np.meshgrid((np.arange(n) + 0.5) / 5, 60 - (np.arange(n) + 0.5) / 5)
    grey = 120 + np.random.default_rng(2).normal(0, 3, (n, n))
    grey[(np.abs(gy - 20) < 2.5) & (np.abs((gx - 11.05) % 2.5) < 0.2) & (gx > 10) & (gx < 50)] = 170
    grey[(np.abs(gy - 20) < 2.5) & (np.abs(gx - 26) < 2.2)] = 60                                  # a parked car hides two of them
    with rasterio.open(tmp_path / "photo.tif", "w", driver="GTiff", width=n, height=n, count=1, dtype="uint8", crs="EPSG:3067",
                       transform=rasterio.transform.from_origin(0, 60, 0.2, 0.2)) as f:
        f.write(np.clip(grey, 0, 255).astype("u1"), 1)
    clear = SimpleNamespace(shade=0, covered=np.zeros(1), sample=lambda layer, at: np.zeros(at.shape[:-1]))
    found = bays.find(clear, marks.Detail([tmp_path / "photo.tif"]), shapely.box(5, 12, 55, 50), shapely.Polygon())
    assert len(found) == 1
    found = found[0]
    x = np.sort([g.centroid.x for g in found])
    assert 15 <= len(x) <= 17 and np.allclose(np.diff(x), 2.5, atol=0.45) and all(abs(g.centroid.y - 20) < 3 for g in found)
    assert not bays.find(clear, marks.Detail([tmp_path / "photo.tif"]), shapely.box(5, 26, 55, 55), shapely.Polygon())


def test_parking_lines_lie_on_the_painted_ones(tmp_path):
    n = 300
    gx, gy = np.meshgrid((np.arange(n) + 0.5) / 5, 60 - (np.arange(n) + 0.5) / 5)
    grey = 120 + np.random.default_rng(3).normal(0, 3, (n, n))
    grey[(gy > 14) & (gy < 24) & (np.abs((gx - 11.05) % 2.5) < 0.2) & (gx > 10) & (gx < 50)] = 170          # two rows back to back
    with rasterio.open(tmp_path / "photo.tif", "w", driver="GTiff", width=n, height=n, count=1, dtype="uint8", crs="EPSG:3067",
                       transform=rasterio.transform.from_origin(0, 60, 0.2, 0.2)) as f:
        f.write(np.clip(grey, 0, 255).astype("u1"), 1)
    clear = SimpleNamespace(shade=0, covered=np.zeros(1), sample=lambda layer, at: np.zeros(at.shape[:-1]))
    lot = shapely.box(5, 8, 55, 50)
    (found,) = bays.find(clear, marks.Detail([tmp_path / "photo.tif"]), lot, shapely.Polygon())
    x0, y0, x1, y1 = shapely.bounds(np.array(found)).T
    assert len(found) >= 15 and np.allclose(y0, 14, atol=1) and np.allclose(y1, 24, atol=1) and (x1 - x0 < 0.6).all()
    assert all(lot.covers(g) for g in found)


def lawn(tmp_path, *drawn):
    """A photo of a lawn of 80 x 80 m with asphalt in the given shapes."""
    with rasterio.open(tmp_path / "lawn.tif", "w", driver="GTiff", width=400, height=400, count=3, dtype="uint8", crs="EPSG:3067",
                       transform=rasterio.transform.from_origin(0, 80, 0.2, 0.2)) as f:
        f.write(np.zeros((3, 400, 400), "u1"))
    p = photo.Photo(tmp_path / "lawn.tif")
    paved = p.paint(shapely.union_all(drawn))
    p.hard, p.green = np.where(paved, 0.9, -0.9).astype("f4"), np.where(paved, 0.03, 0.18).astype("f4")
    p.dark, p.shade = np.zeros_like(paved), np.zeros(paved.shape, "f4")
    return p


def test_a_path_across_a_lawn_is_found(tmp_path):
    left, right = shapely.LineString([(10, 0), (10, 80)]), shapely.LineString([(70, 0), (70, 80)])
    path = shapely.LineString([(10, 20), (70, 60)])
    p = lawn(tmp_path, *(g.buffer(1.2) for g in (left, right, path)), shapely.LineString([(30, 5), (40, 5)]).buffer(1))      # and a worn patch
    none = np.zeros(p.hard.shape, bool)
    new, cuts = paths.find(p, np.array([left, right]), none, none)
    assert len(new) == 1 and new[0].hausdorff_distance(path) < 1.5 and set(cuts) == {0, 1}
    pieces = paths.cut(left, cuts[0])
    assert len(pieces) == 2 and pieces[0].touches(pieces[1]) and new[0].touches(pieces[0])


def test_a_grass_strip_parts_a_lot_from_the_road(tmp_path):
    road, lot = shapely.box(0, 0, 80, 8), shapely.box(10, 10.4, 70, 40)
    p = lawn(tmp_path, road, lot)
    found = shapes.parking(p, road, road, np.zeros(p.hard.shape, bool), lot)
    assert len(found) == 1 and found[0][0].area > 0.88 * lot.area and found[0][0].intersection(road.buffer(1.2)).area < 10          # only its drive crosses the grass


def test_a_building_of_a_later_scan_is_no_roof():
    ground = np.ones((100, 100), bool)
    ground[60:90, 60:90] = False
    late, old = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
    late[10:40, 10:40], old[60:90, 60:90] = True, True
    found = shapes.roofs(np.zeros((100, 100), bool), late | old, ground)
    assert found[65:85, 65:85].all() and not found[:45, :45].any()


def plan_with(street):
    """What the search for yards needs to know of a plan with one street."""
    none = shapely.Polygon()
    return SimpleNamespace(zone=lambda zone, *kinds: street if zone == "main" and "lane" in kinds else none, islands=none, decks=none)


def test_a_driveway_runs_unbroken_to_the_furthest_house(tmp_path):
    street, drive = shapely.box(0, 0, 80, 7), shapely.box(38.5, 7, 41.5, 72)
    houses = [shapely.box(x, y, x + 9, y + 9) for y in (22, 42, 62) for x in (26, 45)]
    p = lawn(tmp_path, street, drive)
    p.hard[p.paint(shapely.box(30, 30, 50, 36))] = -0.9                                     # a tree hides part of it
    p.covered |= p.paint(shapely.box(30, 30, 50, 36))
    found = shapely.union_all([g for g, _ in yards.find(p, houses, plan_with(street), p.paint(shapely.union_all(houses)))])
    whole = shapely.union_all([found, street]).buffer(0.05)
    assert whole.geom_type == "Polygon" and all(g.dwithin(found, 3.5) for g in houses)
    assert found.bounds[3] > 60 and found.intersection(shapely.union_all(houses)).area < 0.1
    assert found.difference(drive.buffer(1.5)).area < 0.35 * drive.area                      # one driveway, not one for each house


def test_a_yard_drawn_by_hand_wins_over_the_photo(tmp_path):
    street, yard = shapely.box(0, 0, 80, 7), shapely.box(10, 7, 40, 30)
    drawn = gpd.GeoDataFrame(dict(surface=["gravel"]), geometry=[yard], crs="EPSG:3067")
    p = lawn(tmp_path, street)
    ((g, facts),) = yards.find(p, [shapely.box(15, 15, 25, 25)], plan_with(street), np.zeros(p.hard.shape, bool), drawn)
    assert facts["drawn"] == "gravel" and abs(g.area - (30 * 23 - 10.6**2)) < 1


def test_sports_fields_are_left_to_landcoverer(tmp_path):
    street, field = shapely.box(0, 0, 80, 7), shapely.box(10, 7, 60, 40)
    p = lawn(tmp_path, street, field.buffer(2))
    house = shapely.box(62.5, 20, 72, 30)
    found = yards.find(p, [house], plan_with(street), p.paint(house), leave=field)
    assert all(g.intersection(field).area < 0.1 for g, _ in found)
    gpd.GeoDataFrame(dict(kind=["surface", "ground"]), geometry=[field, street], crs="EPSG:3067").to_file(tmp_path / "places.geojson", driver="GeoJSON")
    assert cli.left_alone(dict(leave_source=[str(tmp_path / "places.geojson")]), "EPSG:3067").equals_exact(field, 0.01) or \
        cli.left_alone(dict(leave_source=[str(tmp_path / "places.geojson")]), "EPSG:3067").symmetric_difference(field).area < 0.1


def test_another_year_shows_what_lies_in_the_shade(tmp_path):
    asphalt, grass, dark = (125, 122, 112), (85, 115, 60), (30, 38, 44)
    lot, shades = np.s_[:, 100:300], (np.s_[150:260, 60:340], np.s_[290:340, 60:340])       # the shadows of the two photos fall apart
    for name, shade in zip(("now", "then"), shades):
        rgb = np.empty((400, 400, 3), "u1")
        rgb[:], rgb[lot], rgb[shade] = grass, asphalt, dark
        with rasterio.open(tmp_path / f"{name}.tif", "w", driver="GTiff", width=400, height=400, count=3, dtype="uint8", crs="EPSG:3067",
                           transform=rasterio.transform.from_origin(0, 80, 0.2, 0.2)) as f:
            f.write(rgb.transpose(2, 0, 1))
    p = photo.Photo(tmp_path / "now.tif")
    at = np.random.default_rng(0).uniform(2, 78, (4000, 2))
    on = (at[:, 0] > 21) & (at[:, 0] < 59)
    p.learn(at[on], at[(at[:, 0] < 19) | (at[:, 0] > 61)])
    asphalt_there, grass_there = np.array([[40.0, 40.0]]), np.array([[15.0, 40.0]])
    assert p.dark.any() and abs(p.sample(p.hard, asphalt_there)[0]) < 0.1
    p.see_through([tmp_path / "then.tif"])
    assert p.sample(p.hard, asphalt_there)[0] > 0.4 and p.sample(p.hard, grass_there)[0] < -0.3 and not p.dark[110:120, 60:140].any()


def test_no_driveway_joins_a_highway(tmp_path):
    highway, street = shapely.box(0, 0, 80, 10), shapely.box(0, 72, 80, 80)
    house = shapely.box(35, 20, 47, 30)
    p = lawn(tmp_path, highway, street, shapely.box(30, 10, 52, 34), shapely.box(39, 30, 42, 72))      # paved right up to the highway
    streets = shapely.union_all([highway, street])
    found = shapely.union_all([g for g, _ in yards.find(p, [house], plan_with(streets), p.paint(house), highways=highway)])
    assert not found.dwithin(highway, 2.5) and found.dwithin(street, 0.3)


def test_calm_outlines_reach_the_wall_and_keep_the_grass():
    lot, wall, strip = shapely.box(0, 2, 30, 20), shapely.box(0, -10, 30, 0), shapely.box(10, 18, 20, 25)
    teeth = shapely.union_all([shapely.box(x, 20, x + 0.8, 21.2) for x in range(0, 30, 3)])
    calm = shapes.calm(lot.union(teeth), wall, strip)
    assert calm.dwithin(wall, 0.05) and calm.intersection(wall).area < 0.01 and calm.intersection(strip).area < 0.01
    assert len(calm.exterior.coords) < 25


def test_no_driveway_goes_down_a_cliff_but_one_goes_through_an_opening(tmp_path):
    near, far = shapely.box(0, 0, 80, 8), shapely.box(0, 72, 80, 80)                        # the near street is up on a cliff
    wall, yard = shapely.box(0, 44, 80, 56), shapely.box(30, 18, 50, 44)
    p = lawn(tmp_path, near, far, yard, shapely.box(36, 56, 44, 72))
    p.hard[p.paint(shapely.box(30, 8, 50, 18))] = 0                                           # deep shade
    p.dark = p.paint(shapely.box(30, 8, 50, 18))
    p.shade = p.dark.astype("f4")
    grid = np.stack(np.meshgrid(np.arange(0.5, 80), np.arange(0.5, 80)), -1).reshape(-1, 2)
    p.slopes(np.column_stack((grid, np.where(grid[:, 1] < 13, 6.0, 0.0))))
    drawn = gpd.GeoDataFrame(dict(surface=["asphalt"], under=[3.5]), geometry=[shapely.box(37, 43, 43, 57)], crs="EPSG:3067")
    found = shapely.union_all([g for g, _ in yards.find(p, [wall], plan_with(shapely.union_all([near, far])), p.paint(wall), drawn)])
    assert not found.dwithin(near, 2) and found.intersection(yard).area > 0.7 * yard.area
    whole = [g for g in shapely.get_parts(found.buffer(0.1)) if g.intersects(yard)]
    assert len(whole) == 1 and whole[0].intersects(far) and found.intersection(wall).area < 12 * 6.5


def test_a_road_inside_a_building_stays_level_and_leaves_an_opening(tmp_path):
    p = lawn(tmp_path, shapely.box(0, 27, 80, 33), shapely.box(0, 39, 80, 45))
    house = shapely.box(25, 10, 55, 70)
    x = lambda a, b, y: shapely.LineString([(a, y), (b, y)])
    lines = [x(2, 24, 30), x(24, 56, 30), x(56, 78, 30), x(2, 78, 42), x(2, 20, 60), x(20, 24, 60)]
    library = cli.Library(Path(cli.__file__).parent / "data")
    r = roads.Roads(lines, [12131] * 6, np.array([0, -1, 0, 0, 0, -1]), list("abcdef"), library, p, None, {})
    r.through(house)
    r.measure()
    assert sum((level < 0).sum() for level in r.level) > 0 and all((level[c.inside] == 0).all() for c, level in zip(r.chains, r.level))
    grid = np.stack(np.meshgrid(np.arange(0.5, 80), np.arange(0.5, 80)), -1).reshape(-1, 2)
    grid = grid[~shapely.contains_xy(house, *grid.T)]
    r.surfaces(); r.crossings(); r.rise(np.column_stack((grid, np.full(len(grid), 6.0))))
    rows = r.passages(house)
    (opening, facts), = [v for v in rows if v[1]["kind"] == "passage"]
    pillars = [g for g, f in rows if f["kind"] == "pillar"]
    assert abs(facts["floor"] - 6) < 0.1 and facts["clear"] == 4.5 and opening.bounds[0] < 24.5 and opening.bounds[2] > 55.5
    assert opening.bounds[1] < 28 and opening.bounds[3] > 44 and len(pillars) >= 3 and all(32 < g.y < 39 for g in pillars)
