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
from scipy.spatial import cKDTree

from roader import clean, cli, edges, gltf, islands, land, marks, network, paths, photo, refine, roads, second, shapes, spots, stairs, tiles, yards
from roader.mesh import Mesh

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


def spots_of(lot, *gates):
    found = spots.lay_out(lot, gates)
    return found, shapely.union_all([s[2] for row in found.rows for s in row])


def test_parking_spots_leave_room_to_drive():
    lot = shapely.box(0, 0, 60, 34).difference(shapely.box(12, 16, 48, 18))               # a strip of grass in the middle
    found, taken = spots_of(lot, (0, 17))
    assert sum(map(len, found.rows)) > 50
    beside = [row for row in found.rows if shapely.union_all([s[2] for s in row]).dwithin(shapely.box(12, 16, 48, 18), 0.6)]
    assert len(beside) == 2                                                               # rows on both sides of the strip
    assert taken.within(lot.buffer(0.1)) and taken.distance(shapely.Point(0, 17)) > 3      # the way in stays free
    way = found.reached(taken)
    assert all(s[3].intersection(way).area > 0.85 * s[3].area for row in found.rows for s in row)
    assert taken.area == pytest.approx(sum(s[2].area for row in found.rows for s in row), rel=0.01)     # no spot on another


def test_lines_of_parking_spots_stay_off_the_islands():
    strip = shapely.Polygon([(12, 16), (48, 17.2), (48, 18.4), (12, 17.4)])                # a little aslant, as in the photo
    lot = shapely.box(0, 0, 60, 34).difference(strip)
    rows = tiles.Plan.spots(lot, shapely.Polygon(), shapely.box(-6, 14, 0, 20), None)
    assert sum(map(len, rows)) > 40 and not shapely.union_all([p for row in rows for p in row]).intersects(strip)


def test_no_parking_spots_in_a_passage():
    lot = shapely.union_all([shapely.box(0, 0, 40, 18), shapely.box(40, 4, 60, 13), shapely.box(60, 0, 100, 18)])
    assert not spots_of(lot, (0, 9))[1].intersects(shapely.box(42, 0, 58, 18))


def test_a_lot_gets_a_clean_shape(tmp_path):
    real = shapely.box(20, 20, 60, 60).difference(shapely.box(28, 39, 52, 41))
    p = lawn(tmp_path, real)
    p.covered = np.zeros_like(p.dark)
    teeth = shapely.union_all([shapely.box(x, 58, x + 2, 62) for x in range(22, 58, 5)] + [shapely.box(57, 30, 63, 32)])
    new = clean.lot(p, shapes.polygons(shapely.box(20, 20, 60, 60).symmetric_difference(teeth)), shapely.Polygon())
    assert new.symmetric_difference(real).area < 0.05 * real.area
    assert len(shapely.get_coordinates(shapely.Polygon(shapely.get_parts(new)[0].exterior).simplify(0.3))) < 20
    assert not new.contains(shapely.Point(40, 40))                                        # the strip of grass is still there


def test_a_bus_stop_belongs_to_the_road():
    street, lot = shapely.box(0, 0, 100, 8), shapely.union_all([shapely.box(10, 11, 90, 40), shapely.box(30, 8, 45, 11)])
    found = clean.bay(lot, street)
    assert found.intersection(shapely.box(30, 8, 45, 11)).area > 0.95 * 45 and found.area < 60
    assert clean.bay(shapely.union_all([shapely.box(10, 11, 90, 40), shapely.box(30, 8, 36, 11)]), street).is_empty      # a way in stays


def test_a_strip_open_at_one_end_is_no_notch():
    lot = shapely.box(0, 0, 60, 34).difference(shapely.box(-1, 16, 45, 18.5))
    assert clean.closed(lot, shapely.Polygon()).area > 0.98 * 60 * 34
    assert clean.closed(shapely.box(0, 0, 60, 34).difference(shapely.box(-1, 10, 20, 24)), shapely.Polygon()).area < 60 * 34 - 200


def test_yards_have_no_spikes_but_keep_their_driveway():
    yard, spike, drive = shapely.box(0, 0, 12, 12), shapely.Polygon([(12, 4), (22, 5), (12, 7)]), shapely.box(4, -15, 6.5, 0)
    new = shapes.without_tips(shapely.union_all([yard, spike, drive]), 1.5, drives=drive)
    assert new.intersection(shapely.box(15, 0, 30, 12)).area < 0.1 and new.intersection(drive).area > 0.98 * drive.area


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


def crossing_of(kinds, ends=None):
    """Two lines, 4 m wide, that cross at (0, 0), with all that is needed to look at their junction. ends: of the second line."""
    chains = []
    for n, (kind, xy) in enumerate(zip(kinds, (np.column_stack((np.arange(-60.0, 61), np.zeros(121))), np.column_stack((np.zeros(121), np.arange(-60.0, 61)))))):
        size = np.full((2, 121), 2.0)
        chains.append(network.Chain(kind, xy, np.tile((0.0, 1.0) if n == 0 else (-1.0, 0.0), (121, 1)), np.full(121, n), (1 + 2 * n, 2 + 2 * n), [(0, 1 + 2 * n), (60, 0), (120, 2 + 2 * n)]))
        chains[-1].edges = SimpleNamespace(shift=np.zeros(121), outer=size.copy(), lane=size.copy(), walk_source=[np.full(121, "", "U12") for _ in (0, 1)])
        chains[-1].zone = np.zeros(121, int)
    area = roads.Roads.__new__(roads.Roads)
    area.chains, area.ends = chains, {0: 4, 1: 1, 2: 1, 3: 1, 4: 1}
    return area


def test_paths_meet_with_a_curve_but_not_at_a_road():
    for kinds, curve in ((("foot", "foot"), True), (("car", "foot"), False)):
        area = crossing_of(kinds)
        plan = tiles.Plan.__new__(tiles.Plan)
        plan.roads, plan.islands, plan.parts = area, shapely.Polygon(), {}
        for c in area.chains:
            key = ("main", "lane" if c.kind == "car" else "foot", "asphalt" if c.kind == "car" else "gravel")
            plan.parts[key] = plan.parts.get(key, shapely.Polygon()).union(area.outline(c, area.pieces(c)))
        before = plan.parts["main", "foot", "gravel"].area
        plan.soft_paths()
        paths = plan.parts["main", "foot", "gravel"]
        assert paths.contains(shapely.Point(2.5, 2.5)) == curve
        assert not paths.contains(shapely.Point(3.5, 3.5))
        assert (paths.area - before == pytest.approx(4 * 0.215 * 9, rel=0.1)) if curve else paths.area == pytest.approx(before)


def test_a_sharp_fork_is_not_filled_far_out():
    a, b = shapely.LineString([(0, 0), (60, 0)]).buffer(1.5), shapely.LineString([(0, 0), (60, 16)]).buffer(1.5)
    more = shapes.soft_corners(a.union(b), [((0, 0), 1.5)])
    assert more.is_empty or more.bounds[2] < 7


def test_a_sidewalk_ends_where_another_road_begins():
    area = crossing_of(("car", "car"))
    c = area.chains[0]
    c.edges.outer[0] += 2
    c.edges.walk_source[0][:62] = "map line"
    area.false_sidewalks()
    on = c.edges.walk_source[0] != ""
    assert on[:55].all() and not on[59:].any()                      # the crossing road begins at x = -2, station 58
    assert (c.edges.lane[0] == c.edges.outer[0])[59:62].all()


def test_a_sidewalk_is_not_continued_where_none_is_seen():
    on, seen = np.zeros(200, bool), np.zeros(200, bool)
    on[:60] = on[100:] = True
    assert edges.bridge_gaps(on, seen)[60:100].all()
    seen[60:100] = True                                             # in full view, and no sidewalk
    assert not edges.bridge_gaps(on, ~seen, against=seen)[60:100].any()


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


def flight(x, y, low, high, run, width=2.0, way=(0.0, 1.0)):
    """Two cross lines of a staircase that goes up from (x, y)."""
    way = np.array(way)
    side = np.array((-way[1], way[0])) * width / 2
    foot, top = np.array((x, y)), np.array((x, y)) + way * run
    return [[(*(p + side), z), (*(p - side), z)] for p, z in ((foot, low), (top, high))]


def stair_list(file, *rows):
    """A list of stairs in a file: rows of (attributes, lines)."""
    gpd.GeoDataFrame([facts for facts, _ in rows], geometry=[shapely.MultiLineString(lines) for _, lines in rows], crs="EPSG:3067").to_file(file, driver="GeoJSON")
    return file


def built(s, level=0.0, walls=()):
    """Triangles of a staircase over flat ground, by material."""
    mesh = Mesh()
    stairs.Builder(mesh.add, lambda at: np.full(len(at), level), walls).staircase(s)
    return {k: np.concatenate([p[0] for p in v]).reshape(-1, 3, 3) for k, v in mesh.parts.items()}


def test_steps_have_the_usual_height():
    s = stairs.Stairs("a", [np.array(flight(10, 20, 5.0, 6.6, 3.0))], handrail="none", ground="shape")
    t = built(s, 5.0)["concrete"]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    treads = np.unique(t[normal[:, 2] > 1e-6][..., 2].round(3))
    assert np.allclose(treads, 5 + 0.16 * np.arange(1, 11)) and set(built(s, 5.0)) == {"concrete"}
    # the ground under the stairs touches no step
    at = np.column_stack((np.full(60, 10.0), np.linspace(20.01, 22.99, 60)))
    over = 5 + 0.16 * (np.floor((at[:, 1] - 20) / (3 / 9)) + 1)
    assert (stairs.lowest(s.bed, at) < over - 0.001).all()


def test_lines_can_be_drawn_in_any_direction():
    lines = np.array(flight(10, 20, 5.0, 6.6, 3.0))
    for given in (lines[::-1], lines[:, ::-1], lines[::-1, ::-1]):
        assert np.allclose(stairs.Stairs("a", [given]).flights[0], lines)


def test_handrails_are_round_and_follow_the_rule():
    make = lambda width=2.0, high=6.6, **kw: stairs.Stairs("a", [np.array(flight(10, 20, 5.0, high, 3.0, width))], **{"ground": "shape", **kw})
    sides = lambda s: stairs.Builder(None, lambda at: np.full(len(at), 5.0)).choose(s, s.flights[0], len(stairs.steps(s.flights[0])[0]), np.ptp(s.flights[0][0, :, 0]))
    assert sides(make(high=5.5)) == {} and sides(make()) == {"right": "hand"}
    assert sides(make(4.0)) == {"left": "hand", "right": "hand"} and sides(make(10.0)) == {"middle": "hand"}
    assert sides(make(ground="leave")) == {"left": "safe", "right": "safe"} and sides(make(handrail="left")) == {"left": "hand"}
    mesh = Mesh()
    stairs.Builder(mesh.add, None).tube([(0, 0, 0), (0, 5, 3)])
    p = np.concatenate([q[0] for q in mesh.parts[stairs.RAIL]])
    along = np.array((0, 5, 3)) / np.hypot(5, 3)
    away = np.linalg.norm(p - np.outer(p @ along, along), axis=1)
    assert np.allclose(away[away > 0.001], stairs.RADIUS) and len(np.unique(p[np.abs(p @ along) < 1e-6].round(5), axis=0)) == 9


def test_two_flights_get_a_landing():
    s = stairs.Stairs("a", [np.array(flight(10, 20, 5.0, 6.0, 2.0)), np.array(flight(10, 23.5, 6.0, 7.0, 2.0))])
    assert len(s.landings) == 1 and s.area.area == pytest.approx(2 * (2 + 1.5 + 2 + stairs.LIP), abs=0.05)
    assert s.height(np.array([(10.0, 22.7), (30.0, 22.7)]))[0] == pytest.approx(6.0) and np.isnan(s.height(np.array([(30.0, 22.7)]))[0])


def test_the_list_of_stairs_is_read(tmp_path, caplog):
    lines, flat = flight(10, 20, 5.0, 6.6, 3.0), [[p[:2] for p in line] for line in flight(30, 20, 0, 0, 3.0)]
    file = stair_list(tmp_path / "a.geojson", (dict(id="kept", keep="yes", kind="stairs"), lines), (dict(id="unsure", keep="check", kind="stairs"), lines),
                      (dict(id="wrong", keep="yes", kind="stairs", handrail="wooden"), lines), (dict(id="wall", keep="yes", kind="wall"), [[(0, 0, 3), (5, 0, 3)]]))
    steps, slabs = stairs.read(file)
    assert [s.id for s in steps] == ["kept"] and [w.id for w in slabs] == ["wall"] and "wrong" in caplog.text
    steps, _ = stairs.read(stair_list(tmp_path / "b.geojson", (dict(id="drawn", bottom=5.0, top=6.6), flat)))
    assert steps[0].flights[0][:, 0, 2].tolist() == [5.0, 6.6]


def test_wallroofer_has_the_same_stairs():
    ours = Path(stairs.__file__)
    theirs = ours.parents[2] / "wallroofer" / "wallroofer" / "stairs.py"
    if not theirs.exists():
        pytest.skip("wallroofer is not in the folder beside roader")
    assert ours.read_text(encoding="utf-8") == theirs.read_text(encoding="utf-8")


def test_the_ground_fits_the_stairs_of_the_list(place, tmp_path):
    ground = lambda x, y: 10 + 0.02 * (x - X0) + 0.8 * np.sin(y / 15)
    x, y = X0 + 130, Y0 + 120
    low = float(ground(x, y))
    path, house = flight(x, y, low, low + 1.6, 4.0), flight(x + 12, y, low, low + 1.6, 4.0)
    file = stair_list(tmp_path / "stairs.geojson", (dict(id="path", keep="yes", kind="stairs", builder="path", ground="shape"), path),
                      (dict(id="house", keep="yes", kind="stairs", builder="building", ground="shape"), house),
                      (dict(id="wall", keep="yes", kind="wall", builder="path"), [[(x - 20, y, low + 1.2), (x - 10, y, low + 1.2)]]))
    result = go(place, tmp_path / "out", "--no-marks", "--tile", "0_0", "--stairs-source", str(file))
    assert result["0_0"]["above"] == 0
    folder = tmp_path / "out/tiles"
    drawn, land = vertices(folder, "t00_00_structures"), vertices(folder, "t00_00_terrain")
    near = lambda p, a: p[(np.abs(p[:, 0] - a) < 1.2) & (p[:, 1] > y - 0.1) & (p[:, 1] < y + 4.4)]
    assert near(drawn, x)[:, 2].max() > low + 1.6 and not len(near(drawn, x + 12))         # wallroofer draws the other one
    for a in (x, x + 12):
        under = land[(np.abs(land[:, 0] - a) < 0.9) & (np.abs(land[:, 1] - y - 2) < 1.7)]
        slope = low + 1.6 * (under[:, 1] - y) / 4
        assert len(near(land, a)) > 3 and (under[:, 2] < slope + 0.01).all()
    assert len(drawn[(np.abs(drawn[:, 0] - x + 15) < 6) & (np.abs(drawn[:, 1] - y) < 0.2) & (np.abs(drawn[:, 2] - low - 1.2) < 0.01)])


def finished(high=6.6, houses=(), ground=lambda x, y: np.full(np.shape(x), 5.0), **kw):
    """A flight from y = 20 to y = 23, 2 m wide, after `finish` on the given ground."""
    s = stairs.Stairs("a", [np.array(flight(10, 20, 5.0, high, 3.0))], ground="leave", **kw)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(0, 30, 0.5), np.arange(10, 40, 0.5)))
    points = np.column_stack((x, y, ground(x, y)))
    return stairs.finish([s], points, cKDTree(points[:, :2]), houses)[0]


def test_no_staircase_ends_in_the_air():
    top = lambda s: s.flights[0][-1, :, :2]
    s = finished()
    assert len(s.platforms) == 1 and s.platforms[0].z == pytest.approx(6.6) and s.platforms[0].area.area == pytest.approx(2 * stairs.DEPTH, abs=0.1)
    ahead_of = shapely.box(0, 25, 30, 35)                      # a wall 2 m from the top, and one beside it
    p = finished(houses=[ahead_of]).platforms[0]
    assert p.area.distance(ahead_of) < 0.01 and p.area.intersection(ahead_of).area < 0.01 and p.area.area == pytest.approx(4, abs=0.1)
    x = top(s)[:, 0].max()
    beside = shapely.box(x + 1, 10, 30, 35)
    p = finished(houses=[beside]).platforms[0]
    assert p.area.distance(beside) < 0.01 and p.area.bounds[3] == pytest.approx(23 + stairs.DEPTH, abs=0.05)
    assert not finished(platform="none").platforms
    assert finished(platform="3").platforms[0].area.area == pytest.approx(6, abs=0.1)
    # where the ground goes on at the top there is no platform
    assert not finished(ground=lambda x, y: np.where(y > 22.8, 6.6, 5.0)).platforms


def test_steps_are_added_down_to_the_ground():
    s = finished(ground=lambda x, y: np.full(np.shape(x), 4.5))
    foot = s.flights[0][0, :, 2].mean()
    assert 4.45 < foot < 4.62 and len(s.flights[0]) == 3
    assert len(finished().flights[0]) == 2


def test_an_open_platform_has_a_railing_but_not_at_the_wall():
    wall, tubes = shapely.box(0, 25, 30, 35), {}
    for name, houses in (("open", ()), ("wall", [wall])):
        s = finished(houses=houses)
        stairs.Builder(lambda m, xyz, *_: tubes.setdefault((name, m), []).append(xyz), lambda at: np.full(len(at), 5.0)).deck(s, s.platforms[0])
    middle = s.platforms[0].area.centroid.x
    for name, crossing in (("open", True), ("wall", False)):        # the railing across the end is missing where the wall is
        rail = np.concatenate(tubes[name, stairs.RAIL])
        assert rail[..., 2].max() == pytest.approx(6.6 + stairs.SAFE + stairs.RADIUS, abs=0.01)
        assert ((rail[..., 0].min(1) < middle) & (rail[..., 0].max(1) > middle)).any() == crossing


def test_the_railing_follows_the_edge_of_the_platform():
    walls = dict(open=(), ahead=[shapely.box(0, 25, 30, 35)], left=[shapely.box(0, 10, 6, 35)], right=[shapely.box(13, 10, 30, 35)])
    for name, houses in walls.items():
        s = finished(houses=houses)
        p = s.platforms[0]
        corners = shapely.get_coordinates(p.area)[:-1]
        for turn in range(len(corners)):                           # wherever the outline begins
            p.area, lines = shapely.Polygon(np.roll(corners, turn, 0)), []
            make = stairs.Builder(lambda *_: None, lambda at: np.full(len(at), 5.0))
            make.rail = lambda line, kind, **_: lines.append(line[:, :2])
            make.deck(s, p)
            rails = shapely.union_all([shapely.LineString(q) for q in lines])
            assert shapely.hausdorff_distance(shapely.union(rails, p.area.boundary), p.area.boundary, 0.1) < 1.5 * stairs.INSET, name
            assert rails.intersection(p.edge.buffer(0.2)).length < 0.5, name           # the way up is open
            closed = shapely.union_all([p.edge.buffer(0.15), *(h.buffer(0.15) for h in houses)])
            assert p.area.boundary.difference(closed).difference(rails.buffer(0.15)).length < 0.05, name
            assert len(lines) == (1 if name == "open" else 2), name


def test_a_door_where_stairs_meet_a_wall():
    ahead_of, beside = shapely.box(0, 25, 30, 35), shapely.box(12, 10, 30, 35)
    for house in (ahead_of, beside):
        (number, door), = stairs.doors([finished(houses=[house])], [house])
        assert number == 0 and door["level"] == pytest.approx(6.6) and house.exterior.distance(shapely.Point(door["at"])) < 0.01
    close = shapely.box(0, 23.5, 30, 35)                           # the top step itself is at the wall
    s = finished(platform="none")
    assert [d["at"] for _, d in stairs.doors([s], [close])] == [pytest.approx([10, 23.5])]
    assert not stairs.doors([finished()], [shapely.box(0, 35, 30, 45)])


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


def slope(at):
    """Falls 2 cm for each metre to the east; a dip along y = 50 and a bank of 3 m along y = 80."""
    at = np.asarray(at, float)
    return 20 - 0.02 * at[:, 0] - 0.4 * np.exp(-((at[:, 1] - 50) / 1.5)**2) + 3 * np.clip((at[:, 1] - 78) / 4, 0, 1)


def test_a_ditch_falls_one_way_and_goes_through_a_pipe_under_a_road():
    lines = [("water", 36311, 0, shapely.LineString([(0, 51), (100, 51)]))]
    road = shapely.box(45, 0, 52, 100)
    found = land.ditches(lines, slope, road, shapely.Point())
    assert len(found) == 2 and all(d.area.distance(road) > 0.1 for d in found)
    assert [len(d.pipes) for d in found] == [1, 1]
    middle = np.concatenate([d.track.xy[4:-4] for d in found])
    assert np.abs(middle[:, 1] - 50).max() < 0.8                                             # it found the dip beside the line
    z = np.concatenate([d.z for d in sorted(found, key=lambda d: d.track.xy[:, 0].min())])
    assert (np.diff(z) <= 0.01).all()
    for d in found:
        for area, height in d.parts(slope):
            at = shapely.get_coordinates(area)
            assert (height(at) <= slope(at) + 0.26).all()
    mesh = SimpleNamespace(made=[], quad=lambda m, a, b, c, d: mesh.made.append((m, a, b, c)))
    land.pipe(mesh, found[0], shapely.box(0, 0, 100, 100))
    lid = [np.cross(b - a, c - a)[0] for m, a, b, c in mesh.made if m == "pipe_dark"]
    assert len(lid) == 6 and all(n @ (*found[0].pipes[0][1], 0) < 0 for n in lid)             # one looks into the pipe from the ditch
    mesh.made.clear()
    land.pipe(mesh, found[0], shapely.box(200, 0, 300, 100))
    assert not mesh.made                                                                       # another tile draws it


def test_banks_are_straight_between_a_foot_and_an_edge():
    lines = [("cliff", 34400, 0, shapely.LineString([(10, 80), (60, 80)])), ("bank", 34800, 0, shapely.LineString([(60, 81), (10, 81)])), ("bank", 34800, 0, shapely.LineString([(10, 20), (60, 20)]))]
    found = land.banks(lines, slope)
    assert [b.kind for b in found] == ["cliff", "bank"]                                        # nothing where the ground is even
    for b in found:
        assert np.allclose(b.high - b.low, 3, atol=0.35)
    cliff = found[0]
    assert np.allclose(np.linalg.norm(cliff.at(cliff.face[1]) - cliff.at(cliff.face[0]), axis=1), 1.0, atol=0.05)
    text = json.loads(json.dumps(land.as_text([(b, None) for b in found])))
    assert len(text["cliffs"]) == 1 and text["cliffs"][0]["edge"][3][1] > text["cliffs"][0]["foot"][3][1]


def test_lines_are_read_from_a_map_file(tmp_path):
    g = gpd.GeoDataFrame(dict(LUOKKA=[36311, 36312, 99999], VERSUH=[0, -1, 0]), geometry=[shapely.LineString([(0, y), (50, y)]) for y in (0, 5, 9)], crs="EPSG:3067")
    g.to_file(tmp_path / "map.gpkg", layer="virtavesikapea")
    assert [r[:3] for r in land.read(tmp_path / "map.gpkg", g.crs, shapely.box(10, -10, 30, 20))] == [("water", 36311, 0), ("water", 36312, -1)]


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


def test_a_path_has_a_straight_edge_at_the_road_and_an_island_keeps_its_tip():
    area = crossing_of(("car", "foot"))
    plan = tiles.Plan.__new__(tiles.Plan)
    street, hole = shapely.box(-60, -5, 60, 5), shapely.box(-2, -5, 2, 5)         # the lanes left a hole where the path runs
    plan.roads, plan.islands = area, shapely.union_all([shapely.box(-40, -1, -1, 1), shapely.box(2.5, -1, 40, 1)])
    plan.parts = {("main", "lane", "asphalt"): street.difference(hole).difference(plan.islands), ("main", "foot", "gravel"): shapely.box(-2, -60, 2, 60)}
    plan.mouths()
    path, lanes = plan.parts["main", "foot", "gravel"], plan.parts["main", "lane", "asphalt"]
    assert path.intersection(street).area < 1 and path.area == pytest.approx(4 * 110, rel=0.02)
    assert lanes.contains(shapely.Point(0.5, 0)) and plan.islands.intersection(path).area < 0.01


def test_nothing_is_paved_where_the_drawing_says_none(tmp_path):
    street, green = shapely.box(0, 0, 80, 7), shapely.box(10, 7, 40, 30)
    drawn = gpd.GeoDataFrame(dict(surface=["none"]), geometry=[green], crs="EPSG:3067")
    p = lawn(tmp_path, street)
    found = yards.find(p, [shapely.box(15, 15, 25, 25)], plan_with(street), np.zeros(p.hard.shape, bool), drawn)
    assert all(g.intersection(green).area < 0.1 for g, _ in found)


def test_a_road_inside_a_drawn_yard_gets_its_surface():
    area = roads.Roads.__new__(roads.Roads)
    area.lines = np.array([shapely.LineString([(0, 0), (30, 0)]), shapely.LineString([(30, 0), (90, 0)])])
    area.styles, area.surface = [dict(changed=set()), dict(changed=set())], [("asphalt", 0.8, "photo colour", 0.03)] * 2
    area.drawn_surfaces(gpd.GeoDataFrame(dict(surface=["gravel"]), geometry=[shapely.box(-5, -2, 35, 2)], crs="EPSG:3067"))
    assert [s[0] for s in area.surface] == ["gravel", "asphalt"]


def test_a_lot_in_several_parts_or_none_can_have_islands(tmp_path):
    left, right, bed = shapely.box(5, 5, 33, 45), shapely.box(37, 5, 65, 45), shapely.box(17, 12, 19, 38)
    p = lawn(tmp_path, shapely.union_all([left, right]).difference(bed))
    both = shapely.union_all([left, right])
    found = clean.islands(clean.Worth(p, both, shapely.Polygon()), both)
    assert found.intersection(bed).area > 0.6 * bed.area
    assert clean.islands(clean.Worth(p, both, shapely.Polygon()), shapely.Polygon()).is_empty


def test_one_odd_lot_does_not_stop_the_run(tmp_path, monkeypatch, caplog):
    area = shapely.box(5, 5, 35, 35)
    p = lawn(tmp_path, area)
    monkeypatch.setattr(clean, "lot", lambda *a: 1 / 0)
    (g, _), = clean.everything(p, [(area, {})], shapely.Polygon(), shapely.Polygon())[0]
    assert g.equals(area) and "20, 20" in caplog.text


def test_lots_without_notches_and_without_a_core_get_a_shape(tmp_path):
    whole, thin = shapely.box(5, 5, 35, 35), shapely.box(5, 40, 78, 45)                # nothing to close; nowhere wide enough to fit
    p = lawn(tmp_path, shapely.union_all([whole, thin]))
    assert clean.closed(whole, shapely.Polygon()).equals(whole)
    assert clean.lot(p, whole, shapely.Polygon()).area == pytest.approx(900, rel=0.1)
    assert clean.lot(p, thin, shapely.Polygon()).area == pytest.approx(thin.area, rel=0.2)


def test_a_lot_too_narrow_for_rows_gets_no_spots():
    assert spots.lay_out(shapely.box(0, 0, 150, 1.5)) is None
    assert spots.lay_out(shapely.Polygon()) is None


def test_lanes_cut_to_a_mix_of_shapes_are_fine_for_a_bay():
    lot = shapely.box(0, 0, 40, 20)
    lanes = shapely.GeometryCollection([shapely.box(-60, 25, 60, 32), shapely.LineString([(0, 24), (5, 24)])])
    assert clean.bay(lot, lanes).is_empty


def test_a_bridge_to_an_islet_lies_on_the_ground_at_its_ends():
    area = crossing_of(("foot", "foot"))
    area.level = [np.ones(121, int), np.zeros(121, int)]
    ground = np.array([(-60.0, 1, 2.0), (-61, 0, 2.0), (60, 1, 1.4), (61, 0, 1.4), (0, 30, 9.0)])
    assert area.free_ends(ground) == [(0, 0, 2.0), (0, 120, 1.4)]


def test_every_road_class_of_the_map_has_a_style():
    from roader.library import Library
    known = Library(Path(roads.__file__).parent / "data").by_class
    assert {"12111", "12112", "12121", "12122", "12131", "12132", "12141", "12313", "12314", "12316"} <= set(known)
