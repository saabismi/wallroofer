"""Small made-up landscape: a street over a path, a side street and a paved yard."""
import json

import geopandas as gpd
import laspy
import numpy as np
import pytest
import rasterio
import shapely

from roader import cli, gltf, islands, marks, network, refine, shapes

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
