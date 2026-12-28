"""Run from the landcoverer folder:  python -m pytest"""
import copy
import json

import numpy as np
import pytest
import shapely

from landcoverer import gltf, mapped, sources, street, tiles
from landcoverer.features import Features, Flat, markings
from landcoverer.grid import Grid, Raster
from landcoverer.library import Library
from landcoverer.mesh import Mesh, triangles_of
from landcoverer.plants import Planter, Plants, spread
from landcoverer.survey import GROUND, Areas, Survey

DATA = __import__("pathlib").Path(gltf.__file__).parent / "data"
X, Y = 379000.0, 6673000.0


@pytest.fixture
def library():
    return Library(DATA)


@pytest.fixture
def grid(tmp_path):
    f = tmp_path / "grid.json"
    f.write_text(json.dumps(dict(tile_size=150, world_origin=[0, 0], grid_origin=[0, 0], tiles={})))
    return Grid(f, (X, Y))


@pytest.fixture(scope="module")
def survey():
    """150 x 150 m: a dense forest in the west, one pine and one birch in a lawn, a building with a leaf on its edge, sea in the east."""
    r = Raster((X, Y, X + 150, Y + 150), 1.0)
    rng = np.random.default_rng(0)
    east, _ = np.meshgrid(np.arange(150), np.arange(150))
    photo = np.stack([np.full(r.shape, v, "f4") for v in (90, 125, 60)])
    photo += rng.normal(0, 5, r.shape)
    photo[:, east >= 130] = np.array((70, 90, 65))[:, None]
    infrared = np.stack([np.full(r.shape, v, "f4") for v in (120, 110, 100)])
    infrared[:, east >= 130] = np.array((45, 65, 75))[:, None]
    points = [np.column_stack((rng.uniform(X, X + 150, 3000), rng.uniform(Y, Y + 150, 3000), np.zeros(3000), np.full(3000, 2)))]
    add = lambda xy, z, c: points.append(np.column_stack((xy, z, np.full(len(xy), c))))
    trees = np.stack(np.meshgrid(np.arange(X + 3, X + 57, 6.0), np.arange(Y + 3, Y + 147, 6.0)), -1).reshape(-1, 2)
    for t in [*trees, (X + 90, Y + 30), (X + 90, Y + 60)]:
        d = rng.uniform(-3, 3, (40, 2))
        add(np.array(t) + d, 18 - np.hypot(*d.T) + rng.normal(0, 0.7, 40), 3)
    i, j, _ = r.cells(np.array([(X + 90, Y + 30)]))
    infrared[0, i[0] - 4:i[0] + 5, j[0] - 4:j[0] + 5] = 200
    add(np.column_stack((np.arange(X + 100, X + 120), np.full(20, Y + 121.5))), np.full(20, 9.0), 3)          # a roof's edge
    d = rng.uniform(0, 1, (300, 2)) * (20, 25) + (X + 65, Y + 120)
    add(d, np.full(300, 14.0) + rng.normal(0, 0.05, 300), 3)                # an office newer than the photo, called plants in the cloud
    points = np.concatenate(points)
    maps = {k: [] for k in ("field", "meadow", "park", "sports", "rock", "sand", "mire", "lake", "wide_stream")}
    maps["rock"] = [shapely.box(X + 70, Y + 80, X + 80, Y + 100)]
    seen = np.ones(r.shape, bool)
    s = Survey(r.bounds, points, (photo, seen), (infrared, seen), [shapely.box(X + 100, Y + 100, X + 120, Y + 120)], np.zeros(r.shape, bool), maps,
               np.array([shapely.box(X + 130, Y, X + 150, Y + 150)]), lambda xy: np.zeros(len(xy)), (3,), (1,))
    return s


def feature_file(tmp_path, *rows):
    f = tmp_path / "f.geojson"
    f.write_text(json.dumps(dict(type="FeatureCollection", features=[dict(type="Feature", properties=p, geometry=json.loads(shapely.to_geojson(g))) for g, p in rows])))
    return f


def plant(survey, tmp_path, features=None, **amounts):
    areas = Areas(survey, tmp_path)
    p = Planter(survey, areas, features or Features(), 0.5, dict(forest_density=1, undergrowth=1, reeds=1, meadow=1) | amounts)
    return areas, p, p.all()


def test_forest_and_single_trees(survey, tmp_path):
    areas, planter, plants = plant(survey, tmp_path)
    assert len(areas.rows) >= 1 and all(a["outline"].centroid.x < X + 65 for a in areas.rows)
    single = plants[plants.kind == "trees"]
    lawn = single[single.xy[:, 0] > X + 70]
    assert np.abs(lawn.xy - (X + 90, Y + 30)).max(1).min() < 3 and np.abs(lawn.xy - (X + 90, Y + 60)).max(1).min() < 3
    near = np.argmin(np.hypot(*(lawn.xy - (X + 90, Y + 30)).T))
    assert lawn.species[near] in ("pine", "spruce")
    assert not (lawn.xy[:, 1] > Y + 95).any(), "the edge of a roof became a tree"


def test_no_plant_in_a_building_or_open_water(survey, tmp_path):
    _, _, plants = plant(survey, tmp_path)
    assert not shapely.contains_xy(shapely.box(X + 100, Y + 100, X + 120, Y + 120), *plants.xy.T).any()
    assert not (plants.xy[:, 0] > X + 134).any()


def test_roof_without_footprint_is_no_tree_and_no_building(survey, tmp_path):
    _, _, plants = plant(survey, tmp_path)
    tall = plants.xy[np.isin(plants.kind, ("trees", "forest"))]
    assert not shapely.contains_xy(shapely.box(X + 62, Y + 117, X + 88, Y + 148), *tall.T).any()
    at = np.array([(X + 75, Y + 132)])
    assert survey.raster.at(survey.ignored, at)[0] and not survey.raster.at(survey.built, at)[0]
    assert not survey.ignored[:, :57].any(), "a forest was read as a roof"


def test_ground(survey):
    kind = lambda e, n: survey.raster.at(survey.kind, np.array([(X + e, Y + n)]))[0]
    assert kind(75, 90) in (GROUND["rock"], GROUND["moss"])
    assert kind(90, 45) == GROUND["lawn"]
    assert kind(25, 75) in (GROUND["deciduous"], GROUND["conifer"])


def test_overrides(survey, tmp_path):
    areas, _, before = plant(survey, tmp_path)
    for a in areas.rows:
        (tmp_path / f"{a['id']}.json").write_text(json.dumps(dict(overrides=dict(species=dict(spruce=1), undergrowth=0, density=1.0))))
    _, _, after = plant(survey, tmp_path)
    forest = after[after.kind == "forest"]
    assert set(forest.species) == {"spruce"} and len(forest.xy) < (before.kind == "forest").sum()
    assert not np.isin(after.source, [a["id"] for a in areas.rows])[after.kind == "undergrowth"].any()
    (tmp_path / f"{areas.rows[0]['id']}.json").write_text('{"overrides": {"denstiy": 2}}')
    with pytest.raises(SystemExit, match="denstiy"):
        Areas(survey, tmp_path)


def test_same_result_twice(survey, tmp_path):
    a, b = plant(survey, tmp_path)[2], plant(survey, tmp_path)[2]
    assert np.array_equal(a.xy, b.xy) and np.array_equal(a.species, b.species)


def test_nothing_grows_on_a_court(survey, tmp_path):
    f = Features(feature_file(tmp_path, (shapely.Point(X + 90, Y + 45), dict(kind="court", sport="football", length=40, width=20, angle=0)),
                              (shapely.box(X + 62, Y + 105, X + 72, Y + 110), dict(kind="bed", name="b", plants=dict(shrub_red=2)))))
    _, _, plants = plant(survey, tmp_path, f)
    assert not shapely.contains_xy(f.all[0].area, *plants.xy.T).any()
    red = plants[plants.species == "shrub_red"]
    assert 60 < len(red.xy) <= 100 and shapely.contains_xy(f.all[1].area.buffer(0.2), *red.xy.T).all()


def test_piers_stay_free_of_reeds(survey, tmp_path):
    s = copy.copy(survey)
    s.reeds = np.zeros(survey.raster.shape, bool)
    s.reeds[10:60, 131:149] = True              # a bed that the pier goes through
    s.reeds[100:104, 140:146] = True            # a boat beside the second pier
    s.reeds[130:134, 140:146] = True            # as small, but far from a pier
    row = lambda i: survey.raster.y1 - i - 0.5
    pier = lambda i: (shapely.LineString([(X + 130, row(i)), (X + 149, row(i))]), dict(kind="pier", width=2))
    f = Features(feature_file(tmp_path, pier(35), pier(108)))
    _, _, plants = plant(s, tmp_path, f)
    reeds = plants.xy[plants.species == "reed"]
    assert not shapely.contains_xy(f.all[0].area.buffer(0.3), *reeds.T).any()
    count = lambda a, b: ((reeds[:, 1] < row(a)) & (reeds[:, 1] > row(b))).sum()
    assert count(9, 61) > 50 and count(99, 105) == 0 and count(129, 135) > 0


@pytest.mark.parametrize("half, there", [(1.0, set()), (2.3, {"timber"}), (8.0, {"timber", "painted_red", "metal"})])
def test_playground_only_holds_what_fits(library, tmp_path, half, there):
    f = Features(feature_file(tmp_path, (shapely.box(X - half, Y - half, X + half, Y + half), dict(kind="playground", angle=30))))
    made = []
    mesh = type("M", (), {k: lambda self, material, *a: made.append(material) for k in ("tube", "box", "quad")})()
    f._playground(f.all[0], mesh, None, None, lambda at: np.zeros(len(at)), lambda p: True, None)
    assert set(made) == there


def test_spread_keeps_distance():
    r = Raster((0, 0, 100, 100), 1.0)
    xy = spread(np.argwhere(np.ones(r.shape, bool)), r, 0.04, np.random.default_rng(0))
    gap = shapely.distance(shapely.points(xy)[:, None], shapely.points(xy)[None])
    assert len(xy) > 300 and gap[gap > 0].min() >= 0.72 / 0.2 - 1e-6


def test_drape_follows_the_ground(library):
    ground = np.array([[(0, 0, 0), (10, 0, 1), (0, 10, 0)], [(10, 0, 1), (10, 10, 1), (0, 10, 0)]], float)
    m = Mesh(library, (0, 0))
    m.drape("concrete", shapely.box(2, 2, 8, 8), ground, 0.03)
    p = m.parts((0, 0))[0]
    x, y, z = p.positions.T
    inside = x + (-z) <= 10
    assert np.allclose(y[inside], x[inside] / 10 + 0.03, atol=1e-6)
    assert (p.normals[:, 1] > 0.9).all()
    t = p.positions[p.index].reshape(-1, 3, 3)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert (n[:, 1] > 0).all() and np.isclose(np.linalg.norm(n[:, [0, 2]] * 0 + n[:, 1:2], axis=1).sum() / np.sqrt(2) / 2, 36, atol=0.1)


def test_even_ground_is_never_below():
    rng = np.random.default_rng(0)
    base = lambda xy: 3 + 0.002 * (xy[:, 0] - 50) + 0.1 * np.sin(xy[:, 1])
    flat = Flat(shapely.box(0, 0, 100, 60), base)
    xy = rng.uniform((2, 2), (98, 58), (500, 2))
    assert (flat(xy) - base(xy) > -0.02).all() and (flat(xy) - base(xy)).max() < 0.3


@pytest.mark.parametrize("sport,size", [("tennis", (23.77, 10.97)), ("football", (105, 68)), ("basketball", (28, 15))])
def test_markings_stay_on_the_court(sport, size):
    lines, width = markings(sport, *size)
    assert shapely.box(-size[0] / 2, -size[1] / 2, size[0] / 2, size[1] / 2).buffer(0.01).contains(shapely.union_all(lines))


def test_track_is_400_metres(tmp_path):
    f = Features(feature_file(tmp_path, (shapely.Point(X, Y), dict(kind="track"))))
    assert abs(f.all[0].ring(36.5 + 0.3).exterior.length - 400) < 0.5


def test_wrong_features_are_explained(tmp_path):
    for shape, p, text in ((shapely.Point(0, 0), dict(kind="lake"), "no kind lake"), (shapely.Point(0, 0), dict(kind="fence"), "must be a line"),
                           (shapely.Point(0, 0), dict(kind="track", lane=2), "no setting lane")):
        with pytest.raises(SystemExit, match=text):
            Features(feature_file(tmp_path, (shape, p)))


def test_gltf_round_trip(library, tmp_path):
    model = gltf.read(library.models("linden")[0][1])
    for binary in (False, True):
        f = tmp_path / ("a.glb" if binary else "a.gltf")
        box = gltf.write(f, [model], binary=binary)
        assert np.allclose(box[3:], model.bounds[1], atol=1e-2) and np.allclose(gltf.box_of(f)[1], model.bounds[1], atol=1e-3)
    assert np.array_equal(gltf.read(tmp_path / "a.gltf").parts[1].index, model.parts[1].index)


def test_every_species_has_a_model(library):
    for name, v in library.species.items():
        if "viewer" not in v:
            tall, wide = library.size(library.models(name)[0][1])
            assert 0.3 < tall < 25 and wide > 0.2


def test_own_model_wins(tmp_path):
    import shutil
    shutil.copytree(DATA, tmp_path / "data")
    human = tmp_path / "data/models/human"
    human.mkdir(exist_ok=True)
    generated = DATA / "models/generated"
    for end in (".gltf", ".bin"):
        shutil.copy(generated / f"alder{end}", human / f"linden{end}")
    assert Library(tmp_path / "data").models("linden")[0][1].parent == human


def test_realized_equals_instanced(library, grid, tmp_path):
    p = Plants.make(np.array([(X + 20, Y + 30), (X + 50.5, Y + 70)]), "alder", [10.0, 14.0], "trees", "t", radius=2.0)
    rows = tiles.matrices(p, library, grid.middle((0, 0)), np.array([1.0, 2.0]))["alder"]
    assert np.allclose(rows[:, 9:], [(-55, 1, 45), (-24.5, 2, 5)])
    library.models("alder")
    box = tiles.realized(tmp_path / "r.glb", dict(alder=rows), library, True, False)
    linked = tiles.realized(tmp_path / "l.gltf", dict(alder=rows), library, False, True)
    assert abs(box[4] - 16) < 0.05 and abs(linked[4] - 16) < 0.05
    d = json.loads((tmp_path / "l.gltf").read_text())
    assert len(d["meshes"]) == 1 and len(d["nodes"]) == 2


def test_triangles_keep_holes():
    t, _ = triangles_of(np.array([shapely.box(0, 0, 10, 10).difference(shapely.box(4, 4, 6, 6))]))
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    assert np.isclose((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2, 96)


def test_pool_is_level_and_has_a_rim(tmp_path):
    ring = [(X, Y), (X + 20, Y), (X + 20, Y + 10), (X, Y + 10), (X, Y)]
    f = tmp_path / "f.geojson"
    f.write_text(json.dumps(dict(type="FeatureCollection", features=[dict(type="Feature", properties=dict(kind="pool", rim=1.0), geometry=dict(type="Polygon", coordinates=[ring]))])))
    features = Features([f])
    features.level(lambda xy: 5 + (np.asarray(xy)[:, 0] - X) * 0.05)              # sloping ground
    level = features.flats[0]
    z = level(np.array(ring, float))
    assert np.ptp(z) == 0 and z[0] >= 5.9                                          # one height, not under the ground inside
    assert np.isclose(level.area.area, 22 * 12) and features.no_plants


def test_autumn_photo_tells_reeds_from_water():
    r = Raster((X, Y, X + 150, Y + 150), 1.0)
    maps = {k: [] for k in ("field", "meadow", "park", "sports", "rock", "sand", "mire", "lake", "wide_stream")}
    summer, infrared, autumn = (np.zeros((3, *r.shape), "f4") for _ in range(3))
    summer[:] = np.array((60, 80, 55))[:, None, None]                              # the summer photo shows green everywhere
    infrared[:] = np.array((90, 60, 60))[:, None, None]
    autumn[:] = np.array((40, 48, 70))[:, None, None]                              # dark blue: open water
    autumn[:, :, 60:80] = np.array((150, 125, 90))[:, None, None]                  # dead reeds
    seen = np.ones(r.shape, bool)
    points = np.column_stack((np.random.default_rng(0).uniform((X, Y), (X + 150, Y + 150), (500, 2)), np.zeros(500), np.full(500, 2)))
    sea = np.array([shapely.box(X, Y, X + 150, Y + 150)])
    make = lambda **k: Survey(r.bounds, points, (summer, seen), (infrared, seen), [], np.zeros(r.shape, bool), maps, sea, lambda xy: np.zeros(len(xy)), (3,), (1,), **k)
    before, after = make(), make(autumn=(autumn, seen))
    assert before.reeds[40:60, 20:50].mean() > 0.9
    assert after.reeds[40:60, 63:77].all() and not after.reeds[40:60, 20:50].any() and after.open_water[40:60, 20:50].all()


def test_nothing_grows_on_stairs(tmp_path):
    f = tmp_path / "stairs.geojson"
    line = lambda y: [[X + 10, Y + y, 1], [X + 14, Y + y, 1]]
    rows = [dict(type="Feature", properties=dict(kind=kind, keep=keep), geometry=dict(type="MultiLineString", coordinates=lines))
            for kind, keep, lines in (("stairs", "yes", [line(10), line(16)]), ("stairs", "check", [line(40), line(46)]), ("wall", "yes", [line(60)]))]
    f.write_text(json.dumps(dict(type="FeatureCollection", crs=dict(type="name", properties=dict(name="urn:ogc:def:crs:EPSG::3067")), features=rows)))
    r = Raster((X, Y, X + 150, Y + 150), 1.0)
    on = r.paint(sources.stairs(f, r.bounds))
    assert r.at(on, np.array([(X + 12, Y + 13), (X + 12, Y + 43), (X + 12, Y + 60), (X + 30, Y + 13)]), False).tolist() == [True, False, True, False]
    assert not len(sources.stairs(None, r.bounds))


def nothing():
    return {k: [] for k in sources.MTK_THINGS}


def seen_by(survey, **changes):
    s = copy.copy(survey)
    s.__dict__.update(changes)
    return s


def test_a_fence_by_a_main_road_is_a_noise_barrier_where_the_cloud_shows_it(survey):
    line = lambda y: shapely.LineString([(X + 60, Y + y), (X + 100, Y + y)])
    rng = np.random.default_rng(4)
    wall = np.column_stack((rng.uniform(X + 60, X + 100, 60), rng.normal(Y + 41.5, 0.1, 60), rng.uniform(1, 2.6, 60)))
    path = survey.raster.paint([shapely.box(X + 78, Y, X + 81, Y + 70)])                      # a path goes through both fences
    s = seen_by(survey, standing=wall, hard=path)
    found = mapped.Finder(nothing() | dict(fence=[line(40), line(8)], main_road=[line(60)]), s, []).all()
    kinds = {f.kind for f in found}
    assert kinds == {"noise_barrier", "fence"} and len(found) == 4
    barriers = shapely.union_all([f.shape for f in found if f.kind == "noise_barrier"])
    assert abs(barriers.centroid.y - (Y + 41.5)) < 0.5 and not barriers.intersects(shapely.box(X + 78, Y, X + 81, Y + 70))
    assert all(f.get("height", 0) == 2.5 for f in found if f.kind == "noise_barrier")
    drawn = Features()
    drawn.all = [f for f in found if f.kind == "fence"]
    again = mapped.Finder(nothing() | dict(fence=[line(8)]), s, drawn.all).all()
    assert not again                                                                              # what is drawn by hand wins
    assert not mapped.Finder(nothing() | dict(fence=[line(8)]), s, []).all(["fences"])


def test_a_barrier_stands_across_its_path(survey):
    path = survey.raster.paint([shapely.box(X + 60, Y + 20, X + 120, Y + 23)])
    maps = nothing() | dict(path=[shapely.LineString([(X + 60, Y + 21), (X + 120, Y + 21)])], path_barrier=[shapely.Point(X + 90, Y + 26), shapely.Point(X + 90, Y + 70)])
    (f,) = mapped.Finder(maps, seen_by(survey, hard=path), []).all()                            # the other one is too far from any path
    assert abs(f.shape.y - (Y + 21.5)) < 0.3 and 3 <= f.get("width", 0) <= 4 and abs(np.cos(f.turn)) < 0.01


def test_power_lines_have_wooden_poles_or_pylons_as_high_as_in_the_cloud(survey, library):
    line = shapely.LineString([(X + 10, Y + 10), (X + 140, Y + 10)])
    top = np.array([(X + 60.5, Y + 10.5, 23.4)] * 3)
    s = seen_by(survey, standing=top)
    (low,) = mapped.Finder(nothing() | dict(power_line=[line]), s, []).all()
    assert len(low.shape.coords) == 4 and not low.get("high", True)
    (high,) = mapped.Finder(nothing() | dict(high_voltage=[line], pylon=[shapely.Point(X + 60, Y + 10)]), s, []).all()
    assert high.get("height", 0)[1] == 23.4 and high.get("stands", 0) == [False, True, False]
    features = Features()
    features.all = [low, high]
    features.level(lambda at: np.zeros(len(at)))
    parts = {}
    for box in (shapely.box(X, Y, X + 75, Y + 150), shapely.box(X + 75, Y, X + 150, Y + 150)):
        mesh = Mesh(library, (X, Y))
        features.build(mesh, box, np.empty((0, 3, 3)), lambda at: np.zeros(len(at)), 0.5)
        parts[box] = {k: np.concatenate(v[1]) for k, v in mesh.rows.items()}
    one, two = parts.values()
    assert one["lattice_steel"][:, 2].max() == pytest.approx(23.4, abs=0.2) and "lattice_steel" not in two
    assert "wire_dark" in one and "wire_dark" in two and "pole_wood" in two
    assert one["wire_dark"][:, 2].min() > 5


def test_noise_barrier_goes_down_a_slope_in_steps(tmp_path, library):
    f = Features(feature_file(tmp_path, (shapely.LineString([(X + 10, Y + 10), (X + 40, Y + 10), (X + 40, Y + 30)]), dict(kind="noise_barrier"))))
    slope = lambda at: (np.asarray(at)[:, 0] - X) * 0.1
    f.level(slope)
    mesh = Mesh(library, (X, Y))
    f.build(mesh, shapely.box(X, Y, X + 150, Y + 150), np.empty((0, 3, 3)), slope, 0.5)
    p = np.concatenate(mesh.rows["wood_weathered"][1])
    over = p[:, 2] - slope(p)
    assert 2.4 < over.max() < 3.1 and over.min() < -0.2
    assert p[:, 0].min() > X + 9 and p[:, 1].max() < Y + 31
    corners = street.posts(f.all[0].shape)
    assert np.abs(corners - (X + 40, Y + 10)).max(1).min() < 0.01 and np.linalg.norm(np.diff(corners, axis=0), axis=1).max() < 6.5


def test_kits_face_outwards():
    for kit in (street.path_barrier(3.6), street.pole(9.0), street.pylon(24.0), street.bay(2.5, 0)):
        for p, n, _ in kit.values():
            assert np.isfinite(p).all() and np.allclose(np.linalg.norm(n, axis=1), 1)
    board = street.Kit()
    board.plank("x", (-1, -0.1, 0), (1, 0.1, 1))
    p, n, _ = board.done()["x"]
    assert len(p) == 6 and (np.einsum("ij,ij->i", p.mean(1) - (0, 0, 0.5), n) > 0).all()
    post = street.Kit()
    post.tube("x", [(0, 0, 0), (0, 0, 1)], 0.1)
    p, n, _ = post.done()["x"]
    assert (np.einsum("ij,ij->i", p.mean(1) - (0, 0, 0.5), n) > 0).all()


def test_ditches_and_cliffs_from_roader(survey, library, tmp_path):
    line = [[X + 60 + 2 * i, Y + 30, 1.0 - 0.01 * i] for i in range(20)]
    foot, edge = ([[X + 60 + 2 * i, y, z] for i in range(10)] for y, z in ((Y + 60, 0.0), (Y + 61, 3.0)))
    (tmp_path / "land.json").write_text(json.dumps(dict(ditches=[dict(id="D", line=line, deep=[0.6] * 20, bottom=0.25, bank=1.1, stream=False)], cliffs=[dict(id="B", foot=foot, edge=edge)])))
    f = Features()
    f.ditches, f.cliffs = mapped.read_land(tmp_path)
    _, _, plants = plant(survey, tmp_path / "areas", f)
    assert not shapely.contains_xy(shapely.union_all([f.ditches[0].bed.buffer(-0.2), f.cliffs[0].area.buffer(-1)]), *plants.xy.T).any()
    assert {k for _, k in f.ground()} == {"meadow", "marsh", "moss"}
    mesh = Mesh(library, (X, Y))
    f.ditches[0].water(mesh, lambda p: True, 0.5, lambda at: 1 - 0.01 * (at[:, 0] - X - 60) / 2 + np.maximum(np.abs(at[:, 1] - Y - 30) - 0.25, 0) * 0.55)
    p = np.concatenate(mesh.rows["water"][1])
    assert 0.8 < p[:, 2].min() and p[:, 2].max() < 1.2 and 0.7 < np.ptp(p[:, 1]) < 1.3
    f.cliffs[0].build(mesh, lambda p: True)
    n = np.concatenate(mesh.rows["rock"][2])
    assert n[:, 1].mean() < -0.5                                                                  # it looks away from the high side
    assert mapped.read_land(tmp_path / "none") == ([], [])


def test_forest_types_have_no_border(survey, tmp_path):
    s = seen_by(survey, evergreen=np.full(survey.raster.shape, 0.2, "f4"), maps=survey.maps | dict(conifers=[shapely.Point(X + 28, Y + 10)], deciduous=[shapely.Point(X + 28, Y + 140)]))
    s.hint = s.read_hint()
    _, planter, _ = plant(s, tmp_path)
    rng = np.random.default_rng(0)
    share = [np.isin(planter.forest_species(rng.uniform((X, Y + n), (X + 55, Y + n + 30), (800, 2)), rng), ("pine", "spruce")).mean() for n in (0, 30, 60, 90, 120)]
    assert share[0] > 0.7 > 0.3 > share[-1] and all(0.02 < a - b < 0.35 for a, b in zip(share, share[1:]))


def test_marsh_is_its_own_ground():
    assert GROUND["marsh"] == 11 == json.loads((DATA / "ground.json").read_text(encoding="utf-8"))["marsh"]["slot"]


def test_a_noise_barrier_runs_smoothly_in_a_narrow_strip(survey):
    bend = lambda e: Y + 40 + 6 * np.sin((e - X - 60) / 25)
    line = lambda d, step: shapely.LineString([(e, bend(e) + d) for e in np.arange(X + 60, X + 126, step)])
    road, path = line(-4.8, 2).buffer(4), line(2.6, 2).buffer(1.6)
    s = seen_by(survey, hard=survey.raster.paint([road, path]), standing=np.empty((0, 3)))
    (f,) = mapped.Finder(nothing() | dict(fence=[line(1.8, 6)], main_road=[line(-5, 6)]), s, []).all()
    d = np.diff(street.posts(f.shape), axis=0)
    turn = np.degrees(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))
    assert np.abs(turn).max() < 10 and f.shape.length > 60                                       # no openings and no zigzag
    assert f.shape.intersection(road.buffer(-0.7)).length < 1
