"""The shared config file and the area file. The three programs have the same project.py, so it is tested once."""
import json
from pathlib import Path

import numpy as np
import pytest
import shapely

from roader import project
from roader.project import Area, open_area, read_config

BOUNDS = (376592.88, 6671287.60, 380300.88, 6674845.71)


def s(folder, **more):
    return dict(area_file=str(folder / "area.json"), output_directory=str(folder / "out"), **more)


def test_all_programs_have_the_same_file():
    ours = Path(project.__file__)
    for name in ("landcoverer", "wallroofer"):
        other = ours.parents[2] / name / name / "project.py"
        if other.parent.exists():
            assert other.read_text(encoding="utf-8") == ours.read_text(encoding="utf-8")


@pytest.mark.parametrize("size, name", [(200, "3792_66738"), (100, "3793_66739"), (150, "37935_667395"), (1000, "3790_66730")])
def test_a_tile_is_named_by_its_corner(size, name):
    area = Area(3067, size, (0, 0))
    point = np.array((379373.0, 6673956.0))
    key = tuple(area.of(point).tolist())
    assert area.name(key) == name and area.parse([name]) == [key]
    assert area.box(key).contains(shapely.Point(point)) and area.box(key).area == size**2
    assert np.allclose(area.middle(key), shapely.get_coordinates(area.box(key).centroid)[0])


def test_wrong_tile_names_are_explained():
    with pytest.raises(SystemExit, match="is 3792_66738"):
        Area(3067, 200, (0, 0)).parse(["3793_66739"])
    with pytest.raises(SystemExit, match="is not a tile"):
        Area(3067, 200, (0, 0)).parse(["3792"])


def test_the_extent_is_covered_by_whole_tiles(tmp_path):
    area, keys = open_area(s(tmp_path, extent=list(BOUNDS)), 3067, (0, 0, 1, 1))
    x0, y0, x1, y1 = shapely.union_all([area.box(k) for k in keys]).bounds
    assert (x0, y0, x1, y1) == (376400, 6671200, 380400, 6675000) and len(keys) == len(set(keys)) == 20 * 19
    assert area.keys((379200, 6673800, 379400, 6674000)) == [(3792, 66738)]            # the neighbours are only touched


def test_the_area_can_be_extended(tmp_path):
    first, keys = open_area(s(tmp_path, extent=[379200, 6673800, 379600, 6674000]), 3067, BOUNDS)
    first.save(tmp_path / "tiles")
    assert (tmp_path / "area.json").read_text() == (tmp_path / "tiles" / "area.json").read_text()
    more, new = open_area(s(tmp_path, extent=[378900, 6673800, 379300, 6674000]), 3067, BOUNDS)      # to the west
    more.save()
    assert new == [(3788, 66738), (3790, 66738), (3792, 66738)] and more.origin.tolist() == first.origin.tolist()
    assert more.position((3792, 66738)) == first.position((3792, 66738))
    again, every = open_area(s(tmp_path), 3067, BOUNDS)                                # no extent: all of the area file
    assert set(every) == {*keys, *new} == again.tiles


def test_two_programs_add_tiles_at_the_same_time(tmp_path):
    a, _ = open_area(s(tmp_path, extent=[0, 0, 200, 200], origin=[0, 0]), 3067, BOUNDS)
    b, _ = open_area(s(tmp_path, extent=[200, 0, 400, 200], origin=[0, 0]), 3067, BOUNDS)
    a.save()
    b.save()
    assert json.loads((tmp_path / "area.json").read_text())["tiles"] == ["0_0", "2_0"]


def test_a_test_tile_does_not_shrink_a_new_area(tmp_path):
    area, keys = open_area(s(tmp_path, tile=["3792_66738"]), 3067, BOUNDS)
    assert keys == [(3792, 66738)] and len(area.tiles) == 20 * 19


@pytest.mark.parametrize("change", [dict(epsg=25834), dict(tile_size=100), dict(origin=[1, 2])])
def test_what_an_area_file_has_never_changes(tmp_path, change):
    open_area(s(tmp_path), 3067, BOUNDS)[0].save()
    with pytest.raises(SystemExit, match="can't change"):
        open_area(s(tmp_path, **change), 3067, BOUNDS)


@pytest.mark.parametrize("crs, extent, epsg", [
    (3067, list(BOUNDS), 3067), (None, [24.80, 60.16, 24.86, 60.19], 25835), (25832, [500000, 5000000, 501000, 5001000], 25832),
    (None, [-74.02, 40.70, -73.93, 40.80], 32618), (None, [151.1, -33.9, 151.3, -33.8], 32756), (3879, [25490000, 6672000, 25491000, 6673000], 25835)])
def test_usual_projection(tmp_path, crs, extent, epsg):
    assert project.usual_epsg(crs, extent) == epsg


def test_an_extent_in_degrees_is_covered(tmp_path):
    area, keys = open_area(s(tmp_path, extent=[24.80, 60.18, 24.83, 60.19]), 3067, BOUNDS)
    assert area.epsg == 3067 and 9 * 6 <= len(keys) <= 12 * 8


def test_data_in_another_projection_is_refused():
    area = Area(3067, 200, (0, 0))
    area.check("photo", 25835)                                                         # the same thing under another number
    area.check("photo", None)
    with pytest.raises(SystemExit, match="Convert the data"):
        area.check("photo", 3879)


CONFIG = """
[area]
area-file = "areas/here.json"
extent = [1, 2, 3, 4]
[data]
point-cloud = "all.laz"
buildings = "footprints.gpkg"
map = ["a.gpkg"]
roads = "roads.gpkg"
[fields]
road-class = "KIND"
[point-classes]
ground = 8
[output]
roader = "out_r"
landcoverer = "out_l"
[roader]
point-cloud = ["sharp.laz", "all.laz"]
no-marks = true
[roader.point-classes]
trees = [3]
[wallroofer.fields]
road-class = "OTHER"
"""


def config(tmp_path, text):
    (tmp_path / "c.toml").write_text(text, encoding="utf-8")
    return tmp_path / "c.toml"


def test_one_config_for_all(tmp_path):
    file = config(tmp_path, CONFIG)
    r, l, w = (read_config(file, p, {"no_marks"}) for p in ("roader", "landcoverer", "wallroofer"))
    assert r["pointcloud"] == ["sharp.laz", "all.laz"] and l["pointcloud"] == w["clouds"] == "all.laz"
    assert r["polygon_source"] == w["polygon_source"] == l["building_source"] == "footprints.gpkg"
    assert r["grnd_class"] == l["grnd_class"] == w["grnd_class"] == 8 and r["tree_class"] == [3] and "veg_class" not in l
    assert r["road_class"] == "KIND" and w["road_attribute"] == "OTHER" and "map_source" not in w
    assert r["output_directory"] == "out_r" and l["roader_output"] == "out_r" and "roader_output" not in r and "output_directory" not in w
    assert r["no_marks"] and all(v["area_file"] == "areas/here.json" and v["extent"] == [1, 2, 3, 4] for v in (r, l, w))


@pytest.mark.parametrize("text, message", [("[input]\na = 1", "old kind"), ("[data]\nroad = 1", "unknown key road "), ("[things]", "unknown section"), ("a = 1", "inside a section"),
                                           ("[roader]\nplants = 1", "unknown key plants"), ("[roader.fields]\nbuilding-year = 'a'", "does not read"), ("[output]\nx = 'a'", "unknown key x"), ("[data", "cannot read")])
def test_mistakes_in_the_config_are_explained(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_config(config(tmp_path, text), "roader", {"no_marks"})
