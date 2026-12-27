# Using roader

roader makes roads, sidewalks, kerbs, parking areas, bridges and terrain from road lines, an orthophoto and a sparse point cloud. The result is tiled in the same way as wallroofer's.

```shell
roader -c roader/examples/otaniemi.toml --tile 4_5 roader_output
```

## Install

You need Python 3.11 or newer. Run one of these in the repository's root folder:

```shell
uv tool install --editable ./roader
```

```shell
pip install --editable ./roader
```

If your computer does not find the command, use `python roader/run.py` instead of `roader`.

## Run

```shell
roader [options] -c <config-file> <output-directory>
roader [options] <pointcloud> <orthophoto> <road-lines> <output-directory>
```

- `--tile 4_5` builds one tile. Repeat it for more tiles. Without it, the whole area is built.
- A tile west or south of the origin has a minus sign and needs `=`: `--tile=-5_3`.
- `pointcloud` in the config file can be a list. Each cloud fills the places where the ones before it have no points.
- `texture-area` is the area (west, south, east, north) that one picture of the viewer's terrain texture covers. Give it when the orthophoto is larger than that picture.
- `--jobs 4` builds four tiles at the same time. It has no effect on Windows.
- `roader --help` lists all options. Each one can also be written in the config file.
- `manifest` in the config file points to the viewer's own manifest, because roader reads the tile grid from it. It is never changed.

The whole photo is studied on every run, so that a road looks the same in every tile. That part takes about half a minute for Otaniemi and three minutes for the larger area. Each tile then takes a few seconds.

## What it needs

| Input | Used for |
| --- | --- |
| Point cloud | Heights. Only the ground class is used for terrain. |
| Orthophoto | Widths, sidewalks, parking areas, asphalt or gravel |
| Road lines (MTK tieviiva) | Where the roads are, their class (`LUOKKA`) and level (`VERSUH`) |
| Parking areas (MTK autoliikennealue), optional | Where a parking area is. The photo gives the shape. |
| Building footprints, optional | So that roofs are not taken for paved yards |
| Sea areas (MTK meri), optional: `sea-source` | The ground under the sea is flat, 1.5 m below zero, with a 4 m bank along the shore |
| Point cloud with trees, optional: `tree-source`, `tree-class` | So that a treetop over a road is not taken for a grass island |

A bridge is made where a line has `VERSUH` 1. The road under it has 0 or -1.

## What you get

- `tiles/`: `tXX_YY_paved`, `_unpaved`, `_structures` and `_terrain` as `.gltf`, with shared textures in `tiles/roader_textures/`
- `roads_report.gpkg`: open in QGIS. The layers are `roads`, `parking`, `bridges` and `surfaces`.
- `roads/`: one small file for each road and parking area, for changes made by hand
- `checks.json`: the result of the check that terrain never stands above a road, and the clearances under bridges

In the report, `status` is one of these: "check first", "assumed", "ok" or "set by hand". Each fact also has its source and a confidence from 0 to 1. The limits for "check first" are guesses, so tell if they pick the wrong roads.

## Change one road

Find its `id` in the report, open `roads/<id>.json`, edit `overrides`, and run the tile again. Your changes are kept.

```json
{"id": "E379012_N6673667", "style": null, "overrides": {"width": 7, "sidewalk_left": 2.5, "surface": "asphalt"}}
```

| Key | Meaning |
| --- | --- |
| `width` | Width of the lanes in metres |
| `sidewalk_left`, `sidewalk_right` | Width in metres in the direction the line was drawn, 0 for none |
| `surface` | `asphalt`, `gravel` or any other material |
| `underpass.shape` | `U` (sloped sides) or `rectangular`. Write it in the file of the bridge, not of the road below. |
| `skip` | Parking areas only: `true` leaves it out |
| `outline` | Parking areas only: list of `[x, y]` corner points |

Any other key of a style works too, for example `kerb.surface` or `bridge.column`. `style` can name another style.

## Change all roads

- **Styles** are in `roader/roader/data/styles/`, one file for each kind of road. `classes` lists the MTK classes that use it. Copy a file to add a style.
- **Materials** are listed in `data/textures/materials.json`: the size of the texture in metres and the file (paved, unpaved or structures) it goes to.
- **Textures** are looked up first in `data/textures/human/` and then in `data/textures/generated/`. Put your own `granite_salmon.png` in `human` to replace the generated one.

## How it decides

1. **Edges.** The photo is compared with the colours along the map lines, and each side of a road is followed as one smooth line. Where trees, shadows or cars hide the edge, the visible part continues. Where nothing is visible, the map class gives the width.
2. **Sidewalks.** A sidewalk is made where the photo shows a paler strip along the road, or where a footpath line touches the road. The strip must lead to a footpath somewhere, and there must be no separate footpath next to it. Otherwise it is a worn road edge. On collector roads only the map lines count. If there is grass between them, the footpath stays separate and is not raised.
3. **Islands and slip lanes.** Grass inside a road area is cut out as an island or a median. Near junctions, asphalt that the map lines leave out is added to the road.
4. **Surface.** The highest road classes are always asphalt. For the others the warmth of the colour decides.
5. **Heights.** All roads are solved together from the ground points, so that they are smooth along their length and meet at junctions.
6. **Terrain.** The road areas are cut out of the terrain, and the terrain shares its edge points with them. It can't come through the road, and there is no gap.

## Limits

- The photo can't show kerbs. Their height and width are assumptions from the styles.
- A pale strip on asphalt can be mistaken for a sidewalk, and a sidewalk as dark as the road is not found.
- Paved traffic islands look like the road and are not found, only grass ones.
- Bridge structures are assumed. Only the heights of the roads are measured.
- Parking areas under trees or in deep shadow come out too small.
- The photo and the point cloud can be from different years. Something that was demolished in between can come out as a paved yard.
- There are no road markings or zebra crossings yet.
