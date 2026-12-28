# Using wallroofer, roader and landcoverer

You can use it by providing each parameter by hand or from a config file ending in .toml.
For an example see wallroofer/examples/otaniemi.toml. To make one for your own area, see [Make your own config file](#make-your-own-config-file).

Usage e.g.
````shell
wallroofer -c wallroofer/examples/otaniemi.toml wallroofer_output_v1
roader -c roader/examples/otaniemi.toml roader_output_v1
landcoverer -c landcoverer/examples/otaniemi.toml landcoverer_output_v1
````

| Command | Makes |
|---|---|
| `wallroofer` | Buildings |
| `roader` | Roads, sidewalks, parking areas, bridges and the terrain |
| `landcoverer` | Trees and other plants, ground textures, water, sports fields |

Run the commands in the repository's root folder. Each one builds the whole area; add for example `--tile 4_5` to build only one tile.

Run `roader` before `landcoverer`, because the plants stand on roader's terrain. `landcoverer` reads it from the folder that `terrain-tiles` names in its config file, so copy roader's new tiles there first.

## Install

You need Python 3.11 or newer. Run one of these in the repository's root folder:

```shell
uv tool install --editable ./wallroofer
```

```shell
pip install --editable ./wallroofer
```

Both give you the command `wallroofer`. With `--editable`, changes you make to the styles and textures in the repository apply on the next run.

roader and landcoverer are installed the same way: write `./roader` or `./landcoverer` instead of `./wallroofer`.

The original roofer keeps its own command, `roofer`, so you can have both installed.

> If your computer does not find the command `wallroofer`, Python's `Scripts` folder is not on the PATH. `python wallroofer/run.py` in the repository's root folder starts the same program. `python roader/run.py` and `python landcoverer/run.py` do the same for the other two.

## Run

The first parts are about wallroofer. The others follow under [What roader needs](#what-roader-needs) and [What landcoverer needs](#what-landcoverer-needs).

The arguments are in the same order as in roofer:

```shell
wallroofer [options] <pointcloud-path>... <polygon-source> <output-directory>
wallroofer [options] -c <config-file> <output-directory>
```

For the Otaniemi test data:

```shell
wallroofer -c wallroofer/examples/otaniemi.toml --tile 4_5 output     # one 150 m tile
wallroofer -c wallroofer/examples/otaniemi.toml output                # everything
```

If a building cannot be built, for example because of a mistake in its file, it is left out and the run continues. The last lines of the output list the buildings that were left out, and the reason is in the report.

If a run stops midway, start it again with the same command. It builds everything again from the start, so no tile is left from the interrupted run. Your edits in `buildings` are kept.

Your edits to single buildings are in `buildings` inside the output folder. To use them in a new output folder, copy `buildings` there first.

For a denser point cloud there is `wallroofer/examples/otaniemi_dense.toml`. It uses the merged 2008 and 2013 cloud, which shows roof shapes such as domes, but also the buildings as they were in 2013. Use a separate output folder for it, and copy `buildings` there first:

```shell
wallroofer -c wallroofer/examples/otaniemi_dense.toml output_dense
```

### What wallroofer needs

| Input | Needed? | What it is used for |
|---|---|---|
| Point cloud (.las, .laz or a folder) | yes | Building points (class 6) for roofs, ground points (class 2) for the ground height |
| Footprints (.gpkg or similar) | yes | The outline of each building |
| `--use-source` | recommended | Building use class. Use the building polygons of the Finnish Topographic Database (MTK), attribute `LUOKKA` |
| `--year-attribute`, `--purpose-attribute` | automatic with Espoo's footprints | Year of completion and purpose code of each building, from the footprint file. They choose doors of the right period. Default: `VALMISTUNUTYYYYMMDD` and `KAYTTOTARKOITUS_KOODI`, if the file has them |
| `--floors-attribute` | automatic with Espoo's footprints | Number of floors of each building, from the footprint file. Default: `KERROSLUKU`, if the file has it |
| `--door-source` | optional | Points where a map shows a door, made with `tools/door_spots.py`, see [doors](#doors-in-the-right-places) |
| `--road-source` | optional | Entrances face a nearby road. Highways are ignored |
| `--passage-source` | optional | [Openings for roads](#roads-through-buildings) that run inside buildings, for example the `passages.geojson` that roader writes. Can be repeated |
| `--stairs-source` | optional | The list of [outdoor stairs](#outdoor-stairs). wallroofer draws those that touch a building |
| `--manifest` and `--map-origin` | for tapio-ota-viewer | The viewer's tile grid and terrain. The map origin is `crs x` and `crs y` of the Blender scene |
| `--scans` | optional | The viewer's `tiles/models.json`. Buildings that are at least half inside a scan go into a file of their own, `swap_<scan>_buildings.gltf`, which the viewer hides while the scan shows |
| `--own-model` | optional | Your own model or scan and its control points, see [below](#your-own-model-instead-of-a-generated-building) |

All layers are converted to the coordinate system of the footprints. The point cloud must already be in it.

### Useful options of wallroofer

| Option | Meaning |
|---|---|
| `--tile 4_5` | Build only this tile. Can be repeated |
| `--box XMIN YMIN XMAX YMAX` | Build every tile that this area touches |
| `--tilesize 150` | Tile size in metres, when there is no manifest |
| `--filter "..."` | Select footprints with a WHERE clause. A tile then contains only the selected buildings |
| `--id-attribute NAME` | Use this footprint attribute as the building id. By default the id is made from the location |
| `--bld-class`, `--grnd-class` | Point classes, if yours are not 6 and 2 |
| `--highway-class 12112` | Road classes that count as highways. Can be repeated. Default: MTK `LUOKKA` 12111 and 12112. Use `--road-attribute` if the class is in another attribute |
| `--terrain` | Also write a simple ground surface next to each tile, for previews. Roads are coloured. It is not added to the manifest |
| `--library FOLDER` | Another folder of styles, rules and textures |
| `-j 4` | Number of worker processes |

`wallroofer --help` lists them all. In the config file they have the same names without the dashes in front; see [otaniemi.toml](../wallroofer/examples/otaniemi.toml). The command line wins over the config file.

Roofer's own reconstruction options, such as `--lod22` or `--complexity-factor`, do not exist here.

### What roader needs

```shell
roader [options] -c <config-file> <output-directory>
roader [options] <pointcloud> <orthophoto> <road-lines> <output-directory>
```

| Input | Needed? | What it is used for |
|---|---|---|
| `pointcloud` | yes | Heights. Only ground points (class 2) are used for the terrain |
| `orthophoto` | yes | Widths, sidewalks, parking areas, asphalt or gravel |
| `road-source` (MTK tieviiva) | yes | Where the roads are, their class (`LUOKKA`) and level (`VERSUH`). A bridge is made where `VERSUH` is 1; the road under it has 0 or -1 |
| `parking-source` (MTK autoliikennealue) | recommended | Where a parking area is. The photo gives its shape |
| `polygon-source` (footprints) | recommended | Roofs are not taken for paved yards, houses get driveways and yards, and roads that run inside a building get an opening |
| `detail-source` | recommended | A sharp photo, with pixels of 0.3 m or less, for zebra crossings, lane markings and the lines between parking spots. A file, a folder with the map sheets (.tif) of one photo, or a list of these, best first. Default: the orthophoto, if it is sharp enough. Without a sharp photo only traffic islands are made |
| `shade-source` | optional | A list of orthophotos of other years, whose shadows fall elsewhere. They are used only to see what lies in the shade of the main photo, beside parking areas and yards |
| `yard-source` | optional | [Yards drawn by hand](#yards-drawn-by-hand), each with the surface asphalt, gravel or none. They win over the photo. Asphalt and gravel yards also need `polygon-source` |
| `leave-source` | optional | A list of landcoverer's features files. Their surfaces, playgrounds, pools, allotments and flower beds are not taken for parking areas or yards |
| `sea-source` (MTK meri) | optional | The ground under the sea is flat, 1.5 m below zero, with a 4 m bank along the shore. Tiles on open sea are made too |
| `map-source` (MTK virtavesikapea, luiska, jyrkanne) | optional | Ditches, streams, embankments and cliffs. The ground is shaped to them, and a ditch goes into a pipe under roads, yards and buildings. One file or a list |
| `stairs-source` | optional | The list of [outdoor stairs](#outdoor-stairs) and retaining walls. The ground is shaped to all of them, and those on paths are drawn |
| `tree-source` and `tree-class` | optional | A treetop over a road is not taken for a grass island |

The whole photo is studied on every run, so that a road looks the same in every tile. How long that takes depends on the area and the photos: with a sharp photo of Otaniemi, Tapiola and Keilaniemi, several minutes. Each tile then takes a few seconds. With `--tile`, only the parking areas near the chosen tiles get their final shape and parking spots.

Three options leave something out. In the config file they are written as `no-yards = true`:

| Option | What is left out |
|---|---|
| `--no-yards` | Driveways and yards |
| `--no-new-paths` | Paths that only the photo shows, not the map |
| `--no-marks` | Zebra crossings, lane markings and the lines between parking spots. The other half of a divided street that is found from a zebra crossing is left out too |

A tile west or south of the origin has a minus sign and needs `=`: `--tile=-5_3`. This is the same in all three programs.

### What landcoverer needs

```shell
landcoverer [options] -c <config-file> <output-directory>
```

| Input | Needed? | What it is used for |
|---|---|---|
| `pointcloud` | yes | Tree heights and places. Needs ground points (class 2) and vegetation (3, 4 or 5) |
| `orthophoto` | yes | Colours in summer. It wins over the point cloud when the two disagree |
| `terrain-tiles` | yes | roader's tiles. Plants stand on this ground. Where a tile is missing, the point cloud is used |
| `manifest` and `map-origin` | yes | The tile grid |
| `building-source` | recommended | Footprints. Only they decide what is a building. Where the point cloud has a roof without a footprint, the cloud is ignored and the photo decides what grows there |
| `infrared` | recommended | A false colour photo from before the leaves came out: what is bright then is evergreen |
| `autumn` | optional | A colour map made from photos taken after the leaves fell. It tells dead reeds from open water, and evergreen trees better than `infrared` alone. `autumn-sun` is the direction and height of the sun in those photos, in degrees; it is used to find shadows |
| `map-source` | recommended | MTK files: parks, meadows, fields, marsh, bare rock, sand, lakes, forest types, and the things in the next row. The class numbers decide, so any year works, but the oldest ones lack some layers: 2005 has no fences |
| `leave-out` | optional | A list of things that are not taken from `map-source`: `fences`, `pools`, `path-barriers`, `power-lines` |
| `sea-source` | optional | The sea as areas. Use the same file as in roader |
| `stairs-source` | optional | The same list as in roader. Nothing grows on the stairs |
| `features` | optional | Sports fields, flower beds and other things [drawn on the map](#draw-things-on-the-map) |
| `scans` | optional | The viewer's `models.json`: plants under a scan go to files of their own and hide with it |

The whole area is always read first, about half a minute to a minute for Otaniemi, so that neighbouring tiles agree. One tile then takes about a second.

`plants` in the config file, or `--plants`, chooses how plants are written:

- `instanced`: lists of places, where the viewer repeats one mesh for each model. Use this for tapio-ota-viewer.
- `linked`: glTF files that keep one mesh for each model and repeat it with nodes. Good for Blender.
- `realized`: every plant as real geometry in one mesh. The files are large: a tile with 200 trees takes about 60 MB.

`format = "glb"` packs textures and geometry into one file for each tile and class.

[tapiola_otaniemi_keilaniemi.toml](../landcoverer/examples/tapiola_otaniemi_keilaniemi.toml) is an example with all of these inputs. If your autumn photos are oblique, `landcoverer/tools/make_leafless_map.py` joins them into one map for `autumn`. It needs a file that says where each photo was taken, like [oblique_2008_cameras.json](../landcoverer/examples/oblique_2008_cameras.json):

```shell
python landcoverer/tools/make_leafless_map.py landcoverer/examples/tapiola_otaniemi_keilaniemi.toml landcoverer/examples/oblique_2008_cameras.json PHOTO_FOLDER testdata/leafless_2008.tif
```

## Make your own config file

Each program reads its own `.toml` file, because a program stops when it finds a setting it does not know. For one area you therefore make up to three files. Keep them together, for example in `my_area/`.

1. Copy the templates below into `my_area/wallroofer.toml`, `my_area/roader.toml` and `my_area/landcoverer.toml`.
2. Change the paths to your own files. Lines that start with `#` are optional: remove the `#` to use one.
3. Try one tile first, in a new output folder. Look at the report in QGIS before you run the whole area.

   ```shell
   roader -c my_area/roader.toml --tile 1_1 my_output_roads
   ```

The finished examples for Otaniemi are [wallroofer/examples/otaniemi.toml](../wallroofer/examples/otaniemi.toml), [roader/examples/otaniemi.toml](../roader/examples/otaniemi.toml) and [landcoverer/examples/otaniemi.toml](../landcoverer/examples/otaniemi.toml).

### Which file goes where

| Your file | wallroofer | roader | landcoverer |
|---|---|---|---|
| Point cloud (.las, .laz or a folder) | **`[[input.pointclouds]]`** | **`pointcloud`** | **`pointcloud`** |
| Orthophoto in summer (GeoTIFF) | | **`orthophoto`** | **`orthophoto`** |
| Sharp orthophoto, pixels of 0.3 m or less | | `detail-source` | |
| Orthophotos of other years | | `shade-source` | |
| Building footprints | **`polygon-source`** | `polygon-source` | `building-source` |
| Road lines (MTK tieviiva) | `road-source` | **`road-source`** | |
| Places of doors (from `tools/door_spots.py`) | `door-source` | | |
| Building use (MTK buildings) | `use-source` | | |
| Parking areas (MTK autoliikennealue) | | `parking-source` | |
| Sea areas (MTK meri) | | `sea-source` | `sea-source` |
| Outdoor stairs and retaining walls (GeoJSON) | `stairs-source` | `stairs-source` | `stairs-source` |
| Ditches, embankments, cliffs (MTK) | | `map-source` | |
| Yards drawn by hand (GeoJSON) | | `yard-source` | |
| Sports fields, flower beds and other drawn things (GeoJSON) | | `leave-source` | `features` |
| Openings through buildings (`passages.geojson` from roader) | `passage-source` | | |
| Parks, marsh, rock, lakes, fences, pools, power lines (MTK) | | | `map-source` |
| False colour photo without leaves | | | `infrared` |
| Colour photo from late autumn, as a map | | | `autumn` |
| roader's finished tiles | | | **`terrain-tiles`** |
| The tile grid | `manifest`, `map-origin` | `manifest`, `map-origin` | **`manifest`**, **`map-origin`** |

The ones in bold are required. MTK is the topographic database of the National Land Survey of Finland.

The area comes from your files: wallroofer builds every footprint, and roader and landcoverer cover the area of the orthophoto.

Use the same coordinate system in all files. ETRS-TM35FIN (EPSG:3067) is the safest choice, and landcoverer works only in it. Point clouds are never converted.

### How to write the file

- Paths are relative to the folder you run the command in, not to the `.toml` file.
- Write paths with `/`, also on Windows: `"C:/data/points.laz"`. A single `\` inside `"…"` is an error.
- Text goes in quotes. Numbers and `true` or `false` do not. Lists go in brackets: `[379373, 6673956]`.
- Every option in `--help` works in the file without the dashes in front: `--grnd-class 2` becomes `grnd-class = 2`. An option that can be repeated becomes a list: `tile = ["4_5", "4_6"]`.
- The command line wins over the file.
- The output folder is normally given on the command line.

### Template: wallroofer.toml

```toml
# wallroofer -c my_area/wallroofer.toml --tile 1_1 my_output_buildings

[input]
polygon-source = "my_area/footprints.gpkg"          # required: building outlines
use-source = "my_area/mtk_buildings.gpkg"           # recommended: what each building is used for
road-source = "my_area/mtk_roads.gpkg"              # entrances face a nearby road
# stairs-source = "my_area/stairs.geojson"          # stairs that touch a building; the same file as in roader.toml
# door-source = "my_area/doors.gpkg"                # where a map shows doors, from tools/door_spots.py
# passage-source = "my_output_roads/passages.geojson" # openings where a road runs through a building; run roader first
# scans = "../viewer/tiles/models.json"             # the viewer hides the buildings under these scans

# use-attribute = "LUOKKA"                          # the attribute with the use class
# road-attribute = "LUOKKA"                         # the attribute with the road class
# highway-class = [12111, 12112]                    # road classes that are ignored when entrances are placed
# year-attribute = "year"                           # year of completion, in the footprint file; for doors of the right period
# purpose-attribute = "purpose"                     # purpose code, in the footprint file
# floors-attribute = "floors"                       # number of floors, in the footprint file
# id-attribute = "my_id"                            # default: the id is made from the location
# filter = "height > 3"                             # build only these footprints
# bld-class = 6                                     # point class of buildings
# grnd-class = 2                                    # point class of the ground

[[input.pointclouds]]
source = ["my_area/points.laz"]                     # required: files or folders

# Your own model instead of a generated building. Repeat the block for each model.
# [[input.own-model]]
# file = "my_area/town_hall.glb"
# points = "my_area/town_hall_gcp.csv"              # at least 3 control points

[output]
# manifest = "my_output_roads/tiles/manifest.json"  # the tile grid; see "The tile grid" below
# map-origin = [378300, 6672900]                    # required with manifest
# tilesize = 150                                    # metres; only without a manifest
```

### Template: roader.toml

```toml
# roader -c my_area/roader.toml --tile 1_1 my_output_roads

[input]
pointcloud = "my_area/points.laz"                   # required: needs ground points
orthophoto = "my_area/orthophoto.tif"               # required: its area is the area that is built
road-source = "my_area/mtk_roads.gpkg"              # required: road lines
parking-source = "my_area/mtk_parking.gpkg"         # where parking areas are; the photo gives their shape
polygon-source = "my_area/footprints.gpkg"          # so that roofs are not taken for yards, and houses get driveways

# detail-source = "my_area/orthophoto_sharp"        # crossings, lane markings, parking spots; a file, a folder of map sheets, or a list
# shade-source = ["my_area/orthophoto_2009.tif"]    # photos of other years, to see what lies in the shade
# yard-source = "my_area/yards.geojson"             # yards drawn by hand: asphalt, gravel or none; see "Yards drawn by hand"
# leave-source = ["my_area/features.geojson"]       # the same files as features in landcoverer.toml
# no-yards = true                                   # leave out driveways and yards
# no-new-paths = true                               # leave out paths that only the photo shows
# no-marks = true                                   # leave out crossings, lane markings and parking spot lines

# sea-source = "my_area/mtk_sea.gpkg"               # makes the ground under the sea flat
# map-source = "my_area/mtk_terrain.gpkg"           # ditches, streams, embankments and cliffs; one file or a list
# stairs-source = "my_area/stairs.geojson"          # outdoor stairs and retaining walls; see "Outdoor stairs"
# tree-source = "my_area/points.laz"                # so that a treetop over a road is not taken for a grass island
# tree-class = [3, 4, 5]                            # point classes of trees
# road-class = "LUOKKA"                             # the attribute with the MTK road class
# level = "VERSUH"                                  # the attribute with the level: -1 under, 0 ground, 1 bridge
# bld-class = 6                                     # point class of buildings
# grnd-class = 2                                    # point class of the ground

[output]
# manifest = "../viewer/tiles/manifest.json"        # the tile grid; see "The tile grid" below
# map-origin = [378300, 6672900]                    # required with manifest
# tilesize = 150                                    # metres; only without a manifest
# texture-area = [378400, 6673000, 380300, 6674800] # west, south, east, north of the viewer's ground texture; default: the photo's area
# jobs = 4                                          # tiles built at the same time; no effect on Windows
```

`pointcloud` can also be a list, best cloud first: `pointcloud = ["new.laz", "old.laz"]`. Each cloud fills only the places where the ones before it have no points.

### Template: landcoverer.toml

```toml
# landcoverer -c my_area/landcoverer.toml --tile 1_1 my_output_plants

[input]
pointcloud = "my_area/points.laz"                   # required: needs ground and vegetation points
orthophoto = "my_area/orthophoto.tif"               # required: its area is the area that is built
terrain-tiles = "my_output_roads/tiles"             # required: roader's result; plants stand on this ground
building-source = "my_area/footprints.gpkg"         # nothing grows inside these
# infrared = "my_area/infrared.tif"                 # false colour, before the leaves come out; without it or autumn every tree is deciduous
# autumn = "my_area/leafless.tif"                   # colour, after the leaves fell; helps with reeds and evergreens
# autumn-sun = [164, 12.5]                          # direction and height of the sun in the autumn photo, degrees
# map-source = ["my_area/mtk_terrain.gpkg", "my_area/mtk_water.gpkg"]   # parks, marsh, rock, lakes, forest types, fences, pools, power lines
# leave-out = ["fences"]                            # not taken from the map: fences, pools, path-barriers, power-lines
# sea-source = "my_area/mtk_sea.gpkg"               # the same file as in roader.toml
# stairs-source = "my_area/stairs.geojson"          # nothing grows on these; the same file as in roader.toml
# features = "my_area/features.geojson"             # sports fields, flower beds, piers; one file or a list; see "Draw things on the map"
# scans = "../viewer/tiles/models.json"             # plants under these are hidden with the scan
# viewer-species = "../viewer/tiles/species"        # the viewer's own plant models
# grnd-class = 2                                    # point class of the ground
# veg-class = [3, 4, 5]                             # point classes of trees
# low-class = [1]                                   # point classes in which low bushes are looked for

[output]
manifest = "my_output_roads/tiles/manifest.json"    # required: the tile grid; see "The tile grid" below
map-origin = [378300, 6672900]                      # required
plants = "instanced"                                # or "linked" or "realized"
format = "gltf"                                     # or "glb"

[amounts]                                           # 1 = as read, 0 = none, 2 = twice as many
forest-density = 1.0
undergrowth = 1.0
reeds = 1.0
meadow = 1.0
water-level = 0.5                                   # height of the sea in metres
```

### The tile grid

All three programs must use the same grid, or the tiles do not line up. `manifest` is a file that describes the grid, and `map-origin` is the place on the map (east, north) that is 0, 0 in the 3D scene. A manifest in the config file is only read, never changed.

**With tapio-ota-viewer:** use the viewer's `tiles/manifest.json` in all three files. `map-origin` is `crs x` and `crs y` of the Blender scene.

**Without the viewer:** let roader make the grid.

1. Run roader without `manifest` and `map-origin`.
2. Open `my_output_roads/tiles/manifest.json` in a text editor and copy the two numbers of `map_origin`.
3. Write them as `map-origin` in `wallroofer.toml` and `landcoverer.toml`, and use that `manifest.json` as their `manifest`.

Tile `1_1` is the second tile from the west and the second from the south in a grid that roader has made. To find the tile of a place, subtract `map-origin` from its coordinates, divide by the tile size and round down: E 379000, N 6673500 with the origin above is (700 / 150, 600 / 150), so tile `4_4`. With the viewer's manifest, subtract its `grid_origin` too.

### If the program stops

| Message | What to do |
|---|---|
| `unknown key … in [input]` | A typing mistake, or the setting belongs to another program. `--help` lists the right names |
| `unknown section` | The sections are `[input]` and `[output]`, and in landcoverer also `[amounts]` |
| `… does not exist` | Check the path. It starts from the folder you run the command in |
| `cannot read …` | The file is not valid TOML. Often a `\` in a path or a missing quote; the message gives the line |
| `--manifest also needs --map-origin` | Add `map-origin` |
| `no ground points` | The ground has another class in your point cloud. Set `grnd-class` |
| `no data in the selected area` or `no buildings in the selected area` | The tile is outside your data. Check the number, or run without `--tile` |
| `have no attribute LUOKKA` | Your map file has another name for it. Set `road-class` in roader or `use-attribute` in wallroofer |

If roader warns that no style lists a road class, those roads are left out. Add the class number to `classes` in one of the files in [roader/roader/data/styles](../roader/roader/data/styles).

## The result

### Buildings

| In the output folder | Contents |
|---|---|
| `tiles/t04_05_buildings.gltf` and `.bin` | One tile of buildings |
| `tiles/t04_05_terrain_preview.gltf` and `.bin` | Only with `--terrain`: the ground of that tile. Open it together with the buildings; both have the same origin |
| `tiles/wallroofer_textures/` | Textures shared by all tiles |
| `tiles/swap_<scan>_buildings.gltf` and `.bin` | With `--scans` or own models: the buildings under a scan or model |
| `tiles/models.json` and `tiles/models/` | Only with own models: where they are, and the models |
| `tiles/manifest.json` | The list of the building tiles, with their positions and sizes. With `--tile`, tiles from earlier runs in the same folder stay in it |
| `buildings/*.json` | One small specification per building, which you can edit |
| `report.gpkg` | The same report as map layers for QGIS, see below |
| `report.json` | What was measured and what was assumed for each building, and which way the entrance faces |

To see the buildings in tapio-ota-viewer, copy the contents of `tiles` into the viewer's `tiles_wallroofer` folder. Do not copy them into the viewer's `tiles` folder: `manifest.json` there lists the terrain, trees and scans too, and this one has only buildings. In PowerShell, from the repository's root folder:

```shell
robocopy output\tiles ..\Godot_projects\tapio-ota-viewer\tiles_wallroofer /E
```

### The report on buildings in QGIS

Drag `report.gpkg` into QGIS. It has two layers, already coloured:

- `buildings`: one footprint per building, coloured by `status`. Red means "check first", and `why` gives the reason: the roof fits the points badly, a roof was measured too close to the ground, the style is a weak guess, or the entrance faces a highway. Orange means that the roof is partly or fully assumed because there were few points or none. Green means that the roof fits the points. Purple means that the building was left out because of an error, which is in `why`. `assumed` lists what was not measured, `edited` marks buildings you have changed, and `file` is the file to edit.
- `roof_parts`: every roof part with its shape, pitch, heights and fit.

Green says nothing about windows, doors and colours. They are always assumed unless you set them. Each run replaces the report, and it covers only the tiles of that run. Close the layers in QGIS before running again.

### Roads and terrain

| In roader's output folder | Contents |
|---|---|
| `tiles/t04_05_paved`, `_unpaved`, `_structures` and `_terrain`, as `.gltf` and `.bin` | One tile. `structures` has the kerbs, the bridges and the painted markings |
| `tiles/roader_textures/` | Textures shared by all tiles |
| `tiles/manifest.json` | The list of the tiles |
| `roads/*.json` | One small file for each road, parking area and yard, which you can edit |
| `passages.geojson` | Only with `polygon-source`: the openings where [roads run through buildings](#roads-through-buildings), for wallroofer's `passage-source`. It covers the tiles of that run. `kind` is `passage` (an area with `clear`, `floor`, `top`, `name` and `source`) or `pillar` (a point with `radius`, `name` and `source`) |
| `roads_report.gpkg` | The report for QGIS, with the layers `roads`, `parking`, `bridges`, `surfaces`, `islands` and `markings` |
| `checks.json` | The check that terrain never stands above a road, and the clearances under bridges |

In the report, `status` is "check first", "assumed", "ok" or "set by hand". Each fact also has its source and a confidence from 0 to 1. The limits for "check first" are guesses.

In the layer `roads`, `line_source` says whether the line comes from the `map` or the `photo`. The lines between parking spots are in `markings` as the kind `parking spots`. Their source is "shape of the lot", because they are laid out by a rule and not read from the photo. Ids that start with P are parking areas, and those that start with Y are yards.

If wallroofer uses `passage-source`, run roader for the whole area before wallroofer, and check that the path names the output folder of that run.

For tapio-ota-viewer, copy the contents of `tiles` into the viewer's `tiles_roader` folder:

```shell
robocopy roader_output_v1\tiles ..\Godot_projects\tapio-ota-viewer\tiles_roader /E
```

### Plants, ground and water

| In landcoverer's output folder | Contents |
|---|---|
| `tiles/t04_05_trees`, `_forest` and `_undergrowth` | Plants: single trees; trees of forest areas; bushes, saplings, reeds, meadow plants and flower beds |
| `tiles/t04_05_landcover` | Models: tracks, courts, piers, fences, noise barriers, power lines, cliffs and so on |
| `tiles/t04_05_water` | The sea at `water-level`, and lakes, streams and ditches on their own ground |
| `tiles/ground.png` | One map of the ground for the whole area. Each pixel is the number of a texture slot, 1 to 11 |
| `tiles/manifest.json` | The list of the tiles |
| `areas/*.json` | One small file for each forest area, which you can edit |
| `landcover_report.gpkg` | The report for QGIS: forest areas (what to check first, and why), trees by species, kinds of ground, and the features from the files and the map |

For tapio-ota-viewer, copy the contents of `tiles` into the viewer's `tiles_landcoverer` folder. In the viewer, **V** changes between the old trees and landcoverer's.

```shell
robocopy landcoverer_output_v1\tiles ..\Godot_projects\tapio-ota-viewer\tiles_landcoverer /E
```

## Changing the result

### One building

Open its file in `buildings`. The id in `report.json` contains the building's coordinates, which helps you find it on a map.

```json
{
 "id": "E379017_N6673790",
 "style": "03_omakotitalo_1990",
 "overrides": {"parts.0.wall": "brick_yellow", "parts.0.roof.material": "metal_red"},
 "suggested_style": "02_omakotitalo_1970"
}
```

`style` is the name of a file in the styles folder. `overrides` changes single values of that style. Run the command again with the same output folder and your changes are kept. Delete the file to go back to the automatic choice.

Red plank walls get white windows and doors. To keep the style's own colours in one building, add `"parts.0.frames_by_wall": false` to its `overrides`.

Window frames follow the style. To change them in one building, set `"parts.0.frames"` to `white`, `brown`, `dark` (dark grey), `red` or `blue` (dark blue).

Doors follow the building's year and purpose; see [door_rules.json](../wallroofer/wallroofer/data/door_rules.json). If the register is wrong, add `"year": 1955` to the building's file, beside `style`, or `"purpose"` with a code or one of `home`, `flats`, `public` and `outbuilding`. To choose the door yourself, set `"site.entrance.type"` to a door type from `openings.json`: `oak_glass` and `oak_glass_double` (1950s), `oak_planks`, `white_planks`, `metal_brown` and `metal_brown_double` (1970s), `garage_planks`, `garage_dark_wood`. The types `wood`, `glass`, `steel` and `garage` are the general ones that the rules replace.

If a building gets the wrong number of floors, add `"floors": 4` to its file, beside `style`.

To leave a building out, for example one that was built later than the time you model, add `"leave_out": true` to its file.

Buildings that share a wall get the same wall material. They follow the largest of them, or the ones whose wall or style you have set: those keep their own wall, and the buildings joined to them follow. To give one of them another material, set its `"parts.0.wall"`. `wall_from` in `report.json` and in the QGIS layer names the building a wall was taken from.

If a building was demolished before the point cloud was made, add `"use_points": false` to its file, beside `style`. It then gets its height and roof from the style, and points of whatever stands there now are ignored. For footprints whose attribute `points` is `2008` (see `tools/footprints_2004.py`) this happens by itself when the old survey shows an empty lot, cranes or trees instead of a roof. The log names those buildings.

The roof shape normally comes from the point cloud. To choose it yourself, set `"parts.0.roof.type"` to `flat`, `shed`, `gable`, `hip` or `arch`, and `"parts.0.roof.pitch"` in degrees. The whole building then gets one roof of that shape at the measured height. A `hip` roof on a square building is a pyramid. A nearly flat roof with steep sheet metal sides above the walls is found in the point cloud automatically.

More entries in the same file are for buildings that need to look like one particular building. All plan coordinates are map coordinates, and heights are metres above `ground` in `report.json`.

`outline` is a list of corners that replaces the footprint, for example `[[379549.1, 6674330.2], ...]`.

`roofs` is a list of roof parts drawn by hand, for example to leave ventilation machines out of a roof. Each has an `outline` (corners) and a `type`: `flat`, `shed`, `gable`, `hip` or `arch`. The points inside the outline give the height and slope. A flat roof can have a `height` instead. The rest of the building is still fitted automatically.

`areas` gives parts of a building their own materials. Each has an `outline` (corners) and a `wall`, a `roof` or both. Roof parts that are mostly inside the outline get them, and a flat roof is cut along it. If outlines overlap, the last one counts. With `"openings": false` the parts inside get no windows or doors, and the entrance goes elsewhere. To change only the walls on one side, add `facing`: two compass bearings, clockwise, for example `[225, 315]` for walls that face west. The `outline` can then be left out, which means the whole building. An area can also have its own `windows` (the same values as under `windows` in a style, or `null` for none) and `stripes`, with or without `facing`. With `facing`, `"balconies": {"bays": [0, -1]}` chooses the window places on those walls that get a balcony: 0 is the first from the left seen from outside, and -1 the last. For the whole building, use `"site.balconies": {"bays": [1, 2]}` in `overrides`.

`stripes` are upright stripes of a second material in the wall, for example glass between concrete ribs: `material`, `width` and `gap` in metres, and optional `low` and `high`, the heights where they begin and end. As many as fit are spread evenly along each wall. For the whole building, set `"parts.0.stripes"` in `overrides`.

`passages` is a list of openings through the building at ground level. Each has an `outline` (corners) and a `height`, the underside of the building above it. Draw the outline a little past the walls it goes through.

```json
"areas": [{"outline": [[379330, 6673530], [379390, 6673530], [379390, 6673480], [379330, 6673480]], "wall": "panel_white", "roof": "felt_grey"}],
"roofs": [{"outline": [[379620, 6674319], [379628, 6674323], [379631, 6674319], [379622, 6674315]], "type": "flat", "height": 11.9}],
"passages": [{"outline": [[379629, 6674309], [379634, 6674311], [379637, 6674304], [379632, 6674302]], "height": 5.0}]
```

#### Roads through buildings

Where a map road runs inside a building, the building gets a tunnel and the road stays at the height of the ground. The openings come from the files of `passage-source`, not from the building's own file:

- A polygon is the road with its pavements, drawn about 1 m past the walls. `floor` and `top` are the lowest and highest height of the road in it, in the heights of the point cloud, and `clear` is how high the opening is above `top` (4.5 m if it is missing). Without `top` the road is level. A polygon that ends inside the building gets an end wall. `name` is only for the log.
- A point is a pillar from the road to the ceiling, with an optional `radius`. Pillars are only drawn where there is a point, so that none stands on a lane.

The ceiling comes down where the roof is low, and the log says so. With less than 2.5 m left there is no opening. For one opening of your own in one building, `passages` above is enough.

`extras` is a list of things to add. Chimneys are never made from the point cloud, so add them here:

| `kind` | What it is | Values |
|---|---|---|
| `chimney` | A round chimney, also beside the building | `at`; `rings`: height, radius and texture, from the bottom up; optional `strakes`, the spiral fins |
| `pipe` | A round pipe or duct | `from` and `to`, each with x, y and height; `radius`, `material` |
| `block` | A solid with vertical sides | `corners`, `bottom`, `top` (one height, or one for each corner), `material`, optional `roof` |
| `panel` | Glazing, a door or a window on a wall | `from` (left end seen from outside), `to`, `bottom`, `top`, `material`, optional `each` (width of one copy) or `panes` (width and height of a pane, so that only whole panes show) |
| `auditorium` | A fan-shaped hall with a roof that rises outwards in curved rows. It replaces the walls and the roof that would be there | `at` (the middle of the fan); `from` and `to`, angles in degrees anticlockwise from the east; `profile`: radius, height and texture up to the next point, from the inner edge to the outer; `side_top`: radius and height along the top of the side walls; `bottom`, `material`, `trim`; optional `shorter`: angle and outer radius up to that angle. Example: the building file `E379658_N6674139.json` |
| `drum` | A round hall on the roof, with an upright wall | `at`, `radius`, `bottom`, `top` (height of the wall under the middle of the roof), `material`, `roof`, `trim`; optional `tilt` (compass bearing where the roof rises, and its slope in degrees), `rise` (height of a `shape` `dome` or `cone` on top) and `slots`, upright windows all round: `material`, `width`, `count`, `low`, `high` |
| `canopy` | A thin curved roof on top of a building | `at`, `bearing` (the compass direction of the curve), `length` (its size across the curve: one number, or that of the middle and of the ends), `material`, `trim`; `span`, `height` (of the ends) and `rise`, or a `profile` of points, each the distance from the middle and the height; optional `thickness`, `under` and `walls` under it: `material`, `bottom`, `inset`, `half` (how far from the middle they reach) |
| `columns` | Free-standing columns | `at` (list of points), `bottom`, `top`, `material`, and `radius` or `size` with `bearing` |
| `petrol_canopy` | The canopy of a petrol station with its pumps | `at`, `bearing` (of its long side), `length`, `width`; optional `top`, `colour` |
| `price_sign` | The price sign of a petrol station | `at`, `bearing`, `height`, `colour` |
| `sign` | A sign with the same picture on both sides, such as a price pylon | `at`, `bearing` (the way its front looks), `material` (one of the `sign_…` materials); optional `width`, `height`, `depth`, `sides` (material of its edges), `base` (how far a concrete foot reaches out, and its height), `legs` (how high it stands on two legs, and their material), `bottom`, `one_sided`, `back` (material of the other side, if its picture differs), `shape` (cut to an outline: `neste_pylon`, `portal` for a low board on two legs, `low_portal` for one with short legs), `round_top` (material of a round top edge, only with a `shape`) |
| `letters` | Upright letters on a frame, such as a name on a roof | `at` (the middle), `bearing` (the way they look), `text` (letters of `NESTE OIL` so far), `height`, `bottom`; optional `material`, `depth` |
| `concrete_canopy` | A canopy cast in concrete, with a stepped underside and curved ends | `outline`, `bearing` (of its long axis), `top`, `edge`, `roof`, `steps` (each the distance from the long side and the height of the underside there), `ends` (length of the curved ends), `columns`: `along`, `across`, `radius`; optional `material`, `trim`, `light` (material of the light tubes), `bottom`, `pump_at`, `pumps` |

The measured points of a drum or a canopy are left out when the roof is fitted, so the roof goes on under it.

```json
"extras": [
 {"kind": "chimney", "at": [379565.5, 6674342.7], "rings": [[16, 1.0, "copper_dark"], [34, 1.4, "copper_dark"]]}
]
```

Doors belong to `site.entrance` (the side facing the road) and `site.back_doors` (the opposite side). Set either one to `null` to leave that side without doors. Two more settings work in both: `"site.back_doors.bays": [0, 3, 6]` chooses the window places that get a door, counted from 0 at the left end seen from outside, and `"site.back_doors.basement": true` puts the doors at the basement floor, without steps. If such a door is too low or too high for the basement windows, change `parts.0.plinth`.

To make a building without automatic windows and doors, set `"parts.0.windows"`, `"site.entrance"` and `"site.back_doors"` to `null` in `overrides`.

#### Doors in the right places

`doors` in a building's file replaces all its automatic doors. Each has `at` (a point at the wall) and, if you like, `type` (from `openings.json`), `width`, `height`, `canopy` (width and depth of a small roof over it) and `level` (the height of its threshold). `source` is free text for your own notes; it is shown in the report.

`python wallroofer/tools/door_spots.py FOOTPRINTS OUT.gpkg STRUCTURES...` finds doors for many buildings at once from the base map of the city of Espoo: small canopies, steps and ramps at a wall, and footpaths that end at one. Give the result as `door-source`. Buildings with nothing in the map keep the automatic doors, and so do those whose `origin` is `own`.

#### Facades floor by floor

The next three go in a building's file too. They tell a stretch of its outer wall with `from` and `to`, two points on the outline from left to right as seen from outside, or with `facing`, two compass bearings: then it is the longest wall that faces that way. A stretch may go round bends and corners. Distances along it are metres from its left end. Floors are counted from 1, the ground floor, and -1 is the top one.

`facades` gives the windows of a stretch where they really are. Each has `rows`, and each row has:

| Value | Meaning |
|---|---|
| `floors` | One floor or `[first, last]`. Without it, all |
| `wall` | Wall material of those floors |
| `openings` | Windows and recessed balconies: `type` (a window from `openings.json`, `recessed_balcony` or `balcony`), and `at`, a list of distances, or `from` and `to`. Optional `width`, `height`, `sill`, and `parapet`: material and height |
| `strips` | A strip of windows and wall panels: `from`, `to`, `sill`, `height` and `series`, a list of `[window type or material, width]`. The series is repeated until the strip is full, or used one time with `"once": true` |
| `sections` | A piece of wall of another material: `from`, `to`, `bottom`, `top`, `material` |

A row with openings or strips replaces the automatic windows of its floors. An empty `openings` list leaves them bare. `length` is the length of the stretch in your own measurements, if it differs a little from the footprint.

`recesses` moves a wall inwards under the building above it: `depth`, `floors` or `height`, and optional `wall`, `windows`, `ceiling`, `facades` and `columns`. Without `from` or `facing` it goes all the way round. `columns` stand along the outer edge: `every` (metres) or `at`, `radius` for round or `size` for rectangular ones, `inset`, `material`.

To give a floor its own look all the way round, use `"parts.0.levels": [{"floors": 1, "wall": "brick_red", "height": 4.2}]` in `overrides`. A level can also have its own `windows`.

```json
"facades": [{"facing": [225, 315], "rows": [
  {"floors": [2, -1], "strips": [{"from": 0.4, "to": 18, "sill": 0.95, "height": 1.3, "series": [["small", 1.5], ["small", 1.5], ["grille_wood_dark", 2.0]]}]}]}],
"recesses": [{"facing": [225, 315], "depth": 2.4, "floors": 1, "columns": {"every": 5, "radius": 0.2, "material": "render_white"}}],
"doors": [{"at": [377683.5, 6673118.5], "type": "glass", "canopy": [2.4, 1.2]}]
```

If something does not fit, for example a window over a door, it is left out and listed under `no_room` in the report.

#### Petrol stations

Give the canopy the style `23_huoltoasema_katos` and the shop `24_huoltoasema`. The canopy gets its height from the point cloud, and pumps, columns and a price sign beside the road. The colours of the chain are `"parts.0.petrol.colour"` for the canopy and `"parts.0.fascia": ["trim_red", 0.35]` for the shop. If the canopy and the shop are one footprint, or the canopy is missing from it, add it with `extras`.

For a canopy that looks like the real one, these are under `parts.0.petrol` in `overrides`:

- `bands`: the stripes of its edge from below, each with the lower and upper height and a material. A fourth number makes a stripe stand out.
- `sign_on_edge`: signs on the edge, each with `material`, `side` (compass bearing), `along` (metres from the middle of that side) and `bottom`.
- `size`: width and depth of square columns. `pump_at`: pumps beside each column, as distances from it. `pump`, `pump_foot`, `pump_top`: colours of the pumps.
- `sign`: `null` leaves out the automatic price sign, so that you can put a `sign` in `extras` where the real one stood.

The signs are drawn in `tools/signs.py`, with the logos in `tools/logos`. After a change there, run `tools/make_textures.py` and copy the new pictures.

### A style, or a new one

Everything is in [wallroofer/data](../wallroofer/wallroofer/data):

| File | Contents |
|---|---|
| `styles/*.json` | One file per style. Copy one to start a new style |
| `openings.json` | Window and door types with their sizes, and which walls change the colour of the frames |
| `door_rules.json` | Which door a building gets from its year and purpose. The first rule that fits is used |
| `style_rules.json` | Which buildings get which style. The first rule that fits is used, so order matters |
| `textures/human/` | Your textures. A PNG with the same name as one in `textures/generated/` replaces it |
| `textures/materials.json` | The real size of each texture in metres. A new texture needs a line here |

In a style, `highest` is a height in metres that no such building reaches. A higher roof part whose points are few or scattered is then taken for a tree over the building and is not used.

In `style_rules.json`, a rule can have `walls`: a building then gets one of them instead of the wall of the style, always the same one. `min_year` and `max_year` limit a rule to buildings of a certain age (the year is 0 when unknown). `min_outside: 1` limits a rule to footprints whose attribute `origin` is something else than `own`; without that attribute such rules are never used.

`wallroofer/tools/roof_colours.py` reads roof materials from an orthophoto into the building files. It never touches a file that you have changed. Run it with `--help` to see what it needs.

`wallroofer/tools/photo_looks.py looks.json <output folder>/buildings --write` adds walls and styles that were read from photos to the building files. It keeps the roof material that is already there, except that twins (the same `roof_like`) with grey or brown roofs get the most common one among them. It also leaves the files you have changed alone.

In a style with a flat roof, `sloped_material` under `roof` is the texture of the parts whose roof turns out to slope.

Under `windows`, `"band": true` makes the windows one long strip on every storey, as in many offices. For a facade that is all glass, leave `windows` out (or set `"parts.0.windows": null` for one building) and choose a wall such as `curtain_green`, `curtain_blue` or `curtain_grey`.

Sizes and positions under `parts` describe the example building. On real buildings the footprint and the point cloud decide the shape, and `site` says where doors and balconies go. Only the first part of a style is used for real buildings, except in `01_rintamamiestalo`, where the second part describes the closed porch.

`17_vesitorni` is a water tower on pillars. Its sizes are under `water_tower`, in metres above the ground, and one building can change them in `overrides`, for example `"parts.0.water_tower.tank_top": 38`. `rooms` are the round or rectangular blocks on top of the tank, from the bottom up. `stairs.bearing` is the compass direction of the stair tower; set `stairs` to `null` to leave it out.

`18_pysakointitalo` is a parking garage with one level under a deck and one on the open deck. The lower level is open between pillars where the ground is clearly below the deck, and cars drive onto the deck where the ground is level with it. If it is nowhere level, the ramp is assumed to be inside and the railing has no gap. It is never chosen automatically: set it as the `style` of the building. Its sizes are under `parking`. With `"parts.0.parking.levels": 3` it has three open storeys under the top deck.

`windows` normally belongs to every side of a building. With `sides` it covers only those sides (`front`, `back`, `side`), and `others` inside it describes the windows of the rest; see `14_paivakoti.json`.

To preview styles without running a whole tile:

```shell
python wallroofer/tools/make_examples.py preview 03 07
```

### Your own model instead of a generated building

A hand-made model or a photogrammetry scan is placed with control points, the same way as with `misc/georef_model.py` in tapio-ota-viewer but without the Blender scene. A single point and a bearing are not used any more, because they were not precise enough.

1. **Mark at least three points in Blender.** Add an empty at each point whose map coordinates you know, such as the corners of the building. Spread them as widely as you can. Use names like `gcp_1`.
2. **Export the model together with the empties** as glTF Binary (`.glb`), without Draco or meshopt compression and without animations.
3. **Write the coordinates in a CSV file.** The `id` is the name of the empty.

   ```
   id,E,N,H
   gcp_1,379687.31,6673435.74,8.32
   gcp_2,379598.01,6673488.33,12.01
   gcp_3,379637.53,6673383.06,
   ```

4. **Add the model to the config file** and run wallroofer:

   ```toml
   [[input.own-model]]
   file = "models/town_hall.glb"
   points = "models/town_hall_gcp.csv"
   ```

   On the command line it is `--own-model town_hall.glb town_hall_gcp.csv`. Repeat either one for more models.

The model stays upright. Its rotation and position are the best fit to all points, and its height is the average of the points' heights. After that the height moves by at most 0.5 m, so that the lower edge of the model meets the terrain. The terrain comes from the viewer's terrain tiles if they are in the same folder as `--manifest`, and otherwise from the ground points.

| CSV column | Meaning |
|---|---|
| `id`, `E`, `N` | Required. Coordinates in the same system as the footprints |
| `H` | Height (N2000). If it is empty, the terrain height is used |
| `sigma_xy`, `sigma_h` | How accurate the point is, in metres. Default 0.1, or 0.3 for a height taken from the terrain. More accurate points count more |
| `x`, `y`, `z` | The point in the model, in Blender's axes. Only needed if the model has no empty with that name |

| Setting | Meaning |
|---|---|
| `name` | Name of the model in the viewer. Default: the file name |
| `scale` | Default 1. `"fit"` calculates it from the points |
| `terrain-fit` | `false` keeps the height that the points give. Use it if the model has foundations that belong under the ground |

The log shows how far each point is from its place in the model and warns about the ones that do not fit. **Check it before you trust the result.**

The model goes to `tiles/models/` and its place to `tiles/models.json`. The viewer loads it when the camera is within `load_radius` (300 m), and shows the generated building farther away. You can change `load_radius` and `nudge` (a shift in metres: east, north, up) by hand in `tiles/models.json`; the next run keeps them. A generated building is hidden with the model when at least half of its footprint is under the model.

### One road or parking area

Find its `id` in `roads_report.gpkg`, open `roads/<id>.json` in roader's output folder, edit `overrides`, and run the tile again. Your changes are kept.

```json
{"id": "E379012_N6673667", "style": null, "overrides": {"width": 7, "sidewalk_left": 2.5, "surface": "asphalt"}}
```

| Key | Meaning |
|---|---|
| `width` | Width of the lanes in metres |
| `sidewalk_left`, `sidewalk_right` | Width in metres, seen in the direction the line was drawn; 0 for none |
| `surface` | `asphalt`, `gravel` or any other material |
| `underpass.shape` | `U` (sloped sides) or `rectangular`. Write it in the file of the bridge, not of the road below |
| `skip` | Parking areas only: `true` leaves it out |
| `outline` | Parking areas only: list of `[x, y]` corner points |

Any other key of a style works too, for example `kerb.surface` or `bridge.column`. `style` can name another style.

### Yards drawn by hand

Where the photo shows something newer or older than what you want, draw the yard yourself. [tapiola_otaniemi_keilaniemi_yards.geojson](../roader/examples/tapiola_otaniemi_keilaniemi_yards.geojson) is an example that you can open in QGIS. Name your file as `yard-source` in the config file. Asphalt and gravel yards are made only when `polygon-source` is given too. Without it, their places are left unpaved. Yards with the surface `none` work without it. A yard may overlap roads and buildings, because roader cuts those out. A road or path with more than 60 % of its length inside the yard gets the yard's surface too, unless [its own file](#one-road-or-parking-area) sets another.

| Attribute | Meaning |
|---|---|
| `surface` | Required for every yard: `asphalt`, `gravel` or `none`. With `none`, no parking area, yard or driveway is made there, whatever the photo shows. Roads and paths stay |
| `under` | Optional: height in metres of an opening in a building. The surface then continues through the building |
| `name` | Optional |

### All roads

Everything is in [roader/roader/data](../roader/roader/data):

| File | Contents |
|---|---|
| `styles/*.json` | One file for each kind of road. `classes` lists the MTK classes that use it. Copy a file to add a style |
| `textures/materials.json` | The size of each texture in metres, and the file (paved, unpaved or structures) it goes to |
| `textures/human/` | Your textures. A PNG with the same name as one in `textures/generated/` replaces it, for example `granite_salmon.png` |

These keys in a style decide what is made on and beside the road:

| Key | Meaning |
|---|---|
| `lines` | Painted lines: `centre` is `"always"` or `"if seen"`; also `edge_lines` and `open_road` |
| `crossings` | `true`: assume a zebra crossing where a footpath crosses a street that is hidden in the photo |
| `island` | `kerb` and `surface` of traffic islands |
| `access` | `false`: no driveway or yard joins this road. The main road style has it |

### Outdoor stairs

All three programs read one list of stairs, the file that `stairs-source` names. [tapiola_otaniemi_keilaniemi_stairs.geojson](../roader/examples/tapiola_otaniemi_keilaniemi_stairs.geojson) is an example. Its positions, widths and heights come from the base map of the City of Espoo (CC BY 4.0). Open it in QGIS, change it, and run the tiles again.

A staircase is one feature made of lines that lie across it, from the bottom to the top. Two lines are enough: the foot of the lowest step and the edge of the top. The programs make the steps between them.

| Attribute | Meaning |
|---|---|
| `id` | Any name |
| `kind` | `stairs`, or `wall` for a retaining wall, which is a line along its top edge |
| `keep` | Only `yes` is built. `check` marks stairs that the photos could not confirm; change it to `yes` to build them |
| `builder` | `building`: wallroofer draws it. `path`: roader draws it |
| `handrail` | `auto`, `none`, `left`, `right`, `both` or `middle`, looking up the stairs |
| `step` | Height of one step in metres; default 0.16 |
| `ground` | `shape`: the ground is fitted under the stairs. `leave`: the stairs stand free, for example up to a balcony. `auto`: decided from the point cloud |
| `platform` | `auto`: a platform where the top would end in the air. `none`: no platform and no added steps. A number: depth of the platform in metres |
| `material` | `concrete`, or another material that the program has |
| `flights` | Number of lines in each flight, for example `2,2`. A level landing is made between flights. Leave it empty for one flight |
| `bottom`, `top` | Heights in metres, for lines that have none of their own |

No staircase ends in the air. If its top is more than 25 cm above the ground, it gets a platform that reaches the wall of a building up to 5 m away, or ground of the same height up to 6 m away; otherwise the platform is 1.5 m deep. High platforms stand on posts, and open edges get a railing. If the lowest step hangs above the ground, steps are added below it.

Where the stairs or their platform meet the wall of a building, wallroofer makes a door at that height, also when roader draws the stairs. It has no steps of its own. If the building's file has a door within 2.5 m without a `level`, that door gets the height of the stairs instead. A wall that is too low gets no door, for example where stairs lead up to a roof.

With `auto`, stairs of up to four steps have no handrail, longer ones have one on one side, those over 3 m wide on both sides and those over 8 m wide in the middle. An open side of free-standing stairs gets a full railing, and a handrail beside a high retaining wall is fixed to the wall.

### A forest area

Each forest area has a file `areas/<id>.json` in landcoverer's output folder; the id is in the report. Write changes under `overrides` and run again. The rest of the file is written anew on each run.

```json
{"overrides": {"density": 3.5, "species": {"spruce": 0.8, "birch": 0.2}, "undergrowth": 0}}
```

| Setting | Meaning |
|---|---|
| `density` | Trees on 100 square metres |
| `height` | Height of the tall trees in metres |
| `species` | Shares. The names are in [species.json](../landcoverer/landcoverer/data/species.json) |
| `undergrowth` | Plants on 100 square metres; 0 for a park |
| `undergrowth_species` | Shares of `deciduous_sapling`, `conifer_sapling`, `bush` or any species |
| `skip` | `true` leaves the area without trees |

To change all areas at once, use `[amounts]` in the config file.

### Draw things on the map

landcoverer models sports fields, piers, flower beds and other things from GeoJSON files, the ones that `features` names in the config file. It can be one file or a list. Open a file in QGIS or edit it as text; [otaniemi_features.geojson](../landcoverer/examples/otaniemi_features.geojson) is an example. Coordinates are EPSG:3067. `kind` says what a feature is. Angles are compass bearings of the long side.

| `kind` | Shape | Settings (default) |
|---|---|---|
| `track` | point in the middle | `lanes` (6), `radius` (36.5), `straight` (84.39), `lane_width` (1.22), `angle` (0), `material` |
| `court` | point in the middle | `sport`: football, tennis or basketball; `length`, `width`, `angle`, `margin` (1), `material`, `goals`, `net` |
| `surface` | area, or point with `radius` | `material` (concrete), `lift` (0.03) |
| `fence` | line | `height` (3): wire mesh between steel posts |
| `noise_barrier` | line | `height` (2.5): a wooden barrier beside a road, in bays of about 4.8 m |
| `path_barrier` | point | `width` (3.6) between the posts, `angle`: the direction from the post without the gate to the one with it |
| `power_line` | line with a corner at each pole | `high` (false): `true` makes steel lattice pylons instead of wooden poles; `height` (9, or 25 with `high`): one number, or a list with one for each corner; `stands`: a list of `true` and `false` where some corners have no pole |
| `terrace` | line, the front edge of the lowest step | `steps` (5), `depth` (0.8), `rise` (0.4); it rises to the left of the line |
| `pier` | line from the shore | `width` (2), `height` above water (0.8) |
| `hedge` | line | `height` (1.2), `width` (1), `species` |
| `bed` | area, or line with `width` | `plants`: plants on a square metre, for example `{"shrub_red": 2.6}`; `ground` (soil) |
| `ground` | area | `ground`: a name from `ground.json`, for example rock, sand, meadow, lawn; reeds also grow where it is `reeds` |
| `stones` | area | `density` (0.8), `size` (0.6) |
| `tree` | point | `species` (birch), `height` (10) |
| `no_trees` | area | Trees that are read from the point cloud are left out |
| `playground` | area | `angle`: turns the swing, slide and sandbox; what does not fit is left out |
| `allotment` | area | |
| `pool` | area | `rim` (0.6): width of the concrete rim in metres. The water is level with the ground |
| `cleared` | area | Nothing grows there by itself, whatever the photo shows. `ground` (worn): a name from `ground.json` |

Tracks, courts and the surfaces that touch them get an even ground, because the bumps of the point cloud would show in the painted lines.

Fences, noise barriers, pools, barriers on paths and power lines also come from `map-source` by themselves. What you draw wins: a fence from the map is left out within 8 m of one you have drawn, a pool within 5 m, and a barrier on a path within 8 m. To take none of one kind from the map, name it in `leave-out`. In the report, the names of the map's features begin with `map`.

### Your own plants and ground textures

The first plant model that is found wins:

1. `landcoverer/landcoverer/data/models/human/<species>.gltf` (or `.glb`), and `<species>_1`, `<species>_2` … for several versions
2. the viewer's own model that `species.json` names, if `viewer-species` is set
3. `landcoverer/landcoverer/data/models/generated/<species>.gltf`

A model stands at 0, 0, 0 with y up, in metres. It is scaled to each plant's height, so its own height does not matter. Textures must be separate files beside a `.gltf`. Only the first mesh of the file is used.

Textures work the same way: `data/textures/human/<name>.png` wins over `generated`. The names are in `ground.json` and `materials.json`. Ground textures cover 3 x 3 metres and must be seamless. In Godot you can also drop a texture straight into a slot (`tex_5` to `tex_11`) of `shaders/terrain_landcover_material.tres`; slots 1 to 4 are the viewer's existing textures.

`landcoverer/tools/make_models.py` and `landcoverer/tools/make_textures.py` draw the generated ones again.
