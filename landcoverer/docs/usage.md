# landcoverer

Makes everything on the ground that is not a building or a road: trees, forests, bushes, reeds, flowers, the ground
itself, water and sports fields. It writes tiles for tapio-ota-viewer on the same grid as wallroofer and roader.

The photos are only read. No photo ends up as a texture; plants, courts and flower beds are models.

## Install and run

From the repository root, in the same `.venv` as roader:

    pip install -e landcoverer
    landcoverer -c landcoverer/examples/otaniemi.toml --tile 10_7 landcoverer_output

Without `--tile` it makes every tile in the orthophoto's area. If the command is not found, use
`python landcoverer/run.py` with the same options. The whole area is always read first (about half a minute), so that
neighbouring tiles agree; one tile then takes about a second.

Copy `landcoverer_output/tiles` to the viewer as `tiles_landcoverer`. In the viewer, **V** changes between the old trees
and landcoverer's. Only the tiles that landcoverer has made change.

## What is read

| Setting | What it gives |
|---|---|
| `pointcloud` | Tree heights and places. Needs ground points (class 2) and vegetation (3, 4 or 5). |
| `orthophoto` | Colours in summer. It wins over the point cloud when the two disagree. |
| `infrared` | A false colour photo from before the leaves came out: what is bright then is evergreen. |
| `building-source` | Footprints. Only they decide what is a building. Where the point cloud has a roof without a footprint, the cloud is ignored and the photo decides what grows there. |
| `map-source` | MTK files: parks, meadows, fields, bare rock, sand, lakes. The class numbers decide, so any year works. |
| `sea-source` | The sea as areas; use the same file as in roader. |
| `terrain-tiles` | roader's tiles. Plants stand on this ground. Where a tile is missing, the point cloud is used. |
| `features` | Sports fields, flower beds and other things drawn on the map. |
| `scans` | The viewer's `models.json`: plants under a scan go to files of their own and hide with it. |

## What is made

- **Single trees** (`trees`): park trees, rows and other trees outside forests, each in its own place with its own height
  and crown width.
- **Forests** (`forest`): areas with a density, a height and shares of species. The trees are spread inside them.
- **Undergrowth** (`undergrowth`): saplings and bushes in wild forests, bushes in parks, reeds, meadow plants, flower
  beds and hedges. Parks get no undergrowth: it depends on how closed the trees are and how much is built or paved nearby.
- **Models** (`landcover`): tracks, courts, piers, fences and so on. They are glTF meshes.
- **Water** (`water`): the sea at `water-level`, lakes and wide streams on their own ground.
- **Ground** (`ground.png`): one map for the whole area. Each pixel is the number of a texture slot, 1 to 10.

The species of a single tree is a guess, except evergreen or not. See `species_confidence` in the report.

## The report

`landcover_report.gpkg` opens in QGIS with colours: forest areas (what to check first, and why), trees by species,
kinds of ground, and the features.

## Correct a forest area

Each forest area has a file `areas/<id>.json` in the output folder; the id is in the report. Write changes under
`overrides` and run again. The rest of the file is written anew on each run.

    {"overrides": {"density": 3.5, "species": {"spruce": 0.8, "birch": 0.2}, "undergrowth": 0}}

| Setting | Meaning |
|---|---|
| `density` | trees on 100 square metres |
| `height` | height of the tall trees in metres |
| `species` | shares; the names are in `species.json` |
| `undergrowth` | plants on 100 square metres, 0 = a park |
| `undergrowth_species` | shares of `deciduous_sapling`, `conifer_sapling`, `bush` or any species |
| `skip` | `true` leaves the area without trees |

To change everything at once, use `[amounts]` in the config.

## Draw things on the map

Open the features file (`examples/otaniemi_features.geojson`) in QGIS, or edit it as text. Coordinates are EPSG:3067.
`kind` says what a feature is. Angles are compass bearings of the long side.

| `kind` | Shape | Settings (default) |
|---|---|---|
| `track` | point in the middle | `lanes` (6), `radius` (36.5), `straight` (84.39), `lane_width` (1.22), `angle` (0), `material` |
| `court` | point in the middle | `sport`: football, tennis or basketball; `length`, `width`, `angle`, `margin` (1), `material`, `goals`, `net` |
| `surface` | area, or point with `radius` | `material` (concrete), `lift` (0.03) |
| `fence` | line | `height` (3) |
| `terrace` | line, the front edge of the lowest step | `steps` (5), `depth` (0.8), `rise` (0.4); it rises to the left of the line |
| `pier` | line from the shore | `width` (2), `height` above water (0.8) |
| `hedge` | line | `height` (1.2), `width` (1), `species` |
| `bed` | area, or line with `width` | `plants`: plants on a square metre, for example `{"shrub_red": 2.6}`; `ground` (soil) |
| `ground` | area | `ground`: a name from `ground.json`, for example rock, sand, meadow, lawn; reeds also grow where it is `reeds` |
| `stones` | area | `density` (0.8), `size` (0.6) |
| `tree` | point | `species` (birch), `height` (10) |
| `no_trees` | area | trees that are read from the point cloud are left out |
| `playground` | area | `angle`: turns the swing, slide and sandbox; what does not fit is left out |
| `allotment` | area | |

Tracks, courts and the surfaces that touch them get an even ground, because the bumps of the point cloud would show in
the painted lines.

## Use your own models and textures

Nothing generated has to stay. The first file that is found wins:

1. `landcoverer/data/models/human/<species>.gltf` (or `.glb`), and `<species>_1`, `<species>_2` … for several versions
2. your viewer's own model that `species.json` names
3. `landcoverer/data/models/generated/<species>.gltf`

A model stands at 0, 0, 0 with y up, in metres. It is scaled to each plant's height, so its own height does not matter.
Textures must be separate files beside a `.gltf`. Only the first mesh of the file is used, as in the viewer.

Textures work the same way: `landcoverer/data/textures/human/<name>.png` wins over `generated`. The names are in
`ground.json` and `materials.json`. Ground textures cover 3 x 3 metres and must be seamless. In Godot you can also drop a
texture straight into a slot (`tex_5` to `tex_10`) of `shaders/terrain_landcover_material.tres`; slots 1 to 4 are your
existing textures.

`tools/make_models.py` and `tools/make_textures.py` draw the generated ones again.

## Instances or real geometry

`plants` in the config (or `--plants`):

- `instanced`: lists of places for the viewer. The viewer repeats one mesh for each model. Use this for the viewer.
- `linked`: glTF files that keep one mesh for each model and repeat it with nodes. Good for Blender.
- `realized`: every plant as real geometry in one mesh. The files are large: a tile with 200 trees takes about 60 MB.

`format = "glb"` packs textures and geometry into one file for each tile and class.

## Limits

- The infrared photo is from 2009 and the point cloud from 2008; the summer photo is from 2005. A tree that was cut in
  between is missing, and one planted after 2005 is left out only where the photo shows open ground.
- The point cloud has about one vegetation point on 4 square metres. Small trees can be missing and crowns are rough.
- The features file covers only what has been drawn into it.
- In roader tiles made before the sea floor was lowered, spots of ground show through the water.
