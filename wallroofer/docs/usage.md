# Using wallroofer

You can use it by providing each parameter by hand or from a config file ending in .toml.
For an example see wallroofer/examples/otaniemi.toml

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

The original roofer keeps its own command, `roofer`, so you can have both installed.

> If your computer does not find the command `wallroofer`, Python's `Scripts` folder is not on the PATH. `python wallroofer/run.py` in the repository's root folder starts the same program.

## Run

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

### What it needs

| Input | Needed? | What it is used for |
|---|---|---|
| Point cloud (.las, .laz or a folder) | yes | Building points (class 6) for roofs, ground points (class 2) for the ground height |
| Footprints (.gpkg or similar) | yes | The outline of each building |
| `--use-source` | recommended | Building use class. Use the building polygons of the Finnish Topographic Database (MTK), attribute `LUOKKA` |
| `--year-attribute`, `--purpose-attribute` | automatic with Espoo's footprints | Year of completion and purpose code of each building, from the footprint file. They choose doors of the right period. Default: `VALMISTUNUTYYYYMMDD` and `KAYTTOTARKOITUS_KOODI`, if the file has them |
| `--road-source` | optional | Entrances face a nearby road. Highways are ignored |
| `--manifest` and `--map-origin` | for tapio-ota-viewer | The viewer's tile grid and terrain. The map origin is `crs x` and `crs y` of the Blender scene |
| `--scans` | optional | The viewer's `tiles/models.json`. Buildings that are at least half inside a scan go into a file of their own, `swap_<scan>_buildings.gltf`, which the viewer hides while the scan shows |
| `--own-model` | optional | Your own model or scan and its control points, see [below](#your-own-model-instead-of-a-generated-building) |

All layers are converted to the coordinate system of the footprints. The point cloud must already be in it.

### Useful options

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

`wallroofer --help` lists them all. In the config file they have the same names without the dashes in front; see [otaniemi.toml](../examples/otaniemi.toml). The command line wins over the config file.

Roofer's own reconstruction options, such as `--lod22` or `--complexity-factor`, do not exist here.

## The result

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

### The report in QGIS

Drag `report.gpkg` into QGIS. It has two layers, already coloured:

- `buildings`: one footprint per building, coloured by `status`. Red means "check first", and `why` gives the reason: the roof fits the points badly, a roof was measured too close to the ground, the style is a weak guess, or the entrance faces a highway. Orange means that the roof is partly or fully assumed because there were few points or none. Green means that the roof fits the points. Purple means that the building was left out because of an error, which is in `why`. `assumed` lists what was not measured, `edited` marks buildings you have changed, and `file` is the file to edit.
- `roof_parts`: every roof part with its shape, pitch, heights and fit.

Green says nothing about windows, doors and colours. They are always assumed unless you set them. Each run replaces the report, and it covers only the tiles of that run. Close the layers in QGIS before running again.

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

Doors follow the building's year and purpose; see [door_rules.json](../wallroofer/data/door_rules.json). If the register is wrong, add `"year": 1955` to the building's file, beside `style`, or `"purpose"` with a code or one of `home`, `flats`, `public` and `outbuilding`. To choose the door yourself, set `"site.entrance.type"` to a door type from `openings.json`: `oak_glass` and `oak_glass_double` (1950s), `oak_planks`, `white_planks`, `metal_brown` and `metal_brown_double` (1970s), `garage_planks`, `garage_dark_wood`. The types `wood`, `glass`, `steel` and `garage` are the general ones that the rules replace.

To leave a building out, for example one that was built later than the time you model, add `"leave_out": true` to its file.

Buildings that share a wall get the same wall material. They follow the largest of them, or the ones whose wall or style you have set: those keep their own wall, and the buildings joined to them follow. To give one of them another material, set its `"parts.0.wall"`. `wall_from` in `report.json` and in the QGIS layer names the building a wall was taken from.

If a building was demolished before the point cloud was made, add `"use_points": false` to its file, beside `style`. It then gets its height and roof from the style, and points of whatever stands there now are ignored.

The roof shape normally comes from the point cloud. To choose it yourself, set `"parts.0.roof.type"` to `flat`, `shed`, `gable`, `hip` or `arch`, and `"parts.0.roof.pitch"` in degrees. The whole building then gets one roof of that shape at the measured height. A `hip` roof on a square building is a pyramid.

More entries in the same file are for buildings that need to look like one particular building. All plan coordinates are map coordinates, and heights are metres above `ground` in `report.json`.

`outline` is a list of corners that replaces the footprint, for example `[[379549.1, 6674330.2], ...]`.

`roofs` is a list of roof parts drawn by hand, for example to leave ventilation machines out of a roof. Each has an `outline` (corners) and a `type`: `flat`, `shed`, `gable`, `hip` or `arch`. The points inside the outline give the height and slope. A flat roof can have a `height` instead. The rest of the building is still fitted automatically.

`areas` gives parts of a building their own materials. Each has an `outline` (corners) and a `wall`, a `roof` or both. Roof parts that are mostly inside the outline get them, and a flat roof is cut along it. If outlines overlap, the last one counts. With `"openings": false` the parts inside get no windows or doors, and the entrance goes elsewhere. To change only the walls on one side, add `facing`: two compass bearings, clockwise, for example `[225, 315]` for walls that face west. The `outline` can then be left out, which means the whole building. An area can also have its own `windows` (the same values as under `windows` in a style, or `null` for none) and `stripes`, with or without `facing`.

`stripes` are upright stripes of a second material in the wall, for example glass between concrete ribs: `material`, `width` and `gap` in metres, and optional `low` and `high`, the heights where they begin and end. As many as fit are spread evenly along each wall. For the whole building, set `"parts.0.stripes"` in `overrides`.

`passages` is a list of openings through the building at ground level. Each has an `outline` (corners) and a `height`, the underside of the building above it. Draw the outline a little past the walls it goes through.

```json
"areas": [{"outline": [[379330, 6673530], [379390, 6673530], [379390, 6673480], [379330, 6673480]], "wall": "panel_white", "roof": "felt_grey"}],
"roofs": [{"outline": [[379620, 6674319], [379628, 6674323], [379631, 6674319], [379622, 6674315]], "type": "flat", "height": 11.9}],
"passages": [{"outline": [[379629, 6674309], [379634, 6674311], [379637, 6674304], [379632, 6674302]], "height": 5.0}]
```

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

The measured points of a drum or a canopy are left out when the roof is fitted, so the roof goes on under it.

```json
"extras": [
 {"kind": "chimney", "at": [379565.5, 6674342.7], "rings": [[16, 1.0, "copper_dark"], [34, 1.4, "copper_dark"]]}
]
```

Doors belong to `site.entrance` (the side facing the road) and `site.back_doors` (the opposite side). Set either one to `null` to leave that side without doors. Two more settings work in both: `"site.back_doors.bays": [0, 3, 6]` chooses the window places that get a door, counted from 0 at the left end seen from outside, and `"site.back_doors.basement": true` puts the doors at the basement floor, without steps. If such a door is too low or too high for the basement windows, change `parts.0.plinth`.

To make a building without automatic windows and doors, set `"parts.0.windows"`, `"site.entrance"` and `"site.back_doors"` to `null` in `overrides`.

### A style, or a new one

Everything is in [wallroofer/data](../wallroofer/data):

| File | Contents |
|---|---|
| `styles/*.json` | One file per style. Copy one to start a new style |
| `openings.json` | Window and door types with their sizes, and which walls change the colour of the frames |
| `door_rules.json` | Which door a building gets from its year and purpose. The first rule that fits is used |
| `style_rules.json` | Which buildings get which style. The first rule that fits is used, so order matters |
| `textures/human/` | Your textures. A PNG with the same name as one in `textures/generated/` replaces it |
| `textures/materials.json` | The real size of each texture in metres. A new texture needs a line here |

In `style_rules.json`, a rule can have `walls`: a building then gets one of them instead of the wall of the style, always the same one. `min_outside: 1` limits a rule to footprints whose attribute `origin` is something else than `own`; without that attribute such rules are never used.

`wallroofer/tools/roof_colours.py` reads roof materials from an orthophoto into the building files. It never touches a file that you have changed. Run it with `--help` to see what it needs.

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
