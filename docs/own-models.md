# Adding your own model

How to put a model you made yourself, for example in Blender, or a photogrammetry scan into the city, and see it in the viewer.

**In short**

- **Does everything have to be run again?** No. Only wallroofer, and only the tiles around the model. roader and landcoverer don't need a new run.
- **Does it show in the Godot viewer (tapio-ota-viewer)?** Yes, when the camera is within 300 m of it. Farther away you see the generated building.
- **Does it show in Aikalaatikko (earlier Historyviewer)?** Not yet. It shows the generated building instead. See [Aikalaatikko](#aikalaatikko).

## 1. Prepare the model in Blender

1. Make the model in its real size, in metres, and standing upright. Where it stands in the Blender scene and which way it faces don't matter.
2. Add an empty at **three or more points whose map coordinates you know**, such as the corners of the building. Spread them as widely as you can. Name them for example `gcp_1`, `gcp_2` and `gcp_3`.
3. Export the model and the empties together as **glTF Binary (`.glb`)**, without compression and without animations.

## 2. Write the coordinates of the points

Make a text file such as `town_hall_gcp.csv`. `id` is the name of the empty, `E` and `N` are in the same coordinate system as the footprints, and `H` is the height (N2000):

```
id,E,N,H
gcp_1,379687.31,6673435.74,8.32
gcp_2,379598.01,6673488.33,12.01
gcp_3,379637.53,6673383.06,
```

If you leave `H` empty, wallroofer uses the height of the terrain there, so do that only for points at ground level.

## 3. Add the model to the config file

Add this to the end of your config file. Repeat the block for each model:

```toml
[[data.own-models]]
file = "my_models/town_hall.glb"
points = "my_models/town_hall_gcp.csv"
```

The paths start from the folder you run the command in. Keep the blocks of your earlier models in the file: a model whose block is missing is dropped in the next run.

The other settings (`name`, `scale`, `terrain-fit`) and the accuracy of the points are explained in [Usage](usage.md#your-own-model-instead-of-a-generated-building).

## 4. Run wallroofer for that place

Use the **same output folder** as in your last whole run, so that the other tiles stay as they are. If the config file names it, nothing more is needed. Give the area around the model in map coordinates, with about 50 m extra on every side: west, south, east, north.

```shell
wallroofer -c my_config.toml --extent 379540 6673330 379740 6673540
```

wallroofer builds every tile that the area touches. If you know the tiles, you can name them instead, for example `--tile 3794_66732`.

Then read the log. It tells how far each point is from its place in the model, and warns about points that don't fit. A warning usually means a typing mistake in a coordinate or two names that are swapped.

- If it says `no buildings in the selected area`, make the area larger until it includes a generated building.
- `report.json` and `report.gpkg` will have only the buildings of this run. Copy them first if you still need the ones of the whole area.

## 5. See it in the Godot viewer

1. Copy the contents of the output folder's `tiles` into the viewer's `tiles_wallroofer` folder. In PowerShell:

   ```shell
   robocopy my_output\tiles ..\Godot_projects\tapio-ota-viewer\tiles_wallroofer /E
   ```

2. Open the project in the Godot editor and wait until it has imported the new files. A model that isn't imported doesn't show.
3. Start the viewer and press **G** to go to the model. If there are several, each press goes to the next one.

A generated building disappears under the model when at least half of its footprint is under it. If a smaller part is, both show. You can then remove the generated building with `leave_out` in its file, see [One building](usage.md#one-building). Plants are not removed under the model.

### If the model is slightly off

Open `tiles/models.json` in the **output folder** and change `nudge`, which moves the model by metres to the east, north and up. `load_radius` is the distance at which the model appears. Copy the file to `tiles_wallroofer` again and press **R** in the viewer. The next run of wallroofer keeps both values.

If it is clearly in the wrong place or turned the wrong way, correct the points in the CSV file and run step 4 again.

### If you change the model later

Export it again to the same file and do steps 4 and 5 again.

## Aikalaatikko

Aikalaatikko's converter, `convert_wallroofer_tiles.py`, doesn't read your own models. It takes the generated buildings that the model hides in Godot, so in Aikalaatikko they stay visible. If there is no generated building at the place, nothing shows there.

To change how the building looks in both viewers, edit the generated building instead, see [One building](usage.md#one-building). Then run wallroofer for that place, copy the tiles as in step 5 and run the converter again.
