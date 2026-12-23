# wallroofer

**wallroofer** turns building footprints and a sparse airborne point cloud into textured 3D buildings with roofs, windows, doors, overhangs and drainpipes. It writes glTF tiles that a game engine such as Godot can load directly.

It is a fork of [roofer](https://github.com/3DBAG/roofer) by 3DBAG and is used the same way: a point cloud and footprints go in, buildings come out.

![Buildings generated from a 0.5 points/m² point cloud](wallroofer/docs/img/tile.jpg)

```shell
roofer pointcloud.laz footprints.gpkg output
```

## Highlights

- Works with sparse national lidar, such as the National Land Survey of Finland's 0.5 points/m² data.
- Fits clean flat, shed, gable and hip roofs. Stray points from trees do not turn into towers.
- Gives every building a style based on its use, size and roof. The styles are Finnish building types from the 1930s to the 1990s, and you can edit them or add your own.
- Marks what was measured and what was assumed, with a confidence for each feature.
- Lets you change one building by hand, or replace it with your own model.

## Documentation

- [Usage](wallroofer/docs/usage.md): installing, running, the config file, and changing the result
- [How it works, and how it differs from roofer](wallroofer/docs/how-it-works.md)
- [The original roofer README](README-old.md). Roofer's own documentation is still in [docs](docs), and its C++ source code is unchanged.

## License

GPLv3, like roofer. See [LICENSE](LICENSE).
