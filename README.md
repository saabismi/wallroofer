# wallroofer

**wallroofer** is a fork of [roofer](https://github.com/3DBAG/roofer) by 3DBAG, with the main difference being that wallroofer not only makes roof shapes but also makes the resulting building models have textures, windows, doors, overhangs and drainpipes (the latter not being implemented yet).

Roofer only works with quite dense point cloud data, but wallroofer accepts much sparser data and is confirmed to produce acceptable results from building footprints accompanied by a point cloud with 0,5pts/m2 density. The utility/program is designed to be used with airborne point clouds from Maanmittauslaitos (The National Land Survey of Finland). Wallroofer writes currently / by default glTF tiles that a game engine such as GODOT can load directly.

This project is related to my other project: [historical_city_model](https://github.com/saabismi/historical_city_model)

![Buildings generated from a 0.5 points/m² point cloud](https://github.com/saabismi/wallroofer/blob/main/docs/_static/img/preview_tile.png?raw=true))

Use it with the same command that you would use roofer (this is to be changed later for clarity reasons):
```shell
roofer pointcloud.laz footprints.gpkg output
```

Disclaimer: the making of this roofer fork has involved extensive use of AI. Some people have mixed or negative feelings towards things made with AI but for me it is an incredible tool that allows me to progress with projects that I have been dreaming of making for some 10 years already (modeling the area of Tapiola and Otaniemi as they were in the early 2000s, before they faced extensive demolition and new construction as well as trees being cut).

## Highlights (AI written)

- Works with sparse national lidar, such as the National Land Survey of Finland's 0.5 points/m² data.
- Fits clean flat, shed, gable and hip roofs. Stray points from trees do not turn into towers.
- Gives every building a style based on its use, size and roof. The styles are Finnish building types from the 1930s to the 1990s, and you can edit them or add your own.
- Marks what was measured and what was assumed, with a confidence for each feature.
- Lets you change one building by hand, or replace it with your own model.

## Documentation (AI written)

- [Usage](wallroofer/docs/usage.md): installing, running, the config file, and changing the result
- [How it works, and how it differs from roofer](wallroofer/docs/how-it-works.md)
- [The original roofer README](README-old.md). Roofer's own documentation is still in [docs](docs), and its C++ source code is unchanged.

## License

GPLv3, like roofer. See [LICENSE](LICENSE).
