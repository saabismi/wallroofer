# wallroofer

**wallroofer** is a fork of [roofer](https://github.com/3DBAG/roofer) by 3DBAG, with the main difference being that wallroofer not only makes roof shapes but also makes the resulting building models have textures, windows, doors, overhangs, recesses, balconies, drainpipes and other details and features.

Roofer and wallroofer have significantly different uses and design philosophies. Roofer's aim is to provide accurate roof shapes for things like solar analysis, while keeping the look of the buildings simple. Wallroofer's primary aim is to provide game-engine ready building models from a real area. Some things wallroofer outputs are only educated guesses, while roofer outputs only things that actually exist in its input data.

Roofer works by turning existing building-classed points into a roof plane. Wallroofer works by attempting to fit known roof types onto building-classed points that seem to form a roof plane. Wallroofer's geometry is cleaner but it might miss some details in its current form, since while it attempts to filter out unwanted features such as tree points turning into chimneys, it might dismiss some actually wanted features.

Lately wallroofer has also been extended with "roader" for generating roads and terrain as well as "landcoverer" for generating land cover, such as vegetation and terrain textures. What started as an impr

Roofer only works with quite dense point cloud data, but wallroofer accepts much sparser data and is confirmed to produce acceptable results from building footprints accompanied by a point cloud with 0,5pts/m2 density. The utility/program is designed to be used with airborne point clouds from Maanmittauslaitos (The National Land Survey of Finland). Wallroofer writes currently / by default glTF tiles that a game engine such as GODOT can load directly. Wallroofer's output can be converted into a format supported by [historical_city_model](https://github.com/saabismi/historical_city_model) which in theory should be able to run even on Windows 98 and period-accurate hardware. This is yet to be tested.

![Buildings generated from a 0.5 points/m² point cloud](https://github.com/saabismi/wallroofer/blob/main/docs/_static/img/preview_tile.png?raw=true)

Usage in its simplest form (for more detailed instructions see [Usage](docs/usage.md), it is recommended to use a config file and more input files besides just the point cloud and geopackage)
```shell
wallroofer pointcloud.laz footprints.gpkg output
```
## Showcase of the results inside GODOT, the open source game engine
![ESSO Petrol station in Niittykumpu, espoo](https://github.com/saabismi/wallroofer/blob/main/screenshots/2026-12-29%2012_52_44-Tapio-ota_viewer%20(DEBUG)%20esso.png?raw=true)
![Kehä 1 in Keilaniemi, with noise barrier walls](https://github.com/saabismi/wallroofer/blob/main/screenshots/2026-12-28%2023_31_02-Tapio-ota_viewer%20(DEBUG)%20meluaita.png?raw=true)
![An early version of the road markings](https://github.com/saabismi/wallroofer/blob/main/screenshots/2026-12-29%2012_53_52-Tapio-ota_viewer%20(DEBUG)%20tiemerkinn%C3%A4t.png?raw=true)
![Buildings in Sateenkuja, Tapiola](https://github.com/saabismi/wallroofer/blob/main/screenshots/2026-12-29%2013_52_03-Tapio-ota_viewer%20(DEBUG)%20sateenkuja.png?raw=true)
![Aerial view of Southern Tapiola](https://github.com/saabismi/wallroofer/blob/main/screenshots/2026-12-29%2013_59_13-Tapio-ota_viewer%20(DEBUG)%20elosalamantie.png?raw=true)

## AI Disclaimer
The making of this roofer fork has involved extensive use of AI. Some people have mixed or negative feelings towards things made with AI, which is why this is explicitly disclosed here. For me AI is a tool that allows me to implement projects and ideas that I have been dreaming of making for some 10 years already (modeling the area of Tapiola and Otaniemi as they were in the early 2000s, before they faced extensive demolition and new construction as well as trees being cut). There are certain philosophies towards AI in this project: even though by default textures, tree models, etc might be created using AI generated scripts, the project is built in a way that allows for changing all of those to human-made ones with relative ease.

## Highlights (AI written)
- Works with sparse national lidar, such as the National Land Survey of Finland's 0.5 points/m² data.
- Fits clean flat, shed, gable and hip roofs. Stray points from trees do not turn into towers.
- Gives every building a style based on its use, size and roof. The styles are Finnish building types from the 1930s to the 1990s, and you can edit them or add your own.
- Marks what was measured and what was assumed, with a confidence for each feature.
- Lets you change one building by hand, or replace it with your own model.

## Documentation (AI written)

- [Usage](docs/usage.md): installing, running, the config file, and changing the result
- [Adding your own model](docs/own-models.md): how to get a model you made yourself into the Godot viewer, and what Aikalaatikko shows
- [How it works, and how it differs from roofer](wallroofer/docs/how-it-works.md)
- [The original roofer README](README-old.md). Roofer's own documentation is still in [docs](docs), and its C++ source code is unchanged.

## License

GPLv3, like roofer. See [LICENSE](LICENSE).
