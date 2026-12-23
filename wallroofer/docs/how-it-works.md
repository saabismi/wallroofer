# How wallroofer works, and how it differs from roofer

## Why use it instead of roofer?

Roofer makes accurate, plain building models for mapping. It works best with a dense point cloud. If you have tried it with sparse data, you may have seen missing buildings, ragged roof parts, or towers where a tree reaches over a roof. And its models have no windows, doors or textures.

wallroofer aims at something else: buildings that look right when you walk or fly past them, even where the data is poor.

| | roofer | wallroofer |
|---|---|---|
| Point cloud | Dense. By default, buildings with under 1 point/m² are not reconstructed from the points | Sparse is enough. Tested with about 0.5 points/m² |
| Building without points | No model by default | Shape and height assumed from its style |
| Roofs | Any combination of planes found in the points | Flat, shed, gable and hip roofs, combined where needed |
| Trees over a roof | Can become extra roof parts | Mostly ignored |
| Walls | Plain | Windows, doors, balconies, plinths and drainpipes |
| Overhangs | None: the roof ends at the footprint | Added, with a thickness that depends on the style |
| Textures | None | Shared 256 × 256 textures you can replace |
| Output | CityJSON | glTF tiles and a manifest |
| Editing afterwards | Change parameters and run again | Edit one building or a whole style, or use your own model |

**Use roofer when** you need measured geometry: volumes, solar analysis, city models with standard levels of detail, or complex roofs from dense lidar. wallroofer simplifies small roof details away and invents its walls.

## Step by step

1. **Collect the points of each building.** Building points inside the footprint give the roof. Ground points around it give the ground height. On a slope the uphill side counts, so doors and windows are not buried, and the plinth reaches down to the lowest ground.

2. **Fit the roof.** The program first tries to explain all points with one flat, shed, gable or hip roof. Points far from the roof, such as branches, count only up to a limit, so a few of them cannot pull it out of place. It then tries to cut the footprint into parts with straight lines, along the building's own walls or parallel to them. The most useful cut is made first, and a cut stays only if the points fit clearly better with it. Neighbouring parts that one roof explains almost as well are joined again. A house gets at most about ten parts, a large campus building up to sixty. Finally the borders between the parts are moved to the nearest walls where the points allow it, so a low corridor does not get a strip of the higher roof beside it. Two halves of a gable that were fitted at slightly different heights, for example because of a raised cap on the ridge, are made to meet in one ridge. A step that is real stays, and when it is lower than 1 m its side is sheet metal instead of wall. That is why sparse data gives a simple roof rather than a messy one.

3. **Fill the gaps.** With 6–19 points on a small building, the points give the height and the style gives the roof shape. With fewer than 6 points, everything comes from the style. The style also gives the shape when a building under 100 m² would get a shed roof steeper than 15 degrees. That usually means some points under the footprint are from the ground.

4. **Choose a style.** Rules use the building's use class, length, area, roof slope and storeys. For example, a low residential building at least 24 m long becomes a row house. Storeys are counted from the average height as well as the lowest part, so a tall building with a large low hall is not taken for a shop. A large round building with no roof points becomes a water tower (`17_vesitorni`), because the point cloud usually leaves out something that tall. Its height then comes from the style and should be checked.

5. **Find the front.** The entrance goes on a long free wall near a road; roads up to 80 m away count. Two rules come before that:
   - *Highways are ignored.* The entrance is chosen from the smaller roads. If a small road runs between the building and a highway, the entrance can face it. Only a wall with a highway straight in front, within 80 m and with no smaller road or path between, is avoided when the building has another free wall.
   - *In the wing.* If a long, narrow building has a small wing in the middle part of a long side, the entrance goes in the end of the wing, even when the road is on the other side. The door is in the middle, with no ground-floor windows beside it. "Long" means at least 20 m and 2.2 times the width. The wing may take up to about a third of the length. Other buildings with small extensions are not affected.

   - *In the closed porch (kuisti).* A detached house from the 1940s or 1950s (style `01_rintamamiestalo`) with a small closed porch has its door there.
   - *Under the high side of a garage roof.* When the points show which way the roof of a garage slopes, its doors go in the wall on the high side, even when the road is on another side, and the floor is level with the ground in front of them. Without points the road decides, and the roof rises towards the doors. This applies to styles with `"high_side": "front"`, such as `12_talousrakennus`.

   Walls against another building get no windows.

6. **Dress the walls.** Windows are spaced evenly on the long walls and kept away from corners. Short ends get one or two, or none, depending on the style. Windows and doors are cut into the wall and set 0.1 m deep. 

   **Storeys** share the whole height between the plinth and the eaves. When the usual storey height would leave a bare strip under the roof, there is one storey more, or each storey is a little higher.

   **Detached houses of the 1940s and 1950s** (style `01_rintamamiestalo`) follow their own rule. The whole main part gets one gable roof at one height, and the closed porch gets a lower gable of its own. There is always one full storey, and the second storey is inside the roof, with a window in each gable. In a style file this is `"one_roof": true`, and `porch_part` says which part describes the porch.

   **On a slope** the plinth reaches down to the ground. Where it would be taller than a whole storey, the wall continues down with normal windows and at least 0.3 m of plinth stays visible below it. A plinth over about 1 m tall gets low basement windows that match the windows above. Entrances are at ground level, and no window is placed below the ground.

   **Frames.** Walls of red planks always get white windows and doors, whatever the style says.

7. **Add the roof edge and details:** overhangs, chimneys, and drainpipes at the corners of the long walls. Pieces of the footprint narrower than 1.5 m are treated as walls without a room. If another wall is in line with the end of such a piece, at most 8 m away, the roof continues straight between them. Otherwise the piece is covered only to its own width, without an overhang. Large chimneys are never guessed from the points; add them by hand in the building's file, see [usage](usage.md).

8. **Write the tiles.** A building goes whole into the tile that contains its centre.

## What is measured and what is guessed

| Comes from data | Assumed |
|---|---|
| Footprint, ground height, roof shape and height (with enough points), building use | Style, materials, colours, windows, doors, balconies, overhangs, drainpipes, chimneys |

`report.json` says for each building where the roof came from and how well it fits, and gives a confidence from 0 to 1 for the style and each assumed feature. These confidences are rough estimates set by hand, not statistics.

In five 150 m test tiles in Otaniemi (47 buildings), 94% of the building points were within 0.3 m of the fitted roof. Four of the buildings had too few points and got an assumed roof.

## Known limits

- Building age is not known, so a style can be from the wrong decade. Neighbouring buildings of the same type look alike.
- Small roof details such as dormers and ventilation rooms are often left out.
- Curved roofs and walls become flat or straight pieces.
- A roof measured less than 2.2 m above the ground is lifted to that height. The report counts these as `roofs_lifted`.
- Courtyards are kept, but a footprint made of several separate polygons keeps only its largest one.

## How the code is organised

wallroofer is a separate Python program in the [wallroofer](..) folder. It does not use roofer's C++ code, which is still in this repository unchanged. The roof fitting is a new method that builds on the simple roof shapes of [historical_city_model](https://github.com/saabismi/historical_city_model).

| File | Task |
|---|---|
| `cli.py` | The `wallroofer` command: reads the data, runs the steps, writes the results |
| `roofs.py` | Roof fitting |
| `site.py` | Style choice, front, walls and roof of a real building |
| `tower.py` | Water towers |
| `geometry.py` | Geometry of windows, balconies and other details |
| `georef.py` | Placing your own models with control points, and fitting them to the terrain |
| `scans.py` | Which buildings are under a scan or an own model |
| `gltf.py` | glTF tiles, and reading models |
| `data/` | Styles, rules and textures |

To run the tests: `python -m pytest wallroofer/tests`
