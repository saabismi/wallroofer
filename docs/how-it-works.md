# How wallroofer, roader and landcoverer work

wallroofer makes buildings, roader makes roads and terrain, and landcoverer makes plants, ground and water. All three write tiles on the same grid. For running them, see [usage](usage.md).

All three read the same config file and the same area file, which `project.py` takes care of. It is the same file in each program, and a test checks that the copies don't differ. A tile is named by the map coordinates of its south-west corner in hundreds of metres. Positions in a tile are counted from its middle, and the middle's place from the area's fixed origin, so a tile stays as it is when the area grows.

## Why use wallroofer instead of roofer?

Roofer makes accurate, plain building models for mapping. It works best with a dense point cloud. If you have tried it with sparse data, you may have seen missing buildings, ragged roof parts, or towers where a tree reaches over a roof. And its models have no windows, doors or textures.

wallroofer aims at something else: buildings that look right when you walk or fly past them, even where the data is poor.

| | roofer | wallroofer |
|---|---|---|
| Point cloud | Dense. By default, buildings with under 1 point/m² are not reconstructed from the points | Sparse is enough. Tested with about 0.5 points/m² |
| Building without points | No model by default | Shape and height assumed from its style |
| Roofs | Any combination of planes found in the points | Flat, shed, gable, hip and arched roofs, and flat tops with steep sheet metal sides, combined where needed |
| Trees over a roof | Can become extra roof parts | Mostly ignored |
| Walls | Plain | Windows, doors, balconies, plinths and drainpipes |
| Overhangs | None: the roof ends at the footprint | Added, with a thickness that depends on the style |
| Textures | None | Shared 256 × 256 textures you can replace |
| Output | CityJSON | glTF tiles and a manifest |
| Editing afterwards | Change parameters and run again | Edit one building or a whole style, or use your own model |

**Use roofer when** you need measured geometry: volumes, solar analysis, city models with standard levels of detail, or complex roofs from dense lidar. wallroofer simplifies small roof details away and invents its walls.

## wallroofer step by step

1. **Collect the points of each building.** Building points inside the footprint give the roof. Ground points around it give the ground height. On a slope the uphill side counts, so doors and windows are not buried, and the plinth reaches down to the lowest ground.

2. **Fit the roof.** The program first tries to explain all points with one flat, shed, gable, hip or arched roof, or a nearly flat or low hipped top with steep sheet metal sides. Points far from the roof, such as branches, count only up to a limit, so a few of them cannot pull it out of place. It then tries to cut the footprint into parts with straight lines, along the building's own walls or parallel to them. The most useful cut is made first, and a cut stays only if the points fit clearly better with it. Neighbouring parts that one roof explains almost as well are joined again. A house gets at most about ten parts, a large campus building up to sixty. Finally the borders between the parts are moved to the nearest walls where the points allow it, so a low corridor does not get a strip of the higher roof beside it. Two halves of a gable that were fitted at slightly different heights, for example because of a raised cap on the ridge, are made to meet in one ridge. A step that is real stays, and when it is lower than 1 m its side is sheet metal instead of wall. That is why sparse data gives a simple roof rather than a messy one. A roof part less than 1.2 m wide joins the part beside it, unless its own points show that it is really there.

   **Domes.** With a dense point cloud, a round or oval dome on a flat roof is found and drawn as a smooth dome, and the rest of the roof stays flat. This happens only when the points follow the dome closely. The 2008 cloud (about 0.5 points per m²) is usually too sparse for that, so a dome becomes a gable or a flat roof with it.

   **Denser clouds.** From about five points per m², branches over a roof are recognised and left out: points on a roof lie flat with their neighbours, and points in a tree do not. After that at most four points per m² are used for the roof of each building. More would make the run slower without a better fit.

3. **Fill the gaps.** With 6–19 points on a small building, the points give the height and the style gives the roof shape. With fewer than 6 points, everything comes from the style. The style also gives the shape when a building under 100 m² would get a shed roof steeper than 15 degrees. That usually means some points under the footprint are from the ground.

4. **Choose a style.** Rules use the building's use class, length, area, roof slope and storeys. For example, a low residential building at least 24 m long becomes a row house. Storeys are counted from the average height as well as the lowest part, so a tall building with a large low hall is not taken for a shop. A large round building that is over 25 m tall or has no roof points becomes a water tower (`17_vesitorni`); the point cloud usually leaves out something that tall. Its height always comes from the style and should be checked. Buildings that share at least 1 m of wall are taken as one complex and get the wall material of the largest one, unless a building file says otherwise. Connected buildings in other tiles are studied for this too, so one tile gives the same walls as a full run.

5. **Find the front.** The entrance goes on a long free wall near a road; roads up to 80 m away count. Two rules come before that:
   - *Highways are ignored.* The entrance is chosen from the smaller roads. If a small road runs between the building and a highway, the entrance can face it. Only a wall with a highway straight in front, within 80 m and with no smaller road or path between, is avoided when the building has another free wall.
   - *In the wing.* If a long, narrow building has a small wing in the middle part of a long side, the entrance goes in the end of the wing, even when the road is on the other side. The door is in the middle, with no ground-floor windows beside it. "Long" means at least 20 m and 2.2 times the width. The wing may take up to about a third of the length. Other buildings with small extensions are not affected.

   - *In the closed porch (kuisti).* A detached house from the 1940s or 1950s (style `01_rintamamiestalo`) with a small closed porch has its door there.
   - *Under the high side of a garage roof.* When the points show which way the roof of a garage slopes, its doors go in the wall on the high side, even when the road is on another side, and the floor is level with the ground in front of them. Without points the road decides, and the roof rises towards the doors. This applies to styles with `"high_side": "front"`, such as `12_talousrakennus`.

   - *Where a map shows doors.* With a `door-source`, the front is the side with the most known doors, and the doors go in the places the map shows.

   Walls against another building get no windows.

6. **Dress the walls.** Windows are spaced evenly on the long walls and kept away from corners. Short ends get one or two, or none, depending on the style. Windows and doors are cut into the wall and set 0.1 m deep. 

   **Storeys** share the whole height between the plinth and the eaves. When the usual storey height would leave a bare strip under the roof, there is one storey more, or each storey is a little higher.

   **Known number of floors.** If the footprints have the number of floors from the building register, a building gets exactly that many. Height that is left over becomes a slightly higher plinth or wall above the top windows, never one more floor. The number is not used when the storeys would come out far too low or high, for example when the register describes a newer building on the same site. The buildings of your own footprints (`origin` is `own`) keep their storeys, since they were checked one by one.

   **Detached houses of the 1940s and 1950s** (style `01_rintamamiestalo`) follow their own rule. The whole main part gets one gable roof at one height, and the closed porch gets a lower gable of its own. There is always one full storey, and the second storey is inside the roof, with a window in each gable. In a style file this is `"one_roof": true`, and `porch_part` says which part describes the porch.

   **Blocks of flats** outside your own footprints get their windows by stairwell. The stairwells are at the known doors, or evenly spaced where none are known. On both sides of each one come the same windows and balconies, in mirror image, and the stairwell itself has small windows between the floors. The order is under `rhythm` in the style. A flat has one column of balconies: two stand side by side only where the flats on both sides of a stairwell meet. Recessed balconies are white inside, with a panel and a rail in front, so that they don't look like stairwells.

   **On a slope** the plinth reaches down to the ground. Where it would be taller than a whole storey, the wall continues down with normal windows and at least 0.3 m of plinth stays visible below it. A plinth over about 1 m tall gets low basement windows that match the windows above. Entrances are at ground level, and no window is placed below the ground.

   **Above lower parts.** Where a wall rises above a lower part of the same building, it gets windows on the storeys that are clear of the lower roof. Small houses with a closed porch are an exception.

   **No room, no windows.** A wall gets windows only where there is at least 1.5 m of building behind it at that height. A thin wall or a narrow raised strip on a roof stays bare.

   **Steps end on the ground.** A door above the ground gets a landing and steps down from it. Where the ground falls away in front of the lowest step, more steps are added until they reach it.

   **Doors of the period.** The style says what kind of door goes where, and the building's year and purpose turn it into a door of its own time: an oak door with a large window for a block of flats from the 1950s, a brown metal door with two windows for one from the 1970s, vertical planks for a detached or row house. A building without a year in the register gets that of the nearest one within 50 m, and otherwise the middle of its style's years. The register's year 1900 means that the year is unknown. `year_from` in the report tells which it was.

   **Frames.** Walls of red planks always get white windows and doors, whatever the style says.

7. **Add the roof edge and details:** overhangs, chimneys, and drainpipes at the corners of the long walls. Pieces of the footprint narrower than 1.5 m are treated as walls without a room. If another wall is in line with the end of such a piece, at most 8 m away, the roof continues straight between them. Otherwise the piece is covered only to its own width, without an overhang. Large chimneys are never guessed from the points; add them by hand in the building's file, see [usage](usage.md).

8. **Write the tiles.** A building goes whole into the tile that contains its centre.

### What wallroofer measures and guesses

| Comes from data | Assumed |
|---|---|
| Footprint, ground height, roof shape and height (with enough points), building use | Style, materials, colours, windows, doors, balconies, overhangs, drainpipes, chimneys |

`report.json` says for each building where the roof came from and how well it fits, and gives a confidence from 0 to 1 for the style and each assumed feature. These confidences are rough estimates set by hand, not statistics.

In five 150 m test tiles in Otaniemi (47 buildings), 94% of the building points were within 0.3 m of the fitted roof. Four of the buildings had too few points and got an assumed roof.

### wallroofer's known limits

- Building age is not known, so a style can be from the wrong decade. Neighbouring buildings of the same type look alike.
- Small roof details such as dormers and ventilation rooms are often left out.
- Curved roofs and walls become flat or straight pieces.
- A roof measured less than 2.2 m above the ground is lifted to that height. The report counts these as `roofs_lifted`.
- Courtyards are kept, but a footprint made of several separate polygons keeps only its largest one.

## roader step by step

roader makes roads, sidewalks, kerbs, parking areas, bridges and the terrain. The map lines say where a road is, the orthophoto how wide it is and what it is made of, and the point cloud how high it lies.

1. **Edges.** The photo is compared with the colours along the map lines, and each side of a road is followed as one smooth line. Where trees, shadows or cars hide the edge, the visible part continues. Where nothing is visible, the map class gives the width.

2. **Sidewalks.** A sidewalk is made where a footpath line touches the road, or where the photo shows a paler strip along a street. The strip must be at least 30 m long and lead to a footpath somewhere, and there must be no separate footpath within 12 m beside it. Otherwise it is a worn road edge. Gaps in the strip are filled, but not where the photo clearly shows no sidewalk for more than 15 m. Only roads with the style `03_street` get sidewalks from the photo. On the others only the map lines count. If there is grass between them, the footpath stays separate and is not raised.

3. **Islands and slip lanes.** Islands and medians come from grass or paving seen between the lanes, from places where the road lines split, and from the gap between the halves of a zebra crossing. All get a granite kerb. A median takes its width from the photo, and it opens where a crossing goes through. Where the map draws a divided street as one line, the other carriageway is found from a zebra crossing that goes on beyond the first. Junction corners and slip lanes follow the visible asphalt as smooth curves.

   **Missing paths.** A thin paved line in the photo that crosses grass and joins known roads or paths becomes a path, even if the map does not have it.

   **Where paths meet.** Foot and bike paths join each other with a small curve, with a radius of up to 3 m and less in a sharp fork. They meet car roads at a sharp corner. A path ends at the edge of the road, and the road goes on under a crossing. A path doesn't cover the tip of an island, but one through the middle of an island stays.

4. **Parking areas and yards.** Open hard surfaces beside a road become parking areas or paved yards. The map says where a parking area is, and the photo gives its shape. In the shade, photos of other years show what is there, if there are any, and the area continues to the wall or the trees. Grass strips and hedges stay between parking areas and roads, and between rows, where they get one even width. Larger islands are made only where the photo shows them, and holes under 5 m² are filled. A roof in the point cloud with ground points under it comes from a later survey and does not block a parking area.

   **Shape of parking areas.** An asphalt area of 300 m² or more gets a clean outline fitted to the photo, with straight sides and even curves. A corner is added only when it makes the fit clearly better, so a really jagged area comes out a little too clean on purpose. Gravel areas and small ones only lose their spikes. A short missing way from the area to a road, up to 22 m, is added, but not if a road of the map already ends at the area. A bus stop or lay-by beside a parking area belongs to the road.

   **Parking spots** are laid out from the shape of the area, on asphalt areas over 200 m² and only with a sharp enough photo. They are 2.5 x 5 m and go along the grass strips first, then along the sides, then back to back. Without a long grass strip, several layouts are tried, and usually the one with the most spots is taken. Ways in, passages between two parts of an area and the ends of rows stay free, so every spot can be reached. Old paint in the photo only helps to choose between layouts.

   **Driveways and yards.** Paved ground within about 22 m of a building becomes a yard, if the photo shows it clearly and no tree crown covers it. Every house over 50 m² that is not next to a street or path gets the cheapest way there over paved ground. The nearest houses come first, and later ones continue from their driveway, so it runs unbroken to the furthest house. Driveways don't join highways and don't go down banks steeper than about 28 %. A yard that no way leads to is left out. A yard drawn by hand replaces what the photo shows, and with the surface `none` nothing is paved there except roads and paths. A road or path that lies mostly inside a drawn yard, with more than 60 % of its length, gets the yard's surface.

5. **Surface.** The highest road classes are always asphalt. For the others the warmth of the colour in the photo decides between asphalt and gravel.

6. **Heights.** All roads are solved together from the ground points, so that they are smooth along their length and meet at junctions. A road under a bridge that has no points of its own gets the usual clearance.

7. **Bridges.** A bridge is made where a map line is marked as running above another road. The deck, side walls, railings and columns are assumed from the style of the road.

   **Through buildings.** A map road that runs more than 5 m inside a building stays at the level of the ground around it, also where the map marks it as below ground. The building gets an opening: 4.5 m clear for roads and 3.0 m for paths. Roads less than 7 m apart share one opening, with a paved, kerbed island and pillars every 8 m between them. The widths inside come from the road class, because the photo shows the roof. roader writes the openings in `passages.geojson`, and wallroofer cuts them.

   **Zebra crossings and lines.** Crossings are found in a sharp photo from the 1 m rhythm of their stripes. Lane markings are followed in the photo, and hidden ones are filled in with the Finnish Road Administration's guideline *Tiemerkinnät* (TIEH 2000005-04), in force from 1 March 2004. The paint is geometry 12 mm above the surface.

8. **Terrain.** The road areas are cut out of the terrain, and the terrain shares its edge points with them. It can't come through the road, and there is no gap. With sea areas, the ground under the sea is flat, 1.5 m below zero.

9. **Stairs.** The list of outdoor stairs gives the position, the width and the heights of the bottom and the top. roader makes the steps, landings, retaining walls and handrails of the stairs on paths. Where the top would end in the air, there is a platform to the nearest wall or level ground, wallroofer puts a door where stairs or a platform meet a wall, and missing steps are added at the foot. The ground is shaped to all stairs of the list, also to those that wallroofer draws beside buildings, and a footpath that runs up stairs follows them. At a retaining wall the ground steps inside the wall.

10. **Ditches, embankments and cliffs.** The map says where they are, the point cloud how high and exactly where. A ditch is moved to the lowest ground within 3 m of its line and falls in one direction. Where a road, a yard or a building covers it, it is in a concrete pipe with open ends. An embankment gets a sharp foot and a sharp edge, and a cliff an almost upright face.

11. **Write the tiles.** The photo is studied for the whole area on every run, so a road looks the same on both sides of a tile border.

### What roader measures and guesses

| Comes from data | Assumed |
|---|---|
| Where roads run, visible edges, heights where there are ground points, visible sidewalks and grass islands, asphalt or gravel, visible crossings and lane markings, places of ditches, embankments and cliffs | Widths and pipes of ditches, hidden edges, hidden crossings and lane markings, places of parking spots, height and width of kerbs, the structure of bridges, the height and pillars of openings through buildings |

`roads_report.gpkg` gives the source and a confidence from 0 to 1 for each fact.

### roader's known limits

- The photo can't show kerbs. Their height and width come from the styles.
- A pale strip on asphalt can be mistaken for a sidewalk, and a sidewalk as dark as the road is not found.
- A paved traffic island that looks like the road can be missed, if the road lines do not split and no crossing goes through it.
- Parking areas under trees come out too small. So do those in deep shadow, unless photos of other years show them.
- The photo and the point cloud can be from different years. Something that was demolished in between can come out as a paved yard.
- The number of steps comes from the height of the stairs and a usual step of 16 cm, not from a count. Handrails follow a rule.
- Parking spots follow a rule, so their number and direction can differ from the real ones.
- There are no arrows, stop lines or hatched areas.

## landcoverer step by step

landcoverer makes everything on the ground that is not a building or a road: trees, forests, bushes, reeds, flowers, the ground itself, water and sports fields. The photos are only read. No photo ends up as a texture.

1. **Read the whole area.** Photos, points and maps are put on a grid of 1 m cells. This is done for the whole area on every run, so that neighbouring tiles agree.

2. **Leave out what is built.** Only the footprints decide what is a building. Where high points lie in an even plane without a footprint, the point cloud shows a roof that does not belong to the model, often a newer building. The cloud is ignored there, and the summer photo decides what grew on the site.

3. **Find the canopy.** Vegetation points 3 to 38 m above the ground are trees. Where the photo shows bright, colourless ground, the photo wins and there is no tree.

4. **Tell forests from single trees.** A closed canopy of at least 1,500 m² that is wider than about 14 m is a forest. Everything else is single trees, each at its own top with its own height and crown. Forests are cut into areas where the species or the undergrowth change, so that you can change one area at a time.

5. **Fill the forests.** Each area has a density and a height, and the trees are spread inside it. The point cloud shows only some of the tree tops, so the number of tops is multiplied by 2.9.

6. **Choose species.** A crown that is bright in the infrared photo before the leaves come out is evergreen. A colour photo from late autumn makes this more certain, if there is one. The rest is a guess from the size, the crown and the place: alders by the shore, pines on rock, fruit trees near houses. In a forest every tree is chosen from what is measured right there, so one kind of forest turns into another little by little, without a border. The map's symbols for coniferous and deciduous forest make the choice a little more likely within some 50 to 100 m of them, but the photos win where they are clear.

7. **Add low plants.** Saplings and bushes go in wild forests: the more closed the trees and the less is built or paved nearby, the more there are. Parks and yards get bushes where the point cloud has something low that is green in the photo. Reeds grow where the sea areas of the map look green, or where the late autumn photo shows dead reeds instead of open water, and tall grass and flowers in meadows. Marshes and the sides of ditches get tall grass, and marshes a few willow bushes.

8. **Choose the ground.** Each place gets one of eleven kinds of ground, such as lawn, worn grass, forest floor, meadow, marsh, rock or sand, from the map, the photo and the trees.

9. **Add what is drawn by hand** in the features file: sports fields, piers, hedges, flower beds and so on.

10. **Add what the map knows:** fences, pools, barriers on paths and power lines. A fence within 40 m of a main road (MTK classes 12111 and 12112) is a wooden noise barrier. By a regional road (12121 and 12122) it is one only if the point cloud shows something solid there. All others are wire mesh. A fence is moved to where the point cloud shows it, off the roads, and has an opening where a path goes through. A barrier stands across the nearest path, where the path is narrow. Heights of poles and pylons come from the point cloud. Water runs in the ditches that roader has made, and cliffs get a rough rock face.

11. **Write the tiles.** Plants stand on roader's terrain. Where roader has no tile, the ground points give the height.

### What landcoverer measures and guesses

| Comes from data | Assumed |
|---|---|
| Places and heights of single trees, density and height of forests, evergreen or not, kinds of ground, water, places of fences and power lines, heights of pylons | Looks of fences, barriers and poles, distances between wooden poles, species apart from evergreen or not, places of trees inside a forest, undergrowth |

`species_confidence` in the report says how sure the species of a single tree is.

### landcoverer's known limits

- In the Otaniemi data the infrared photo is from 2009, the point cloud from 2008 and the summer photo from 2005. A tree that was cut in between is missing, and one planted after 2005 is left out only where the photo shows open ground.
- With about one vegetation point on 4 square metres, small trees can be missing and crowns are rough.
- Without an infrared or late autumn photo every tree becomes deciduous.
- For Otaniemi, Tapiola and Keilaniemi the late autumn photo is a map made from oblique aerial photos of 6 November 2008 (© Lentokuva Vallas Oy). They were fitted to the map with a typical error of about 4 m, so small details can be in the wrong place. They are only read and never used as a texture. Birch can't be told from other deciduous trees in them, nor pine from spruce.
- The features file covers only what has been drawn into it, and the map only the most visible fences.
- Wooden poles stand about 45 m apart along the map's line; their real places are not known.
- In roader tiles made without `sea-source`, spots of ground can show through the water.

## How the code is organised

### wallroofer

wallroofer is a separate Python program in the [wallroofer](../wallroofer) folder. It does not use roofer's C++ code, which is in [3DBAG/roofer](https://github.com/3DBAG/roofer). The roof fitting is a new method that builds on the simple roof shapes of [historical_city_model](https://github.com/saabismi/historical_city_model).

| File | Task |
|---|---|
| `cli.py` | The `wallroofer` command: reads the data, runs the steps, writes the results |
| `roofs.py` | Roof fitting |
| `site.py` | Style choice, front, walls and roof of a real building |
| `tower.py` | Water towers |
| `parking.py` | Parking garages with an open top deck |
| `domes.py` | Domes |
| `doors.py` | Doors of the right period |
| `stairs.py` | Outdoor stairs. The same file as in roader |
| `facades.py` | Facades, recesses, columns and doors given in a building's file |
| `petrol.py` | Canopies, pumps, signs and roof letters of petrol stations |
| `extras.py` | Chimneys, canopies and other things added by hand |
| `geometry.py` | Geometry of windows, balconies and other details |
| `georef.py` | Placing your own models with control points, and fitting them to the terrain |
| `scans.py` | Which buildings are under a scan or an own model |
| `gltf.py` | glTF tiles, and reading models |
| `data/` | Styles, rules and textures |

To run the tests: `python -m pytest wallroofer/tests`

### roader

roader is in the [roader](../roader) folder.

| File | Task |
|---|---|
| `cli.py` | The `roader` command: reads the data, runs the steps, writes the results |
| `photo.py` | What the orthophoto shows: asphalt, gravel, trees and shadow |
| `network.py` | Road lines joined into long, smooth chains |
| `edges.py` | Edges of roads and sidewalks |
| `refine.py` | Grass islands, medians, slip lanes and wide corners seen in the photo |
| `islands.py` | Islands where road lines split and between the halves of a crossing |
| `second.py` | The other half of a divided street that the map draws as one line |
| `paths.py` | Footpaths that the map leaves out |
| `yards.py` | Driveways and yards |
| `marks.py` | Zebra crossings and lines |
| `clean.py` | Clean shapes of parking areas, with even grass strips and rounded islands |
| `spots.py` | Parking spots laid out from the shape of a parking area |
| `roads.py` | Widths, surfaces, sidewalks, heights and crossings of all roads |
| `shapes.py` | Areas of lanes, sidewalks, kerbs and parking |
| `heights.py` | Heights of roads and ground |
| `land.py` | Ditches, streams, embankments and cliffs of the map |
| `library.py` | Styles, surfaces and textures |
| `stairs.py` | Outdoor stairs, retaining walls and handrails. wallroofer has the same file, and a test checks that the two are equal |
| `tiles.py`, `mesh.py`, `gltf.py` | Building and writing a tile |
| `qgis.py` | The report |
| `data/` | Styles and textures |

To run the tests: `python -m pytest roader/tests`

### landcoverer

landcoverer is in the [landcoverer](../landcoverer) folder.

| File | Task |
|---|---|
| `cli.py` | The `landcoverer` command: reads the data, runs the steps, writes the results |
| `sources.py` | Reading photos, point clouds, maps and roader's tiles |
| `survey.py` | What grows and lies where |
| `plants.py` | The place of every plant |
| `features.py` | Things drawn on the map |
| `mapped.py` | Things that the map knows: fences, pools, barriers, power lines; and roader's ditches and cliffs |
| `street.py` | Models of noise barriers, path barriers, poles and pylons |
| `library.py` | Plant models and textures |
| `tiles.py`, `mesh.py`, `gltf.py`, `grid.py` | Building and writing a tile |
| `qgis.py` | The report |
| `data/` | Species, kinds of ground, models and textures |

To run the tests: `python -m pytest landcoverer/tests`
