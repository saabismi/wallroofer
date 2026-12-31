# Generator issues and plans

Updated 2026-12-31 14:46 (Helsinki time)

This is the to-do list for the generator.

- **Issues** get fixed when a program's thread is doing other work anyway.
- **Plans** are started only on a specific command. Threads are free to ask whether a plan should be done.
- The tables give the overview. The full descriptions are under **Issue details** and **Plan details**.

## Issues

| # | Programs | Issue | Status |
|---|---|---|---|
| I1 | landcoverer | Power lines are read as trees | Open |
| I2 | landcoverer | Vegetation under power lines must stay low | Open |
| I3 | landcoverer | Pylons must not stand on roads, paths or buildings | Open |
| I4 | landcoverer, wallroofer | No vegetation under petrol station canopies | Open |
| I5 | landcoverer | Chain link fences fail at corners and bends | Open |
| I6 | landcoverer | Rock texture needs more rock, less grass | Open |
| I7 | wallroofer, landcoverer | Office building at Tietäjäntie and Kalevalantie is too small | Open |
| I8 | wallroofer | Drop Espoo outlines with unknown year, and cut too new extensions | Open |
| I9 | landcoverer | Trees reach over roads and paths | Open |
| I10 | wallroofer | Connecting parts at Jämeräntaival 5 and 7 are too tall | Open |
| I11 | landcoverer, roader | Outlines of too new buildings show in the ground cover | Open |
| I12 | landcoverer | Reeds hover in the air next to the Lehtisaarentie bridge | Open |
| I13 | roader | The Lehtisaarentie bridge lacks a railing on one side | Open |
| I14 | roader | Sidewalk ends are open, so you can see under the surface | Open |
| I15 | roader, viewer if needed | Some bridges and underpasses drop you down when driving | Open |
| I16 | roader | A grass island at Tapiolantie and Merituulentie is paved | Open |
| I17 | roader | An underpass is missing on Merituulentie | Open |
| I18 | roader | A lane in the Merituulentie tunnel is gravel; tunnels must never be gravel | Open |
| I19 | roader, landcoverer | Deep construction pit at Hakalehdon koulu; fill it smoothly to the surrounding height | Open |

An issue can belong to several programs. It stays open until every part is done.

## Plans

| # | Programs | Plan | Status |
|---|---|---|---|
| P1 | new program | Command center: a GUI for the three programs, using your own data or downloading it automatically | Proposal written, waiting for your opinion |
| P2 | roader | Street lights: poles and lamps, as their own command after roader | Plan written, waiting for your pole and lamp models and type table |
| P3 | roader (suggested) | Street signs and bus stops | Idea only |
| P4 | roader (likely) | Train tracks, for a later area | On hold |
| P5 | viewer | VR viewing with the Varjo headset | Plan written |
| P6 | roader, landcoverer | Remaining Maastotietokanta features: piers, sports areas, chimneys, masts and towers, reeds, boulders and rocks, storage areas, more marsh detail | On hold |
| P7 | wallroofer | Hand-read facades of more large buildings from photos | On hold |
| P8 | all, viewers | Name tiles by real coordinates, 200 m tiles by default, any extent can be extended later | Done 2026-12-31 (branch tile-names). Needs one whole-area run |
| P9 | all | One shared .toml config file for wallroofer, roader and landcoverer | Done 2026-12-31 (branch tile-names) |
| P10 | all, viewers | The programs must not rely on the Godot viewer's folder | Done 2026-12-31 (branch tile-names) |

## Issue details

### I1: Power lines are read as trees
Power lines in the point cloud, at least the high-voltage ones, are read as trees by landcoverer. In the viewer you see power line pylons and equally tall trees following the same path. Wires and pylons must not become trees.

### I2: Vegetation under power lines must stay low
There can be trees under power lines, but they have to be cut to a certain height, as in real life. Often there should be no trees at all, only bushes at most. No maximum height has been given yet.

### I3: Pylons must not stand on roads, paths or buildings
A rule for all power lines. A pylon that would land on a road, path or building is moved to the closest suitable spot. It is never removed.

### I4: No vegetation under petrol station canopies
Canopies must never have grass or any other vegetation under them. Seen at least at the Esso in Niittykumpu (canopy E376671_N6672537). Applies to every station. The Neste canopy on Miestentie is not in the footprints, so wallroofer has to pass it on too.

### I5: Chain link fences fail at corners and bends
The fences don't line up at corners or where a line stops being straight. Even at some corners of about 90 degrees the fence makes an extra loop around the corner.

### I6: Rock texture needs more rock, less grass
The exposed rock and cliff ground texture should show more cliff and less grass.

### I7: Office building at Tietäjäntie and Kalevalantie is too small
Building E378178_N6674063 is much larger in reality, about 34 x 74 m (E 378170-378204, N 6674016-6674090). The outline came from Espoo's current data (768 m2, a strip along the west side, placeholder year 1965). The MML maps of 2005, 2007 and 2009 have it whole (2329 m2; 2007 file, rakennus fid 340). The footprint script keeps MML's outline only if Espoo covers under 30 % of it, and here it was 32 %. To do: fix the outline, then the roofs (raised roof ring, two areas of sawtooth skylights), then run landcoverer again for the tile, which now has bare soil and plants where the building stands. Other outlines that may be wrong in the same way, to be checked against the photo: E376607_N6671626, E379534_N6672560, E378180_N6671986, E379609_N6672634.
Pictures: I7_*.png.

### I8: Drop Espoo outlines with unknown year, and cut too new extensions
Buildings with an unknown year in Espoo's data must not be taken from it; MML's outline replaces them. There are 59. 45 get MML's 2005 outline directly. 12 are partly covered by a neighbour's outline, so the missing part must be filled from MML or they would disappear. 2 small ones (E377329_N6674137, E378371_N6671845) are not on the 2005 map and drop out.
Later extensions: Espoo has no survey or update date, so the footprint script lists (it doesn't cut) dated buildings with over 50 m2 that neither MML 2005 nor 2009 shows. Claude looks at the 25 found once against the 2005 photo, cuts what is too new and saves the outlines, so later runs keep them without Claude.
Lists and script: I8_check_footprints.txt and .py.

### I9: Trees reach over roads and paths
Tree meshes can end up partly on top of roads and paths. Add a safety check with a smallish buffer around every road and path where no tree is placed. Bushes reaching onto roads can stay for now, since that isn't always unrealistic. Reading: the buffer is for trunks and low branches, so a tall crown may still hang over a road. No width given.

### I10: Connecting parts at Jämeräntaival 5 and 7 are too tall
The parts connecting the main blocks should be lower, in general about one storey. Jämeräntaival 3 (white roof) has good looking roofs and is the model. 5 and 7 are the similar buildings with a slightly different roof colour.
Picture: I10_jamerantaival.png (E 380070, N 6674288, heading 131).

### I11: Outlines of too new buildings show in the ground cover
Where the 2005 photo shows buildings that didn't exist in 2004, the ground cover still repeats their footprints. This is unwanted and the generators should be changed. Such lots should get generic "joutomaa" (wasteland) trees and bushes.
Picture: I11_new_building_shadow.png (E 380035, N 6674119, heading 2).

### I12: Reeds hover in the air next to the Lehtisaarentie bridge
Reeds float above the water or ground beside the bridge.

### I13: The Lehtisaarentie bridge lacks a railing on one side
The bridge has a railing on one side only.

### I14: Sidewalk ends are open
Where a sidewalk ends it doesn't, at least not always, have a closing face, so you can see under the surface from the end.

### I15: Some bridges and underpasses drop you down when driving
Sometimes underpasses and overpasses can be driven on, and sometimes you drop down from them in Godot. Probably a geometry problem and not only a Godot one.

### I16: A grass island at Tapiolantie and Merituulentie is paved
One of the islands in the intersection should be grass.

### I17: An underpass is missing on Merituulentie
A path runs in a narrow walled cut straight through the road, with no deck over it.
Picture: I17_merituulentie_underpass.png (E 378313, N 6672929, heading 344).

### I18: A lane in the Merituulentie tunnel is gravel
One lane is gravel in the tunnel under the buildings in Tapiola. General rule: a tunnel can't be gravel in any situation.

### I19: Deep construction pit at Hakalehdon koulu
The school looks fine for having been generated only from aerials and rules, but the lot has a deep pit that shouldn't be there. It is in the point cloud because the school was demolished by 2008 and new construction had begun. Fix for this spot: identify the pit and lift the terrain, interpolating from the heights right next to it. It should be fairly smooth but not completely flat.
Picture: I19_hakalehto_pit.png (E 378053, N 6672441, heading 87).

### I20: Neste Otaniemi canopy
At least on this canopy you can see through some faces from their opposite side. The stepped shape is only on the long side; it should continue all the way around the canopy, also around the ends, with a curve if needed.

### I21: Grassy areas look flat
There should be small, simple grass objects in grassy areas, except in parks. Now the terrain looks quite flat, with almost no grass plants.

### I22: Car steering at speed
In the Godot viewer, the maximum steering angle of the car must not get smaller as the speed rises; now it is annoying to drive fast because the car doesn't steer properly. The same fix is wanted in Historyviewer (H10 in that repository's issues-plans.md).

### I23: Piers must reach the shore
Piers should be extended to the shore even when the image they are read from, or the Maastotietokanta data, doesn't take them all the way there. To be done when landcoverer gets generator changes next.

### I24: Invalid value in cast at cli.py:199
The wallroofer run prints this warning, reproduced at least once by Samuli on 2026-12-31:
RuntimeWarning: invalid value encountered in cast
  (i0, j0), (i1, j1) = (np.floor((np.array(p) - self.low) / self.cell).astype(int) for p in ((x0, y0), (x1, y1)))
Claude's reading, not checked: a point or bounding corner with NaN or infinite coordinates, or a cell size of zero, turns into an invalid integer cell index. Find the input that produces it, check that the run still skips or handles it cleanly, and check whether any building is affected. Owner: buildings.

## Plan details

### P1: Command center
A GUI "hub" for the three programs that sets the toml parameters. You can use your own data, or have the program download the needed data for the area automatically; it should check that the data covers the whole area. An .exe with several tabs, settings saved on close. A file location is given once and goes to each program's config; configs of different areas can be saved and loaded. GeoPackage or shapefile fields and values can be defined for data that isn't Espoo's or MML's (another Finnish city, or outside Finland). The three programs must still run without it. Proposal: https://claude.ai/artifact/3aq4fFNDcfdEgiBYeCGEoL

### P2: Street lights
Pole and lamp are separate objects, chosen by separate logics (one pole can carry different lamps in different places and the other way round), using your hand-made models. It runs as its own command after roader. It must work without your painted light layer but can use it, adjusting positions to roader's roads. There is a third type for the light source (mercury, high or low pressure sodium, metal halide; no LEDs in 2004). You split the models into poles and lamps and give a table of types; the QGIS area layer is made together after that. Espoo's present poles are not used at first. Night lighting in Godot is not a priority. Plan: https://claude.ai/artifact/7H1LBArQwRMx8sWbxMB99y

Street lights should also be added to Historyviewer when roader gets them (HP1 in the historical_city_model list).

### P3: Street signs and bus stops
You asked where street signs, street lights and bus stops belong. The unanswered suggestion was an optional step in roader. An idea only, not a decision to build.

### P4: Train tracks
The current area has no train tracks, but a later area will. roader is the likely place, since it already handles heights along lines, bridges and underpasses. Tracks would need their own line type with a fixed width, kept out of junctions, parking and markings. Not yet checked: the railway layer in the 2007 MML data. A test area with tracks is needed.

### P5: VR viewing
Viewing the model with your Varjo headset in tapio-ota-viewer. A plan exists and waits for your go-ahead.

### P6: Remaining Maastotietokanta features
Piers (never remove one just because MML lacks it; check the 2005 photo first), sports areas, chimneys, masts and towers, reed symbols, boulders and rocks in water, storage areas, further marsh detail. Use the 2007 edition, nothing newer than 2009.

### P7: Hand-read facades of more large buildings
Read the facades of more large buildings from the photos by hand, as was done for some of them. On hold until you say so.

### P8: Tile naming and the generated area
Today tiles are 150 m and numbered from one origin, so names don't say where a tile is, extending west or south gives negative numbers, and separately started areas don't match.
- Each tile is named from where it is in the project's metric coordinate system: its south-west corner in hundreds of metres. For example 3792_66738 is the tile with its corner at E 379200, N 6673800.
- Tiles are 200 m x 200 m by default; the size is a setting.
- A given extent is not exact: every tile needed to cover it is generated, so there may be a little extra. This makes it easy to extend the area at any time.
- By default the UTM zone is taken from the middle of the first extent. Setting your own EPSG code must be possible. In Finland this is ETRS-TM35FIN, which is UTM zone 35 in practice, used for the whole country. An area that later grows past a zone edge stays in the same zone.
- The programs write a master file, never edited by hand: projection, tile size, a fixed Godot origin and the list of tiles. The origin must not move when the area is extended, and keeps Godot's numbers small.
- Limits: projection and tile size are fixed per project, and changing either renames everything. Projects in different projections can't be merged without regenerating.
- To take into account: the viewers (Godot and Historyviewer) must follow the new names and size. The old hand-made layers compared with B, N and V are on 150 m tiles and won't line up without being re-cut. Everything needs one new whole-area run.
- Why 200 m: nicer names, about 330 tiles for the current area (about 600 at 150 m, 1,300 at 100 m), and fewer files and draw calls for old hardware. Not measured in Historyviewer.

- Done: `tile-size`, `epsg`, `origin` and `extent` are settings, and the programs write the area file (`examples/areas/tapiola_otaniemi_keilaniemi.json`, 380 tiles). The origin is the zero point that the old tiles had, so the scans and the hand-made layers stay where they were. In Godot the old 150 m layers can still be compared with B, N and V: an old tile is swapped when its middle is inside a new one, so the edges don't match exactly.

### P9: One shared config file
Combine the .toml files into one, so that the programs no longer have their own. The file is organised mainly around data sources, not around programs: an input such as the point cloud is written once, and every program that needs it uses it. It must still be possible to give a program different data from the others, for example another point cloud. Each program also has its own section, to some extent, for the settings that are only its own. Shared things (area, data paths, tile size, projection, output and viewer paths) are written once. Today each program has its own file and rejects keys it doesn't know. The example configs, docs and run_all.bat have to follow. It touches P1, whose proposal writes three separate files, and fits well together with P8.

Done: `examples/tapiola_otaniemi_keilaniemi.toml` and `examples/otaniemi.toml` replace the seven old files. The layout and a template are in docs/usage.md. otaniemi_dense.toml is now a commented line in otaniemi.toml.

### P10: The programs don't rely on the Godot viewer's location
The programs should not depend on where the Godot project is, or on it existing at all. run_all.bat had the viewer's path written into it and copied each program's tiles there, roader's before landcoverer ran. Each program should take the earlier program's output straight from that output folder, so the whole run works without any viewer. Copying to the viewer is done by you by hand.
Partly done on 2026-12-29: run_all.bat no longer copies to the viewer, and landcoverer reads roader's tiles from roader's output folder. Still open: the configs read the tile grid (manifest.json), the scans (models.json) and the plant models from the viewer's folder.

Done: the tile grid comes from the area file. The scans and the plant models are copies in testdata (`scans.json` and `plant_models`). When you change a scan's place in the viewer, copy its models.json there again. landcoverer now always copies the plant models beside its tiles.
