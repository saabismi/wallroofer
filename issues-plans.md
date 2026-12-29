# Generator issues and plans

Updated 2026-12-29 21:27 (Helsinki time)

This is the to-do list for the generator.

- **Issues** get fixed when a program's thread is doing other work anyway.
- **Plans** are started only on a specific command. Threads are free to ask whether a plan should be done.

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
