"""The report as map layers for QGIS: where every width, height and surface comes from, and how sure it is."""
import logging
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import shapes
from .paths import MARK

log = logging.getLogger("roader")
CHECK = "check first"
COLOURS = {CHECK: ("#d7301f", "Check first"), "assumed": ("#fdae61", "Partly or mostly assumed"), "ok": ("#74c476", "Measured"),
           "set by hand": ("#6baed6", "Changed by hand")}


KINDS = {"lanes": ("#4d4d4d", "Lanes"), "sidewalk": ("#f16913", "Sidewalk"), "footpath": ("#41b6c4", "Footpath"), "parking or yard": ("#807dba", "Parking area or yard")}


def symbol(name, colour, alpha=170):
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    options = dict(color=f"{r},{g},{b},{alpha}", style="solid", outline_color="60,60,60,255", outline_style="solid",
                   outline_width="0.2", outline_width_unit="MM")
    rows = "".join(f'<Option name="{k}" type="QString" value="{v}"/>' for k, v in options.items())
    return (f'<symbol name="{name}" type="fill" alpha="1" clip_to_extent="1" force_rhr="0">'
            f'<layer class="SimpleFill" enabled="1" locked="0" pass="0"><Option type="Map">{rows}</Option></layer></symbol>')


def look(attribute, classes):
    """A QGIS style that colours a layer by the values of one attribute."""
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'><qgis version=\"3.22.0\" styleCategories=\"Symbology\">"
            f'<renderer-v2 type="categorizedSymbol" attr="{attribute}" enableorderby="0" forceraster="0" symbollevels="0"><categories>'
            + "".join(f'<category render="true" symbol="{i}" value="{v}" label="{label}"/>' for i, (v, (_, label)) in enumerate(classes.items()))
            + "</categories><symbols>" + "".join(symbol(i, c) for i, (c, _) in enumerate(classes.values()))
            + "</symbols></renderer-v2><blendMode>0</blendMode><layerGeometryType>2</layerGeometryType></qgis>")


def status(why, sure, edited):
    return CHECK if why else "set by hand" if edited else "ok" if sure >= 0.6 else "assumed"


def road_rows(roads, chosen):
    rows, areas = [], []
    for i, name in enumerate(roads.ids):
        if name not in chosen:
            continue
        found = [(c, c.line == i) for c in roads.chains if (c.line == i).any()]
        if not found:
            continue
        c, on = found[0]
        number = next(n for n, o in enumerate(roads.chains) if o is c)
        e, style = c.edges, roads.styles[i]
        seen, used = float(e.seen[on].mean()), float((c.used[on] > 0).mean())
        chain_seen = float(e.seen.mean())
        by_hand = "width" in style["changed"]
        width_source = "set by hand" if by_hand else "photo" if seen > 0.6 else "photo, partly continued" if seen > 0.2 else \
            "continued from the visible part" if chain_seen > 0.1 else "assumed from the class"
        width_sure = 1.0 if by_hand else round(0.3 + 0.6 * seen, 2) if seen > 0.2 else 0.4 if chain_seen > 0.1 else 0.2
        level = int(roads.levels[i])
        bridge = next((b for b in roads.bridges if roads.chains[b["chain"]] is c and on[b["first"]:b["last"] + 1].sum() > 1), None)
        guessed = any(b.get("assumed") and m == number and on[at] for b in roads.bridges for m, at, _ in b["under"])
        height_source = "assumed clearance under the bridge" if guessed else "point cloud" if used > 0.4 else "between measured heights"
        height_sure = 0.2 if guessed else round(min(0.95, 0.4 + used), 2)
        surface, surface_sure, surface_source, warm = roads.surface[i]
        walks = [w[on] for w in e.walk_source]
        size = [(np.where(w != "", (e.outer - e.lane)[s][on], np.nan)) for s, w in enumerate(walks)]
        sources = sorted({str(v) for w in walks for v in w if v})
        steep = float(np.abs(c.grade[on]).max()) if on.sum() > 3 else 0.0
        why = []
        if guessed:
            why.append("no usable height points under the bridge")
        if width_sure <= 0.2 and on.sum() > 15:
            why.append("the road can't be seen in the photo")
        if steep > 0.18 and c.kind == "car":
            why.append(f"the road is very steep, {steep:.0%}")
        if surface_source == "photo colour" and surface_sure < 0.6 and c.kind == "car":
            why.append("asphalt or gravel is a weak guess")
        sure = round(min(width_sure, height_sure, surface_sure if surface_source != "road class" else 1), 2)
        rows.append(dict(
            id=name, status=status(why, sure, style["changed"]), why="; ".join(why), confidence=sure, line_source="photo" if name.startswith(MARK) else "map", road_class=str(roads.classes[i]), style=style["name"], level=level,
            lane_width=round(float(e.lane[:, on].sum(0).mean()), 2), width_source=width_source, width_confidence=width_sure, seen_percent=round(100 * seen),
            sidewalks=int(sum(np.isfinite(v).mean() > 0.3 for v in size)),
            sidewalk_width=round(float(np.nanmean(np.concatenate(size))), 2) if sources else None, sidewalk_source=", ".join(sources),
            surface=surface, surface_source=surface_source, surface_confidence=surface_sure, warmth=warm,
            height_source=height_source, height_confidence=height_sure, height_points=int(c.used[on].sum()),
            lowest=round(float(c.z[on].min()), 2), highest=round(float(c.z[on].max()), 2), steepest_percent=round(100 * steep, 1),
            moved=round(float(np.abs(e.shift[on]).max()), 2), bridge="yes" if bridge else "", file=f"roads/{name}.json"))
        areas.append(shapes.polygons(shapely.union_all([roads.outline(c, roads.pieces(c, i)) for c, _ in found])))
    return rows, areas


def lot_rows(lots, chosen):
    rows, areas = [], []
    for g, f in lots:
        if f["id"] not in chosen:
            continue
        surface, surface_sure, surface_source, warm = f["surface"]
        mapped = f["mapped"] > 0.3
        shape_sure = round((0.9 if mapped else 0.5) * (0.5 + 0.5 * f["visible"]), 2)
        why = ["asphalt or gravel is a weak guess"] if surface_source == "photo colour" and surface_sure < 0.6 else []
        if not mapped and g.area > 1500:
            why.append("large, but not in the map's parking areas")
        sure = min(shape_sure, surface_sure)
        rows.append(dict(id=f["id"], status=status(why, sure, f["edited"]), why="; ".join(why), confidence=sure, area=round(g.area),
                         place_source="map and photo" if mapped else "photo", shape_confidence=shape_sure, visible_percent=round(100 * f["visible"]),
                         surface=surface, surface_source=surface_source, surface_confidence=surface_sure, warmth=warm, height_source="point cloud, smoothed",
                         file=f"roads/{f['id']}.json"))
        areas.append(g)
    return rows, areas


def bridge_rows(roads, plan, chosen):
    rows, areas = [], []
    for b in plan.bridges:
        c = roads.chains[b["chain"]]
        name = roads.ids[c.line[b["last"]]]
        if name not in chosen:
            continue
        gap = min(b.get("gaps", []), default=None)
        why = ["the height of the lower road is assumed"] if b.get("assumed") else [] if b["under"] else ["no road found under it"]
        rows.append(dict(id=name, status=status(why, 0.6, False), why="; ".join(why), length=round(b["length"], 1), crosses=len(b["under"]),
                         measured_height_difference=gap, underpass=b["style"]["underpass"]["shape"] if b["slopes"] else "open ground",
                         height_source="between the measured ends", structure_source="assumed", confidence=0.6 if not why else 0.3))
        areas.append(b["deck"])
    return rows, areas


def area_rows(plan, where):
    rows, areas = [], []
    names = dict(lane="lanes", walk="sidewalk", foot="footpath")
    for k, g in [*plan.parts.items(), *((("main", "lot", m), g) for m, g in plan.lots.items())]:
        for p in shapely.get_parts(shapes.polygons(g.intersection(where))):
            rows.append(dict(kind=names.get(k[1], "parking or yard"), surface=k[2], level={"low": "lower road", "main": "ground", "deck": "bridge"}[k[0]]))
            areas.append(p)
    return rows, areas


def island_rows(plan, where):
    rows, areas = [], []
    for g, f in plan.island_rows:
        if g.intersects(where):
            rows.append(dict(status=status([], f["confidence"], False), confidence=f["confidence"], source=f["source"], surface=f["surface"], kerb="granite" if f["kerb"] else "", area=round(g.area, 1)))
            areas.append(g)
    return rows, areas


def mark_rows(plan, where):
    rows, areas = [], []
    for kind, source, sure, g in plan.mark_rows:
        if g.intersects(where):
            rows.append(dict(kind=kind, status=status([], sure, False), confidence=sure, source=source))
            areas.append(shapes.polygons(g))
    return rows, areas


def write(path, roads, lots, plan, chosen, where, crs):
    layers = dict(roads=road_rows(roads, chosen), parking=lot_rows(lots, chosen), bridges=bridge_rows(roads, plan, chosen), islands=island_rows(plan, where),
                  markings=mark_rows(plan, where), surfaces=area_rows(plan, where))
    layers = {k: v for k, v in layers.items() if v[0]}
    new = path.with_name(f"new_{path.name}")
    new.unlink(missing_ok=True)
    for name, (rows, areas) in layers.items():
        gpd.GeoDataFrame(rows, geometry=[shapely.multipolygons([p for p in shapely.get_parts(a) if p.geom_type == "Polygon"]) for a in areas], crs=crs).to_file(
            new, layer=name, geometry_name="geom", driver="GPKG", engine="pyogrio")
    looks = pd.DataFrame([dict(f_table_catalog="", f_table_schema="", f_table_name=name, f_geometry_column="geom", styleName=name, styleQML=look("kind", KINDS) if name == "surfaces" else look("status", COLOURS),
                               styleSLD="", useAsDefault=True, description="", owner="", ui="", update_time=pd.Timestamp.now(tz="UTC").floor("s")) for name in layers])
    import pyogrio
    pyogrio.write_dataframe(looks, new, layer="layer_styles", driver="GPKG")
    try:
        os.replace(new, path)
    except PermissionError:
        log.warning("%s is open in another program; the new layers are in %s", path.name, new.name)
    log.info("report: %s", ", ".join(f"{len(r)} {n}, {sum(v.get('status') == CHECK for v in r)} to check first" for n, (r, _) in layers.items()))
