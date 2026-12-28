"""The report as map layers for QGIS: what was read where, from which source, and how sure it is."""
import logging
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from .survey import regions

log = logging.getLogger("landcoverer")
CHECK = "check first"
STATUS = {CHECK: ("#d7301f", "Check first"), "assumed": ("#fdae61", "Partly or mostly assumed"), "ok": ("#74c476", "Measured"), "set by hand": ("#6baed6", "Changed by hand")}
GROUND = dict(deciduous="#3f7f3f", conifer="#7a6248", worn="#a89a62", lawn="#7cbf4b", meadow="#c3cf56", rock="#bdbdbd", moss="#7f9474", sand="#ecd9a0", reeds="#cfa040", soil="#6b4a2f", marsh="#5d8a7d")
TREES = dict(birch="#a6d96a", maple="#fdae61", linden="#d9ef8b", ash="#66bd63", oak="#1a9850", alder="#4d9221", willow="#b8e186", apple="#f1b6da", pine="#8c510a", spruce="#003c30", low_conifer="#35978f")


def symbol(name, colour, points):
    rgb = ",".join(str(int(colour[i:i + 2], 16)) for i in (1, 3, 5))
    look = dict(color=f"{rgb},{230 if points else 150}", outline_color="60,60,60,255", outline_style="solid", outline_width="0.15", outline_width_unit="MM")
    look.update(dict(name="circle", size="2.2", size_unit="MM") if points else dict(style="solid"))
    rows = "".join(f'<Option name="{k}" type="QString" value="{v}"/>' for k, v in look.items())
    return (f'<symbol name="{name}" type="{"marker" if points else "fill"}" alpha="1" clip_to_extent="1" force_rhr="0">'
            f'<layer class="{"SimpleMarker" if points else "SimpleFill"}" enabled="1" locked="0" pass="0"><Option type="Map">{rows}</Option></layer></symbol>')


def look(attribute, classes, points=False):
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'><qgis version=\"3.22.0\" styleCategories=\"Symbology\">"
            f'<renderer-v2 type="categorizedSymbol" attr="{attribute}" enableorderby="0" forceraster="0" symbollevels="0"><categories>'
            + "".join(f'<category render="true" symbol="{i}" value="{v}" label="{label}"/>' for i, (v, (_, label)) in enumerate(classes.items()))
            + "</categories><symbols>" + "".join(symbol(i, c, points) for i, (c, _) in enumerate(classes.values()))
            + f"</symbols></renderer-v2><blendMode>0</blendMode><layerGeometryType>{0 if points else 2}</layerGeometryType></qgis>")


def shares(d):
    return ", ".join(f"{k} {v / max(sum(d.values()), 1e-9):.0%}" for k, v in sorted(d.items(), key=lambda x: -x[1]))


def forest_rows(areas, where):
    rows, shapes = [], []
    for a in areas.rows:
        if not a["outline"].intersects(where):
            continue
        why = []
        if a["density"] < 0.45:
            why.append("few tree tops were found, it may be a grove or an old clearing")
        if 0.3 < a["wild"] < 0.42 and a["undergrowth"] and "undergrowth" not in a["overrides"]:
            why.append("park or forest is a weak guess, look at the undergrowth")
        sure = round(min(0.8, 0.35 + a["trees"] / 60), 2)
        rows.append(dict(id=a["id"], status=CHECK if why else "set by hand" if a["overrides"] else "ok" if sure >= 0.6 else "assumed", why="; ".join(why), confidence=sure,
                         area=round(a["area"]), tops_found=a["trees"], tops_per_100m2=a["density"], trees_per_100m2=a.get("planted_density", 0), height=a["height"], height_source="point cloud",
                         conifers_percent=round(100 * a["conifers"]), conifers_source="infrared photo", species=shares(a["species"]), species_source="set by hand" if "species" in a["overrides"] else "assumed",
                         undergrowth_per_100m2=a["undergrowth"], undergrowth_species=shares(a["undergrowth_species"]) if a["undergrowth"] else "", wildness=a["wild"], rock_percent=round(100 * a["rock"]),
                         skipped="yes" if a.get("skip") else "", file=f"areas/{a['id']}.json"))
        shapes.append(a["outline"])
    return rows, shapes


def plant_rows(plants, sure, where):
    n = plants.kind == "trees"
    p = plants[n]
    sure = np.concatenate((sure, np.ones(n.sum() - len(sure))))
    inside = shapely.contains_xy(where, *p.xy.T)
    rows = [dict(species=s, species_confidence=float(c), height=round(float(h), 1), crown_radius=round(float(r), 1), source=o)
            for s, c, h, r, o in zip(p.species[inside], sure[inside], p.height[inside], p.radius[inside], p.source[inside])]
    return rows, list(shapely.points(p.xy[inside]))


def ground_rows(survey, where):
    from .survey import GROUND as SLOTS
    r = survey.raster
    inside = r.paint([where])
    rows, shapes = [], []
    for name, slot in SLOTS.items():
        for p in regions((survey.kind == slot) & inside & ~survey.built & ~survey.hard, r, 6, 0.5):
            rows.append(dict(ground=name, slot=slot, area=round(p.area)))
            shapes.append(p)
    return rows, shapes


def feature_rows(features, where):
    f = [f for f in features.all if f.shape.intersects(where)]
    return [dict(name=v.name, kind=v.kind, settings=", ".join(f"{a}={b}" for a, b in v.set.items())) for v in f], [v.area if not v.area.is_empty else v.shape.buffer(0.3) for v in f]


def write(path, survey, areas, plants, sure, features, where, crs=3067):
    layers = dict(ground=ground_rows(survey, where), forest_areas=forest_rows(areas, where), features=feature_rows(features, where), trees=plant_rows(plants, sure, where))
    layers = {k: v for k, v in layers.items() if v[0]}
    new = path.with_name(f"new_{path.name}")
    new.unlink(missing_ok=True)
    name = lambda d: {k: (c, k.replace("_", " ").capitalize()) for k, c in d.items()}
    looks = dict(ground=look("ground", name(GROUND)), forest_areas=look("status", STATUS), trees=look("species", name(TREES), True))
    for layer, (rows, shapes) in layers.items():
        gpd.GeoDataFrame(rows, geometry=shapes, crs=crs).to_file(new, layer=layer, geometry_name="geom", driver="GPKG", engine="pyogrio")
    table = pd.DataFrame([dict(f_table_catalog="", f_table_schema="", f_table_name=k, f_geometry_column="geom", styleName=k, styleQML=looks[k], styleSLD="", useAsDefault=True,
                               description="", owner="", ui="", update_time=pd.Timestamp.now(tz="UTC").floor("s")) for k in layers if k in looks])
    pyogrio.write_dataframe(table, new, layer="layer_styles", driver="GPKG")
    try:
        os.replace(new, path)
    except PermissionError:
        log.warning("%s is open in another program; the new layers are in %s", path.name, new.name)
    log.info("report: %s", ", ".join(f"{len(r)} {k}" for k, (r, _) in layers.items()))
