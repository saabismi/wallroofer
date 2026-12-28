"""The report as map layers for QGIS: which buildings to check first, and what was assumed."""
import logging
import os

import geopandas as gpd
import pandas as pd

log = logging.getLogger("wallroofer")
GOOD_FIT, POOR_PART = 0.8, 0.6      # share of points within 0.3 m of the roof: whole building, one part of it
UNSURE = 0.3                        # style confidence at or below this is worth a look
OUTBUILDING = 40                    # a lifted roof on anything smaller is not worth a look, square metres
CHECK = "check first"
COLOURS = {                         # value of `status`: fill colour and legend text
    CHECK: ("#d7301f", "Check first"),
    "roof assumed": ("#fdae61", "Roof partly or fully assumed"),
    "ok": ("#74c476", "Roof fits the points"),
    "not built": ("#762a83", "Left out because of an error"),
    "own model": ("#6baed6", "Hidden while your own model or scan shows"),
}


def row(b, titles):
    """One building of report.json as a flat row."""
    if "failed" in b:
        return dict(id=b["id"], tile=b["tile"], status="not built", why=b["failed"], own_model="", file=f"buildings/{b['id']}.json")
    parts = [p for p in b["parts"] if p.get("points")]
    n = sum(p["points"] for p in parts)
    fit = sum(p["points"] * p["within_30cm"] for p in parts) / n if n else None
    features = [f for p in b["parts"] for f in p["features"]]
    count = lambda *kinds: sum(f["kind"] in kinds for f in features)
    shaped = b["roof_source"] == "point cloud"
    by_hand = b["style_reason"] == "set by hand"
    why = []
    if fit is not None and shaped and fit < GOOD_FIT:
        why.append(f"only {fit:.0%} of the points are within 0.3 m of the roof")
    elif fit is not None and shaped and any(p["within_30cm"] < POOR_PART and p["area"] >= 20 for p in parts):
        why.append("one part of the roof fits the points badly")
    if b["roofs_lifted"] and b["area"] >= OUTBUILDING:
        why.append("a roof was measured too close to the ground and was lifted")
    if b["style_confidence"] <= UNSURE and not by_hand and not b["edited"]:
        why.append("the style is a weak guess")
    if b["entrance"]["faces_highway"]:
        why.append("the entrance faces a highway")
    assumed = ["windows and doors"] if count("window", "door") else []
    if not by_hand:
        assumed.insert(0, "style")
    if not shaped:
        assumed.insert(0, "roof shape and height" if b["roof_source"].startswith("assumed") else
                       "roof shape" if "hand" not in b["roof_source"] else "")
    main = max(b["parts"], key=lambda p: p["area"])
    return dict(
        id=b["id"], tile=b["tile"], status=CHECK if why else "own model" if b.get("scan") else "ok" if shaped or "hand" in b["roof_source"] else "roof assumed",
        why="; ".join(why), assumed=", ".join(a for a in assumed if a),
        edited="yes" if b["edited"] else "",
        style=b["style"], style_name=titles.get(b["style"], ""), style_reason=b["style_reason"],
        style_confidence=b["style_confidence"], use_class=b["use_class"],
        wall=b["wall"], wall_from=b.get("wall_from", ""),
        year=b["year"], year_from=b["year_from"] or "", purpose=b["purpose"] or "", door=b["door"] or "",
        roof=main["roof"], roof_source=b["roof_source"], roof_parts=len(b["parts"]), points=b["points"],
        points_per_m2=round(b["points"] / b["area"], 2), fit_percent=None if fit is None else round(100 * fit),
        median_error=round(sum(p["points"] * p["median_error"] for p in parts) / n, 3) if n else None,
        ground=b["ground"], eave=main["eave"], top=max(p["top"] for p in b["parts"]), storeys=main["storeys"],
        area=b["area"], windows=count("window", "basement_window"), doors=count("door"),
        extras=", ".join(b.get("extras", [])), own_model=b.get("scan", ""), file=f"buildings/{b['id']}.json")


def symbol(name, colour, alpha):
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    options = dict(color=f"{r},{g},{b},{alpha}", style="solid", outline_color="60,60,60,255", outline_style="solid",
                   outline_width="0.2", outline_width_unit="MM")
    rows = "".join(f'<Option name="{k}" type="QString" value="{v}"/>' for k, v in options.items())
    return (f'<symbol name="{name}" type="fill" alpha="1" clip_to_extent="1" force_rhr="0">'
            f'<layer class="SimpleFill" enabled="1" locked="0" pass="0"><Option type="Map">{rows}</Option></layer></symbol>')


def categories(attribute, classes, alpha):
    """A QGIS style that colours a layer by the values of one attribute."""
    items = list(classes.items())
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>"
            '<qgis version="3.22.0" styleCategories="Symbology">'
            f'<renderer-v2 type="categorizedSymbol" attr="{attribute}" enableorderby="0" forceraster="0" symbollevels="0"><categories>'
            + "".join(f'<category render="true" symbol="{i}" value="{v}" label="{label}"/>' for i, (v, (_, label)) in enumerate(items))
            + "</categories><symbols>" + "".join(symbol(i, c, alpha) for i, (_, (c, _)) in enumerate(items))
            + "</symbols></renderer-v2><blendMode>0</blendMode><layerGeometryType>2</layerGeometryType></qgis>")


ROOFS = {"flat": ("#969696", "Flat"), "shed": ("#fdd049", "Shed"), "gable": ("#e6843c", "Gable"), "hip": ("#8c6bb1", "Hip"),
         "arch": ("#41b6c4", "Arch")}


def write(path, report, shapes, parts, titles, crs):
    """shapes: {building id: footprint}. parts: (building id, number, polygon), in the order of the report."""
    rows = [row(b, titles) for b in report]
    buildings = gpd.GeoDataFrame(rows, geometry=[shapes[r["id"]] for r in rows], crs=crs)
    found = {b["id"]: b["parts"] for b in report if "parts" in b}
    pieces = [dict(building=i, part=k + 1, **{a: found[i][k].get(a) for a in (
        "roof", "pitch", "eave", "top", "storeys", "area", "points", "median_error", "within_30cm")}) for i, k, _ in parts]
    looks = pd.DataFrame([dict(f_table_catalog="", f_table_schema="", f_table_name=name, f_geometry_column="geom",
                               styleName=name, styleQML=qml, styleSLD="", useAsDefault=True, description="", owner="", ui="",
                               update_time=pd.Timestamp.now(tz="UTC").floor("s"))
                          for name, qml in (("buildings", categories("status", COLOURS, 170)),
                                            ("roof_parts", categories("roof", ROOFS, 200)))])
    new = path.with_name(f"new_{path.name}")
    new.unlink(missing_ok=True)
    keep = dict(driver="GPKG", engine="pyogrio")
    buildings.to_file(new, layer="buildings", geometry_name="geom", **keep)
    if pieces:
        gpd.GeoDataFrame(pieces, geometry=[g for *_, g in parts], crs=crs).to_file(new, layer="roof_parts", geometry_name="geom", **keep)
    import pyogrio
    pyogrio.write_dataframe(looks, new, layer="layer_styles", driver="GPKG")
    try:
        os.replace(new, path)
    except PermissionError:
        log.warning("%s is open in another program; the new layers are in %s", path.name, new.name)
    log.info("report layers: %d buildings, %d to check first", len(rows), sum(r["status"] == CHECK for r in rows))
