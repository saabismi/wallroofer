"""Doors that fit the age and the purpose of a building.

A style says what kind of door goes where: wood, glass, steel or garage. The rules
in door_rules.json turn that into a door of the building's own time. A door type
that the rules don't name, such as one written in the building's own file, is kept.
"""
import datetime
import math
import re

import shapely

NEAR = 50             # a building without a year gets that of the nearest building within this distance
UNKNOWN = {1900}      # the register's placeholder for an unknown year


def year_of(value):
    """Year from a number, a date or a text such as 19641231, 31.12.1964 or 1964-12-31; None if unknown."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (datetime.date, datetime.datetime)):
        year = value.year
    else:
        text = str(int(value)) if isinstance(value, float) else str(value)
        found = re.search(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?=\d{4}(?!\d)|(?!\d))", text)
        year = int(found[1]) if found else 0
    return year if year > 1500 and year not in UNKNOWN else None


def register(shapes, years, purposes):
    """(year, where it comes from, purpose code) for every footprint."""
    years = [year_of(y) for y in years]
    known = [i for i, y in enumerate(years) if y]
    tree, out = shapely.STRtree([shapes[i] for i in known]), []
    for shape, year, purpose in zip(shapes, years, purposes):
        source = "register" if year else None
        if not year and known:
            near = tree.query_nearest(shape, max_distance=NEAR)
            if len(near):
                year, source = years[known[int(min(near))]], "nearest building"
        purpose = "" if purpose is None or purpose != purpose else str(purpose)
        out.append((year, source, purpose))
    return out


def period(spec, known, style):
    """(year, where it comes from) of a building: its own file, the register, or the middle of the style's years."""
    if spec.get("year"):
        return int(spec["year"]), "set by hand"
    if known and known[0]:
        return known[:2]
    years = [int(y) for y in re.findall(r"\d{4}", str(style.get("years", "")))]
    return (round(sum(years) / len(years)), "style") if years else (None, None)


def group_of(purpose, table):
    """home, flats, outbuilding or public for a purpose code; empty if the purpose is not known."""
    if not purpose:
        return ""
    if purpose in table or purpose == "public":
        return purpose
    return next((name for name, starts in table.items() if purpose.startswith(tuple(starts))), "public")


def fitting(door, group, year, rules):
    """The door type that the first rule that holds gives, or the same type."""
    for rule in rules:
        when = rule["when"]
        if door not in when["door"] or ("group" in when and group not in when["group"]):
            continue
        if ("before" in when and not (year and year < when["before"])) or ("from" in when and not (year and year >= when["from"])):
            continue
        return rule["door"]
    return door


def furnish(style, spec, known, rules):
    """Change the doors of a resolved style to those of the building's time. Returns what was used."""
    year, source = period(spec, known, style)
    purpose = str(spec.get("purpose") or (known[2] if known else "") or "")
    by_register = group_of(purpose, rules["groups"])
    for key in ("entrance", "back_doors"):
        site = style["site"].get(key)
        for field in ("type", "small", "last"):
            if site and isinstance(site.get(field), str):
                group = by_register or rules["groups_by_style"].get(style["id_of_style"]) or rules["groups_by_door"].get(site[field], "")
                site[field] = fitting(site[field], group, year, rules["rules"])
    return dict(year=year, year_from=source, purpose=purpose or None, door=(style["site"].get("entrance") or {}).get("type"))
