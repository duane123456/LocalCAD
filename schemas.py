"""Portable design contract. The decoder constrains shape, Python checks cross-references."""

import math
import re
from copy import deepcopy

ID = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,36}$"}
NUM = {"type": "number"}
INT = {"type": "integer", "minimum": 0}


def row(*fields):
    return dict(type="array", prefixItems=list(fields), minItems=len(fields), maxItems=len(fields))


def many(field, lower, upper):
    return dict(type="array", items=field, minItems=lower, maxItems=upper)


PLATE = row(ID, INT, NUM, NUM, NUM)
PIN = row({"const": "pin"}, ID, ID, ID, NUM, NUM, NUM, NUM)
SLIDE = row({"const": "slider"}, ID, ID, {"enum": ["X", "Y"]}, NUM, NUM, NUM, NUM)
DESIGN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["plates", "joints"],
    "properties": {
        "plates": many(PLATE, 2, 24),
        "joints": many({"anyOf": [PIN, SLIDE]}, 1, 48),
        "free_guides": {"anyOf": [many(ID, 0, 24), {"type": "null"}]},
        "full_turns": {"anyOf": [many(INT, 0, 48), {"type": "null"}]},
    },
}


def design_schema():
    return deepcopy(DESIGN_SCHEMA)


def normalized(payload):
    return {
        **payload,
        "free_guides": payload.get("free_guides") or [],
        "full_turns": payload.get("full_turns") or [],
    }


def _matches(v, field):
    if "const" in field:
        return v == field["const"]
    if "enum" in field:
        return v in field["enum"]
    if "anyOf" in field:
        return any(_matches(v, f) for f in field["anyOf"])
    kind = field["type"]
    if kind == "object":
        return (isinstance(v, dict) and set(v) == set(field["required"])
                and all(_matches(v[k], spec) for k, spec in field["properties"].items()))
    if kind == "null":
        return v is None
    if kind == "integer":
        return type(v) is int and 0 <= v <= 100000
    if kind == "number":
        return type(v) in (int, float) and abs(v) <= 100000 and math.isfinite(v)
    if kind == "string":
        return isinstance(v, str) and re.fullmatch(field["pattern"], v) is not None
    if not isinstance(v, list) or not field["minItems"] <= len(v) <= field["maxItems"]:
        return False
    if "prefixItems" in field:
        return all(_matches(x, f) for x, f in zip(v, field["prefixItems"]))
    return all(_matches(x, field["items"]) for x in v)


def validate_design_payload(payload: dict) -> tuple[bool, list[str]]:
    if not isinstance(payload, dict):
        return False, ["Expected one JSON object"]
    fields = DESIGN_SCHEMA["properties"]
    errors = []
    if set(payload) - fields.keys():
        errors.append("Unexpected fields. Only plates, joints, free_guides and full_turns are allowed.")
    for key, field in fields.items():
        if key in payload or key in DESIGN_SCHEMA["required"]:
            if not _matches(payload.get(key), field):
                errors.append(f"Invalid {key} array, entry type, length or numeric range")
    if not errors:
        plates, first = payload["plates"], payload["joints"][0]
        if plates[0][1] != 0 or any(r[1] == 0 for r in plates[1:]):
            errors.append("Only the first plate must be at level 0")
        if first[:2] != ["pin", plates[0][0]]:
            errors.append("First joint must be a driven pin from the fixed base")
    return not errors, errors


def topology_errors(design):
    ids = [p[0] for p in design["plates"]]
    if len({x.lower() for x in ids}) != len(ids):
        return ["Plate IDs must be unique"]
    edges = {k: set() for k in ids}
    guides = set()
    pins = set()
    for i, (kind, a, b, owner, *args) in enumerate(design["joints"]):
        if a not in edges or b not in edges or a == b:
            return [f"Joint {i} has invalid endpoints {a}/{b}"]
        edges[a].add(b)
        edges[b].add(a)
        if kind == "pin":
            if owner not in (a, b):
                return [f"Joint {i} pin owner must be {a} or {b}"]
            pins.update((a, b))
        else:
            if a != ids[0] or b in guides:
                return [f"Invalid or duplicate fixed guide for {b}"]
            guides.add(b)
    seen = {ids[0]}
    for _ in ids:
        seen.update(*(edges[k] for k in tuple(seen)))
    missing = set(ids) - (seen & pins)
    if missing:
        return ["Disconnected or unlocated plates " + ", ".join(sorted(missing))]
    if not guides or design["joints"][0][2] in guides:
        return ["Require a guided output separate from the driven rotor"]
    if 2 * len(design["joints"]) + 1 < 3 * (len(ids) - 1):
        return ["Underconstrained mechanism. Check the independent connections."]
    if set(design.get("free_guides") or []) - guides:
        return ["Unknown adjustable guide"]
    for i in design.get("full_turns") or []:
        if i >= len(design["joints"]) or design["joints"][i][:2] != ["pin", ids[0]]:
            return [f"Full turn {i} must reference a fixed pivot"]
    return []
