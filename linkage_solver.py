"""Dimension unconstrained planar pivot sketches without inventing connections."""

from itertools import chain

import numpy as np

from fit_limits import free_gaps
from planar_fit import resolve_plates
from planar_tool import _guide_samples
from schemas import ID, NUM, many, topology_errors, validate_design_payload


def record(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


TOPOLOGY_SCHEMA = record(
    base=ID,
    driver=ID,
    pivots=many(record(parent=ID, child=ID, x=NUM, y=NUM), 2, 32),
    guides=many(record(body=ID, axis={"enum": ["X", "Y"]}), 1, 1),
)
TOPOLOGY_PROMPT = (
    "Select only the bodies and mechanical connections for a planar linkage. Use named fields. "
    "The base is fixed. One driver turns 360 degrees about +Z at a base pivot. Every joint is a "
    "shared pivot between parent and child in a common right-handed XY rest sketch. Each pivot "
    "has x and y coordinates in mm as adjustable hints. A guide constrains one output to pure "
    "translation relative to the base along X or Y. The guide is not another pivot. "
    "Supply exactly one degree of freedom before actuation. DEX sizes free spans and fits. "
    "Do not assume this mode can preserve locked dimensions other than stroke."
)


def dimension_linkage(intent, stroke, *, fit_profile=None):
    """Only for a free rest layout. Never use for a drawing with locked stations."""
    if type(stroke) not in (int, float) or not 2 <= stroke <= 600:
        raise ValueError("Provide one travel target between 2 and 600 mm")
    if not isinstance(intent, dict) or set(intent) != set(TOPOLOGY_SCHEMA["required"]):
        raise ValueError("Expected a topology object")
    base, driver = intent["base"], intent["driver"]
    pins = intent["pivots"]
    if not isinstance(pins, list) or not 2 <= len(pins) <= 32 or len(intent["guides"]) != 1:
        raise ValueError("Need two to 32 pivots and one slide")
    (guide,) = intent["guides"]
    slider, axis = guide["body"], guide["axis"]
    edges = []
    for pin in pins:
        a, b = pin["parent"], pin["child"]
        if a != base and b == base:
            a, b = b, a
        edges.append((a, b, pin["x"], pin["y"]))
    edges.sort(key=lambda p: p[:2] != (base, driver))
    if edges[0][:2] != (base, driver) or len({base, driver, slider}) != 3:
        raise ValueError("Driver needs its own grounded pivot and a separate slider")
    ids = list(dict.fromkeys([base, slider, driver, *chain.from_iterable(p[:2] for p in edges)]))

    radial, side = free_gaps(fit_profile)

    def make(coords):
        design = dict(
            plates=[[k, i, 5, 7, 7] for i, k in enumerate(ids)],
            joints=[["pin", a, b, a, x, y, 5, radial] for (a, b, _, _), (x, y) in zip(edges, coords)]
            + [["slider", base, slider, axis, -1, 1, side, 4]],
            free_guides=[slider],
            full_turns=[],
        )
        valid, errors = validate_design_payload(design)
        if not valid or (errors := topology_errors(design)):
            raise ValueError("; ".join(errors))
        return design

    raw = [list(p[2:]) for p in edges]
    make(raw)

    # The input graph alone chooses parts and joints. Expanded spacing is
    # a search seed, never evidence that a mechanism closes.
    def layouts():
        yield np.array(raw, dtype=float)
        depth = {base: 0, driver: 1}
        for _ in ids:
            for a, b, *_ in edges:
                for src, dst in ((a, b), (b, a)):
                    if src in depth:
                        depth[dst] = min(depth.get(dst, 99), depth[src] + 1)
        order = sorted(range(1, len(edges)), key=lambda i: max(depth[k] for k in edges[i][:2]))
        for factor in (2.4, 3.6, 5.0):
            seed = np.zeros((len(edges), 2))
            seed[order, "XY".index(axis)] = 1 + np.arange(len(order)) * factor
            yield seed

    errors = []
    for points in layouts():
        try:
            values = _guide_samples(make(points.tolist()))[slider]
            travel = float(np.ptp(values))
            if travel < 1.0e-6:
                raise ValueError("Stationary output")
            scaled = make(((points - points[0]) * stroke / travel).tolist())
            values = _guide_samples(scaled)[slider]
            scaled["joints"][-1][4:6] = [round(float(min(values)), 6), round(float(max(values)), 6)]
            plan = resolve_plates(scaled)
            if plan["clearance_errors"]:
                raise ValueError(plan["clearance_errors"][0])
            if abs(float(np.ptp(_guide_samples(plan["resolved_design"])[slider])) - stroke) > 0.001:
                raise ValueError("Guide adjustment changed travel")
            return plan["resolved_design"]
        except (ValueError, np.linalg.LinAlgError) as exc:
            errors.append(str(exc))
    raise ValueError(
        "Could not dimension the selected connections. " + " / ".join(dict.fromkeys(errors))[:320]
    )
