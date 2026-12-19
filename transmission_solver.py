"""Compile a chosen serial mechanism path. No inference and no geometry claims."""

from fractions import Fraction
from functools import lru_cache

# Driven pitch radius / driving pitch radius is the local ratio.
DIRECTION = {
    "gear": -1,
    "belt": 1,
    "internal_gear": 1,
    "crossed_belt": -1,
    "rack_pinion": -1,
    "rack_pinion_negative_y": 1,
}


def serial_transfer(kinds):
    """Compile every named local interface into the signed transfer representation."""
    if not isinstance(kinds, list) or not 1 <= len(kinds) <= 32:
        raise ValueError("Provide a nonempty list of stage kinds")
    rows = []
    parent = "driver"
    for i, kind in enumerate(kinds, 1):
        if not isinstance(kind, str) or kind not in DIRECTION:
            raise ValueError("Unsupported transfer at stage " + str(i))
        linear = kind.startswith("rack_pinion")
        if linear and i != len(kinds):
            raise ValueError("Rack output must terminate a rotary path")
        child = f"output_{i}"
        rows.append([parent, child, DIRECTION[kind], 1 if linear else -1, "mm" if linear else "deg"])
        parent = child
    return rows


def tooth_pairs(kinds, speed_ratio, minimum=18, maximum=80):
    """Exact output/input speed ratio on one or two rotary stages, fewest total teeth.

    This chooses integer counts only. Center distance, pitch compatibility across
    shared shafts, interference, manufacturing and strength require separate checks.
    """
    if not (type(minimum) is int and type(maximum) is int and 2 <= minimum <= maximum <= 300):
        raise ValueError("Invalid tooth limits")
    rows = serial_transfer(kinds)
    if len(rows) > 2 or rows[-1][-1] != "deg":
        raise ValueError("Only one or two rotary stages supported")
    try:
        target = Fraction(str(speed_ratio))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Expected a finite signed ratio") from exc
    if isinstance(speed_ratio, float):
        # No achievable denominator exceeds the product of the driven counts.
        # Require the recovered rational to round back to the supplied float.
        rational = target.limit_denominator(maximum ** len(rows))
        if float(rational) == speed_ratio:
            target = rational
    for r in rows:
        target *= r[2]
    if target <= 0:
        raise ValueError("Requested direction is incompatible with selected stages")

    @lru_cache(None)
    def ratios(kind):
        options = {}
        for a in range(minimum, maximum + 1):
            for b in range(minimum, maximum + 1):
                if kind == "internal_gear" and a >= b:
                    continue
                options.setdefault(Fraction(a, b), (a, b))
        return options

    first = ratios(kinds[0])
    if len(rows) == 1:
        candidates = [[first[target]]] if target in first else []
    else:
        second = ratios(kinds[1])
        candidates = [[pair, second[target / r]] for r, pair in first.items() if target / r in second]
    if not candidates:
        raise ValueError("No exact ratio within the stated tooth limits")
    best = min(candidates, key=lambda c: (sum(a + b for a, b in c), max(max(pair) for pair in c)))
    return [dict(kind=k, driver_teeth=a, driven_teeth=b) for k, (a, b) in zip(kinds, best)]
