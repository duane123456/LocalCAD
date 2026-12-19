"""Worst-case local clearance under explicit bilateral size and centre errors (mm)."""

from decimal import Decimal

FIELDS = {"inner_size_pm", "outer_size_pm", "offset_max", "gap_min", "gap_max"}


def _mm(value):
    if type(value) not in (int, float) or not 0 <= value <= 10000:
        raise ValueError("Expected a finite, nonnegative dimension in mm")
    return Decimal(str(value))


def windows(profile):
    """Size errors are on full diameters or widths. Offset is already per side."""
    if not isinstance(profile, dict) or set(profile) != {"pin", "slider"}:
        raise ValueError("Provide both pin and slider fit limits")
    result = {}
    for kind, spec in profile.items():
        if not isinstance(spec, dict) or set(spec) != FIELDS:
            raise ValueError(f"{kind} requires {sorted(FIELDS)}")
        p = {key: _mm(val) for key, val in spec.items()}
        delta = (p["inner_size_pm"] + p["outer_size_pm"]) / 2 + p["offset_max"]
        if p["gap_min"] <= 0 or p["gap_max"] < p["gap_min"]:
            raise ValueError(f"{kind} requires a positive ordered gap range")
        low = p["gap_min"] + delta
        high = p["gap_max"] - delta
        if kind == "slider":
            low = max(low, Decimal("0.2"))  # planar_fit guide floor
        if low > high:
            raise ValueError(
                f"{kind} fit infeasible. Nominal gap must be >= {low} and <= {high} mm"
            )
        result[kind] = low, high, delta
    return result


def free_gaps(profile):
    """Centre the nominal gaps in their feasible intervals for unlocked geometry."""
    if profile is None:
        return 0.25, 0.3
    bounds = windows(profile)
    return tuple(float(sum(bounds[k][:2]) / 2) for k in ("pin", "slider"))


def check_fits(design, profile):
    """Evaluate an existing planar design without modifying any of its dimensions."""
    bounds = windows(profile)
    joints, errors = [], []
    for i, row in enumerate(design["joints"]):
        kind, a, b = row[:3]
        low, high, delta = bounds[kind]
        gap = _mm(row[7 if kind == "pin" else 6])
        left, right = gap - delta, gap + delta
        joints.append(
            dict(
                index=i,
                kind=kind,
                bodies=[a, b],
                nominal_mm=float(gap),
                worst_min_mm=float(left),
                worst_max_mm=float(right),
                allowed_nominal_mm=[float(low), float(high)],
            )
        )
        if not low <= gap <= high:
            reason = "too tight" if gap < low else "too loose"
            errors.append(
                f"Joint {i} {kind} {a} to {b} {reason}. Worst case [{left}, {right}] mm. "
                f"Choose nominal gap in [{low}, {high}] mm."
            )
    return dict(passed=not errors and bool(joints), errors=errors, joints=joints)
