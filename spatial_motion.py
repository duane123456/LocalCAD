"""Sample one driven spatial mechanism. Rest-world coordinates, mm and degrees."""

import math
import re
from copy import deepcopy

import numpy as np


def need(condition, why):
    if not condition:
        raise ValueError(why)


def scalar(value):
    need(
        type(value) in (float, int) and abs(value) <= 10000,
        "Expected a finite number within ±10000",
    )
    return float(value)


def xyz(v):
    need(isinstance(v, list) and len(v) == 3, "Expected XYZ components")
    return np.array([scalar(x) for x in v])


def direction(v):
    a = xyz(v)
    length = np.linalg.norm(a)
    need(length > 1e-9, "Zero axis")
    return a / length


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def turn(w):
    angle = np.linalg.norm(w)
    if angle < 1e-14:
        return np.eye(3)
    k = skew(w / angle)
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


KINDS = ("revolute", "prismatic", "cylindrical", "spherical", "universal", "planar")


def parse(spec):
    need(
        isinstance(spec, dict) and set(spec) == {"bodies", "joints", "drive", "output"},
        "Expected bodies, joints, drive and output",
    )
    bodies = spec["bodies"]
    need(
        isinstance(bodies, list)
        and 1 <= len(bodies) <= 12
        and all(
            isinstance(b, str) and re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,23}", b)
            for b in bodies
        ),
        "Invalid body list",
    )
    names = ["G", *bodies]
    need(
        len(set(k.lower() for k in names)) == len(names),
        "Repeated ID. G is the implicit fixed frame",
    )
    index = {b: i for i, b in enumerate(names)}
    rows = spec["joints"]
    need(
        isinstance(rows, list) and 1 <= len(rows) <= 32, "Use one to 32 spatial joints"
    )
    joints = []
    incident = {b: [] for b in bodies}
    reachable = {"G"}
    for i, r in enumerate(rows):
        need(isinstance(r, dict) and r.get("type") in KINDS, f"Joint {i}: unknown type")
        t = r["type"]
        keys = {"type", "parent", "child", "position"}
        if t != "spherical":
            keys.add("axis")
        if t == "universal":
            keys.add("child_axis")
        need(set(r) == keys, f"Joint {i} requires {sorted(keys)}")
        a, b = r["parent"], r["child"]
        need(
            isinstance(a, str)
            and isinstance(b, str)
            and a != b
            and a in index
            and b in index,
            f"Joint {i}: invalid endpoints",
        )
        p = xyz(r["position"])
        u = direction(r["axis"]) if "axis" in r else None
        v = direction(r["child_axis"]) if "child_axis" in r else None
        if t == "universal":
            need(abs(u @ v) < 1e-9, "Universal axes must be perpendicular at rest")
        joints.append((t, index[a], index[b], p, u, v))
        for k in (a, b):
            if k != "G":
                incident[k].append((t, p))
    for _ in bodies:
        for _, a, b, *_ in joints:
            if names[a] in reachable or names[b] in reachable:
                reachable.update((names[a], names[b]))
    need(
        len(reachable) == len(names),
        f"Not connected to ground: {sorted(set(names) - reachable)}",
    )
    d = spec["drive"]
    need(
        isinstance(d, dict) and set(d) == {"joint", "travel"},
        "Specify drive joint and signed travel",
    )
    j = d["joint"]
    need(
        type(j) is int
        and 0 <= j < len(joints)
        and joints[j][0] in ("revolute", "prismatic"),
        "Drive one revolute or prismatic joint by zero-based index",
    )
    span = scalar(d["travel"])
    need(
        span != 0 and (joints[j][0] != "revolute" or abs(span) <= 720),
        "Invalid drive travel",
    )
    out = spec["output"]
    need(
        isinstance(out, dict)
        and set(out) == {"body", "point", "axis"}
        and out["body"] in bodies,
        "Define a moving output body, rest point and measurement axis",
    )
    tip = xyz(out["point"])
    axis = direction(out["axis"])
    # A pure two-ball link has one unobservable axial roll. Its centreline
    # trajectory is useful, but its off-axis material points are not determined.
    rods = {}
    for body, ends in incident.items():
        if len(ends) == 2 and all(t == "spherical" for t, _ in ends):
            a, b = [p for t, p in ends]
            need(np.linalg.norm(b - a) > 1e-7, "Degenerate spherical link " + body)
            rods[body] = (a, b)
            if body == out["body"]:
                need(
                    np.linalg.norm(np.cross(tip - a, b - a))
                    < 1e-8 * np.linalg.norm(b - a),
                    "Cannot measure an off-axis point on a freely rolling link",
                )
    return names, joints, j, span, index[out["body"]], tip, axis, rods


def equations(poses, joints, driver, command):
    """Jacobian for a left perturbation of each body's rest-to-world transform."""
    values = []
    blocks = []
    labels = []
    I = np.eye(3)
    for i, (kind, a, b, p, u, v) in enumerate(joints):
        A, B = poses[a, :3, :3], poses[b, :3, :3]
        pa = A @ p + poses[a, :3, 3]
        pb = B @ p + poses[b, :3, 3]

        def add(err, relative):
            err = np.atleast_1d(err)
            block = np.zeros((len(err), 6 * len(poses)))
            block[:, 6 * a : 6 * a + 6] = -relative
            block[:, 6 * b : 6 * b + 6] = relative
            blocks.append(block[:, 6:])
            values.extend(err)
            labels.extend([i] * len(err))

        # Project into the parent's moving frame, including its angular derivative.
        project = I
        if kind in ("cylindrical", "prismatic") and i != driver:
            project = I - np.outer(u, u)
        if kind == "planar":
            project = np.outer(u, u)
        offset = command * u if i == driver and kind == "prismatic" else 0.0
        add(
            project @ (A.T @ (pb - pa)) - offset,
            project @ A.T @ np.column_stack((I, -skew(pb))),
        )
        if kind == "spherical":
            continue
        if kind == "universal":
            add((A @ u) @ (B @ v), np.r_[np.zeros(3), np.cross(B @ v, A @ u)])
            continue
        if kind == "prismatic" or i == driver:
            target = I if kind == "prismatic" else turn(u * math.radians(command))
            for k in range(3):
                add(
                    A.T @ B[:, k] - target[:, k],
                    np.column_stack((np.zeros((3, 3)), -A.T @ skew(B[:, k]))),
                )
        else:
            add(
                A.T @ B @ u - u, np.column_stack((np.zeros((3, 3)), -A.T @ skew(B @ u)))
            )
    return np.array(values), np.vstack(blocks), labels


def solve_spatial(spec, steps=72, *, closed=False, refine=0):
    """Follow a connected branch. A converged but uncontrolled mechanism fails."""
    names, joints, j, span, out, tip, axis, rods = parse(spec)
    need(type(steps) is int and 2 <= steps <= 1440, "Use 2 to 1440 intervals")
    if joints[j][0] == "revolute":
        need(abs(span) / steps <= 30, "Sample drive every 30 degrees or finer")
    poses = np.repeat(np.eye(4)[None], len(names), axis=0)
    frames = []
    values = []
    peak = 0.0
    need(type(refine) is int and 0 <= refine <= 12, "Invalid refinement depth")

    def sample(poses, command):
        nonlocal peak
        initial = poses.copy()
        for _ in range(28):
            error, J, labels = equations(poses, joints, j, command)
            residual = float(np.max(np.abs(error)))
            delta, _, rank, _ = np.linalg.lstsq(J, -error, rcond=1e-10)
            if residual < 1e-8:
                peak = max(peak, residual)
                missing = J.shape[1] - rank - len(rods)
                need(
                    missing == 0,
                    f"At input {command:g}, {missing} extra free motions or singular constraints",
                )
                break
            increments = delta.reshape(-1, 6)
            damp = max(1.0, np.max(np.linalg.norm(increments[:, 3:], axis=1)) / 0.35)
            for m, inc in zip(poses[1:], increments / damp):
                r = turn(inc[3:])
                m[:3, :3] = r @ m[:3, :3]
                m[:3, 3] = r @ m[:3, 3] + inc[:3]
        else:
            raise ValueError(
                f"Joint {labels[int(np.argmax(abs(error)))]} cannot close at input {command:g}"
            )
        for m, start in zip(poses, initial):
            need(
                np.trace(m[:3, :3] @ start[:3, :3].T) > 1,
                "Angular jump. Refine the drive interval",
            )
        point = poses[out, :3, :3] @ tip + poses[out, :3, 3]
        return float((point - tip) @ axis), dict(
            input=command,
            point_mm=point.tolist(),
            transforms={b: m.tolist() for b, m in zip(names, poses)},
        )

    for k in range(steps + 1):
        val, frame = sample(poses, span * k / steps)
        values.append(val)
        frames.append(frame)
    # Add real poses, not interpolated displacements, on both sides of extrema.
    for _ in range(refine):
        intervals = set()
        for i in (int(np.argmin(values)), int(np.argmax(values))):
            intervals.update(j for j in (i - 1, i) if 0 <= j < len(values) - 1)
        # The first and last positions may coincide while the true extremum
        # lies just inside the opposite end of the interval.
        if 0 in intervals or len(values) - 2 in intervals:
            intervals.update((0, len(values) - 2))
        for i in sorted(intervals, reverse=True):
            start = np.array([frames[i]["transforms"][n] for n in names])
            val, frame = sample(
                start, (frames[i]["input"] + frames[i + 1]["input"]) / 2
            )
            frames.insert(i + 1, frame)
            values.insert(i + 1, val)
    if closed:
        for b, m in zip(names, poses):
            if b in rods:
                ok = all(
                    np.linalg.norm(m[:3, :3] @ p + m[:3, 3] - p) < 1e-5 for p in rods[b]
                )
            else:
                ok = np.max(abs(m - np.eye(4))) < 1e-5
            need(ok, "Did not return to the initial pose: " + b)
    return dict(
        stage="sampled_spatial_motion",
        frames=frames,
        values_mm=values,
        stroke_mm=float(np.ptp(values)),
        max_scaled_residual=peak,
        free_roll=list(rods),
        closed_checked=closed,
        native_verified=False,
    )


def fit_stroke(
    spec, joint, axis, bounds, target_mm, *, steps=72, tol_mm=0.001, closed=False
):
    """Adjust just one explicitly released joint location along a supplied line."""
    parse(spec)
    need(
        type(joint) is int and 0 <= joint < len(spec["joints"]),
        "Unknown adjustable joint",
    )
    base = xyz(spec["joints"][joint]["position"])
    unit = direction(axis)
    need(
        isinstance(bounds, (list, tuple)) and len(bounds) == 2,
        "Supply two offset bounds",
    )
    lo, hi = map(scalar, bounds)
    goal = scalar(target_mm)
    need(lo < hi and 0 < scalar(tol_mm) < goal, "Invalid stroke or offset bracket")

    def evaluate(distance):
        trial = deepcopy(spec)
        trial["joints"][joint]["position"] = (base + distance * unit).tolist()
        report = solve_spatial(trial, steps, closed=closed, refine=7)
        return report["stroke_mm"] - goal, dict(
            offset_mm=distance, design=trial, motion=report
        )

    left, a = evaluate(lo)
    if abs(left) <= tol_mm:
        return a
    right, b = evaluate(hi)
    if abs(right) <= tol_mm:
        return b
    need(left * right < 0, "Stroke target not bracketed by the released dimension")
    for _ in range(36):
        mid = (lo + hi) / 2
        value, result = evaluate(mid)
        if abs(value) <= tol_mm:
            return result
        if value * left < 0:
            hi = mid
        else:
            lo = mid
            left = value
    raise ValueError("Stroke fit did not converge")


def spatial_schema():
    """Named-field design contract for local JSON-schema constrained generation."""

    def obj(**fields):
        return dict(
            type="object",
            properties=fields,
            required=list(fields),
            additionalProperties=False,
        )

    def array(item, a, b):
        return dict(type="array", items=item, minItems=a, maxItems=b)

    name = dict(type="string", pattern="^[A-Za-z][A-Za-z0-9_]{0,23}$")
    num = dict(type="number")
    vec = array(num, 3, 3)
    choices = []
    for kind in KINDS:
        fields = dict(type={"const": kind}, parent=name, child=name, position=vec)
        if kind != "spherical":
            fields["axis"] = vec
        if kind == "universal":
            fields["child_axis"] = vec
        choices.append(obj(**fields))
    return obj(
        bodies=array(name, 1, 12),
        joints=array({"anyOf": choices}, 1, 32),
        drive=obj(joint={"type": "integer", "minimum": 0}, travel=num),
        output=obj(body=name, point=vec, axis=vec),
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--closed", action="store_true")
    args = parser.parse_args()
    result = solve_spatial(
        json.loads(args.design.read_bytes()), args.steps, closed=args.closed, refine=7
    )
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, allow_nan=False)
    print(
        f"Sampled stroke {result['stroke_mm']:.6f} mm. Free axial roll: {result['free_roll']}"
    )
