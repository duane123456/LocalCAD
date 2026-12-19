"""Planar rigid-body constraints for mixed joints. Degrees and mm at the boundary.
Solves relative to the rest drawing. This is sampled kinematics, not a contact solver.
"""

import math
import re
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    require(
        type(value) in (int, float) and abs(value) <= 10000, "Expected a bounded number"
    )
    return float(value)


def rotation(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def expand(rows):
    """Compound relations explicitly chosen by the caller. Never infer a missing joint."""
    for row in rows:
        require(
            isinstance(row, list) and row and isinstance(row[0], str), "Invalid joint"
        )
        kind = row[0]
        if kind in ("gears", "gearrack"):
            require(
                len(row) == 9 if kind == "gears" else len(row) == 7,
                "Check compound joint length",
            )
            _, a, b, x, y, *args = row
            yield ["pin", "G", a, x, y]
            if kind == "gears":
                u, v, n, m = args
                yield ["pin", "G", b, u, v]
                yield ["mesh", a, b, n, m]
            else:
                teeth, side = args
                require(side in ("+X", "-X", "+Y", "-Y"), "Unknown rack contact side")
                yield ["slide", "G", b, "X" if side[1] == "Y" else "Y"]
                yield ["rack", a, b, teeth, side]
        elif kind == "ratios":
            # Driver and driven shaft IDs are common across mutually exclusive pairs.
            require(5 <= len(row) <= 11, "Use two to eight selectable pairs")
            for i, pair in enumerate(row[3:], 1):
                require(
                    isinstance(pair, list) and len(pair) == 2,
                    "Expected tooth-count pair",
                )
                yield ["mesh", row[1], row[2], *pair, i]
        elif kind == "rocker":
            require(
                len(row) == 7, "Expected rocker, two IDs, x, y, lower and upper angles"
            )
            yield ["pin", *row[1:5]]
            yield ["limit", *row[1:3], *row[5:]]
        else:
            yield row.copy()


def graph(obj):
    require(isinstance(obj, dict), "Expected a mechanism object")
    names = {"G": "ground"}
    bodies = obj.get("bodies")
    require(
        isinstance(bodies, list) and 1 <= len(bodies) <= 24, "Use 1 to 24 moving bodies"
    )
    for pair in bodies:
        require(isinstance(pair, list) and len(pair) == 2, "Expected body ID and role")
        k, role = pair
        require(
            isinstance(k, str)
            and re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,18}", k)
            and k.lower() not in [s.lower() for s in names],
            "Duplicate or invalid ID. G is fixed.",
        )
        require(isinstance(role, str) and 0 < len(role) <= 50, "Invalid role")
        names[k] = role
    drive, out = obj.get("drive"), obj.get("output")
    for spec, n in [(drive, 3), (out, 2)]:
        require(
            isinstance(spec, list)
            and len(spec) == n
            and isinstance(spec[0], str)
            and spec[0] in names
            and spec[0] != "G"
            and spec[1] in ("X", "Y", "R"),
            "Check drive and output IDs and axes",
        )
    require(
        0 < abs(number(drive[2])) <= 720,
        "Drive sweep must be nonzero, at most 720 in magnitude. Specify total change from rest.",
    )
    rows = obj.get("joints")
    require(isinstance(rows, list) and 1 <= len(rows) <= 64, "Expected 1 to 64 joints")
    centres = {}
    guides = {}
    links = []
    limits = []
    modes = set()
    tips = {}
    lengths = {
        "pin": (5,),
        "slide": (4,),
        "slot": (6, 8),
        "mesh": (5, 6),
        "rack": (5,),
        "limit": (5,),
        "tip": (4,),
    }
    for row in expand(rows):
        t = row[0]
        require(
            len(row) in lengths.get(t, ()),
            "Unknown joint or wrong field count for " + t,
        )
        a, b = row[1:3]
        require(isinstance(a, str) and a in names, "Unknown body " + str(a))
        if t == "tip":
            require(a != "G" and a not in tips, "One tip per moving body")
            tips[a] = list(map(number, row[2:]))
            continue
        require(
            isinstance(b, str) and b in names and a != b,
            "Invalid joint endpoints " + str(row[:3]),
        )
        if t in ("pin", "slide") and b == "G":
            a, b = b, a
            row[1:3] = a, b
        if t in ("pin", "slot", "limit"):
            row[3:] = list(map(number, row[3:]))
            if t == "limit" or len(row) == 8:
                lo, hi = row[-2:]
                require(
                    lo <= 0 <= hi and lo < hi, "Limits must bracket the rest position"
                )
            if t == "limit":
                limits.append(row)
                continue
            if t == "pin" and a == "G":
                require(b not in centres, "Duplicate fixed pivot on " + b)
                centres[b] = row[3:5]
        elif t == "slide":
            require(row[3] in ("X", "Y"), "Invalid slide axis")
            if a == "G":
                require(b not in guides, "Duplicate guide on " + b)
                guides[b] = row[3]
        else:
            require(
                all(
                    type(n) is int and 6 <= n <= 240
                    for n in row[3 : 5 if t == "mesh" else 4]
                ),
                "Use integer tooth counts from 6 to 240",
            )
            if t == "rack":
                require(row[4] in ("+X", "-X", "+Y", "-Y"), "Use a signed rack side")
            if len(row) == 6:
                require(
                    type(row[5]) is int and 1 <= row[5] <= 8,
                    "Use mode numbers 1 through 8",
                )
                modes.add(row[5])
        require(row not in links, "Duplicate joint " + str(row))
        links.append(row)
    require(
        not (centres.keys() & guides.keys()),
        "A frame pivot and fixed slide lock the same body",
    )
    for t, a, b, *params in limits:
        require(
            any(r[0] == "pin" and {a, b} == set(r[1:3]) for r in links),
            "Angular limits require a pivot",
        )
    for t, a, b, *params in links:
        if t == "mesh":
            require(
                a in centres and b in centres and centres[a] != centres[b],
                f"{a}/{b} mesh requires two separate frame pivots. A rack needs a rack contact.",
            )
        if t == "rack":
            axis = "X" if params[1][1] == "Y" else "Y"
            require(
                a in centres and guides.get(b) == axis,
                f"Rack {b} needs a {axis} guide and {a} a fixed pivot",
            )
    if drive[1] != "R":
        require(
            guides.get(drive[0]) == drive[1],
            "Translation drive requires matching frame guide",
        )
    return dict(
        names=names,
        drive=drive,
        out=out,
        links=links,
        limits=limits,
        centres=centres,
        guides=guides,
        tips=tips,
        modes=sorted(modes or {0}),
    )


def _rank_check(J, ids, labels, where):
    _, s, vh = np.linalg.svd(J, full_matrices=J.shape[0] < J.shape[1])
    rank = int(np.sum(s > max(s[0] * 1e-10, 1e-10)))
    if rank == J.shape[1]:
        return
    participation = np.linalg.norm(vh[rank:], axis=0).reshape(-1, 3)
    free = [
        k + "(" + ",".join(ax for ax, val in zip("XYR", r) if val > 1e-7) + ")"
        for k, r in zip(ids[1:], participation)
        if max(r) > 1e-7
    ]
    raise ValueError(
        f"{where}: {J.shape[1] - rank} uncontrolled freedoms or singular pose. Moving bodies with drive held: {', '.join(free)}. Check pivot spacing and constraints."
    )


def trace(g, mode=None, steps=180, scale=1.0, pitch=None):
    """Relative XY translation and rotation in degrees. pitch is rack pitch radius in mm."""
    if mode is None:
        require(len(g["modes"]) == 1, "Select one transmission mode")
        mode = g["modes"][0]
    require(
        mode in g["modes"]
        and type(steps) is int
        and 2 <= steps <= 3600
        and 0 < number(scale),
        "Invalid mode, scale or sample count",
    )
    ids = list(g["names"])
    ix = {k: i for i, k in enumerate(ids)}
    links = [r for r in g["links"] if r[0] != "mesh" or len(r) == 5 or r[5] == mode]
    drive, kind, span = g["drive"]
    out, direction = g["out"]
    anchors = dict(g["tips"])
    ratios = []
    slots = {}
    for i, (t, a, b, *r) in enumerate(links):
        if t in ("pin", "slot"):
            for k in (a, b):
                anchors.setdefault(k, r[:2])
        if t == "slot":
            slots[i] = []
        if t == "mesh":
            module = (
                2 * scale * math.dist(g["centres"][a], g["centres"][b]) / (r[0] + r[1])
            )
            ratios.append(dict(pair=[a, b], module_mm=module, ratio=-r[0] / r[1]))
    require(
        direction == "R" or out in anchors or out in g["guides"],
        "Define an output tip for displacement",
    )
    connected = {"G"}
    for _ in ids:
        for _, a, b, *_ in links:
            if a in connected or b in connected:
                connected.update((a, b))
    require(
        len(connected) == len(ids),
        f"Mode {mode}: no constraint path to frame for {sorted(set(ids) - connected)}",
    )
    N = 3 * len(ids)
    unit = np.eye(N)

    def dof(k):
        return unit[3 * ix[k] : 3 * ix[k] + 3]

    axes = {k: dof(k) for k in ids}
    pose = np.zeros((len(ids), 3))

    def point(k, p):
        z = pose[ix[k]]
        c, s = math.cos(z[2]), math.sin(z[2])
        x, y = p
        v = scale * np.array([x * c - y * s, x * s + y * c])
        d = axes[k][:2] + np.outer([-v[1], v[0]], axes[k][2])
        return z[:2] + v, d

    def system(fraction):
        residual = []
        jac = []
        labels = []
        offsets = {}

        def add(e, d, label):
            residual.append(float(e))
            jac.append(d[3:])
            labels.append(label)

        for i, (t, a, b, *r) in enumerate(links):
            label = f"{t} {a}/{b}"
            za, zb = pose[ix[a]], pose[ix[b]]
            da, db = axes[a], axes[b]
            if t == "pin":
                u, U = point(a, r)
                v, V = point(b, r)
                for h in (0, 1):
                    add(u[h] - v[h], U[h] - V[h], label)
            elif t in ("slide", "slot"):
                if t == "slot":
                    u, U = point(a, r[:2])
                    v, V = point(b, r[:2])
                    theta = zb[2] + math.radians(r[2])
                    D = db[2]
                else:
                    u, U = zb[:2], db[:2]
                    v, V = za[:2], da[:2]
                    theta = za[2] + (math.pi / 2 if r[0] == "Y" else 0)
                    D = da[2]
                    add(zb[2] - za[2], db[2] - da[2], label)
                along = np.array([math.cos(theta), math.sin(theta)])
                normal = np.array([-along[1], along[0]])
                dist = (u - v) @ along
                add((u - v) @ normal, normal @ (U - V) - dist * D, label)
                if t == "slot":
                    offsets[i] = float(dist)
            elif t == "mesh":
                add(r[0] * za[2] + r[1] * zb[2], r[0] * da[2] + r[1] * db[2], label)
            elif t == "rack":
                radius = r[0] / 2 if pitch is None else number(pitch)
                require(radius > 0, "Pitch radius must be positive")
                j = 0 if r[1][1] == "Y" else 1
                f = radius * (-1 if r[1] in ("+Y", "-X") else 1)
                add(zb[j] - f * za[2], db[j] - f * da[2], label)
        j = "XYR".index(kind)
        goal = math.radians(span) if kind == "R" else span * scale
        add(pose[ix[drive], j] - goal * fraction, axes[drive][j], "drive " + drive)
        return np.array(residual), np.array(jac), labels, offsets

    poses = []
    values = []
    previous = None
    for sample in range(steps + 1):
        start = pose.copy()
        if previous is not None:
            pose += pose - previous
        previous = start
        where = f"Mode {mode} at {sample / steps:.1%}"
        for _ in range(24):
            e, J, labels, offsets = system(sample / steps)
            if np.max(abs(e)) < 1e-8:
                _rank_check(J, ids, labels, where)
                break
            dx = np.linalg.lstsq(J, -e, rcond=1e-10)[0].reshape(-1, 3)
            pose[1:] += dx / max(1, float(np.max(abs(dx[:, 2]))) / 0.4)
        else:
            raise ValueError(
                f"{where}: loop cannot close. Check conflicting constraints at {labels[int(np.argmax(abs(e)))]}."
            )
        require(
            np.max(abs(pose[:, 2] - start[:, 2])) < math.pi / 2,
            where + ": discontinuous branch or too few samples",
        )
        for _, a, b, lo, hi in g["limits"]:
            angle = math.degrees(pose[ix[b], 2] - pose[ix[a], 2])
            require(
                lo - 1e-7 <= angle <= hi + 1e-7,
                f"{where}: {a}/{b} rotation {angle:g} outside [{lo:g},{hi:g}] deg",
            )
        for i, d in offsets.items():
            row = links[i]
            if len(row) == 8:
                require(
                    scale * row[6] - 1e-7 <= d <= scale * row[7] + 1e-7,
                    f"{where}: slot {row[1]}/{row[2]} runs out at {d:g} mm",
                )
            slots[i].append(d)
        if direction == "R":
            value = math.degrees(pose[ix[out], 2])
        else:
            p = anchors.get(out, [0, 0])
            value = (point(out, p)[0] - np.array(p) * scale)["XY".index(direction)]
        values.append(float(value))
        state = pose.copy()
        state[:, 2] = np.degrees(state[:, 2])
        poses.append(state.tolist())
    return dict(
        ids=ids,
        mode=mode,
        values=values,
        travel=float(np.ptp(values)),
        poses=poses,
        scale=scale,
        slots=[
            dict(pair=links[i][1:3], min_mm=min(v), max_mm=max(v))
            for i, v in slots.items()
        ],
        meshes=ratios,
        redundant_equations=len(J) - len(J[0]),
    )
