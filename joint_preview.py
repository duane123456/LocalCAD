"""Optional CAD preview of evaluated rest geometry. Never a motion receipt."""

import argparse
import json
import math
from pathlib import Path
from joint_motion import graph, require


def stock(report):
    """Compile neutral stock and pitch surfaces from a motion report, in mm."""
    require(
        report.get("stage") == "sampled_kinematics", "Require a screened motion report"
    )
    g = graph(report["compiled"])
    traces = report["traces"]
    require([t["mode"] for t in traces] == g["modes"], "Missing modes")
    scale = traces[0]["scale"]
    require(
        all(t["scale"] == scale and t["ids"] == list(g["names"]) for t in traces),
        "Inconsistent traces",
    )
    points = {k: [] for k in g["names"]}
    cuts = {k: [] for k in points}
    parts = []
    pins = []
    pitch = set()
    level = 0
    slot_idx = 0

    def scaled(p):
        return [x * scale for x in p]

    def point(k, q):
        if q not in points[k]:
            points[k].append(q)

    def add(k, kind, **fields):
        parts.append(dict(body=k, kind=kind, z=level * 6.0, height=4.0, **fields))

    for k, p in g["tips"].items():
        point(k, scaled(p))
    for t, a, b, *p in g["links"]:
        if t == "pin":
            q = scaled(p[:2])
            for k in (a, b):
                point(k, q)
                cuts[k].append([q, q])
            pins.append((a, b, q))
        if t == "slot":
            q = scaled(p[:2])
            point(a, q)
            cuts[a].append([q, q])
            angle = math.radians(p[2])
            travel = [v["slots"][slot_idx] for v in traces]
            require(all(v["pair"] == [a, b] for v in travel), "Mismatched slot trace")
            lo, hi = (
                [v * scale for v in p[3:]]
                if len(p) == 5
                else [
                    min(v["min_mm"] for v in travel),
                    max(v["max_mm"] for v in travel),
                ]
            )
            ends = [
                [q[0] + d * math.cos(angle), q[1] + d * math.sin(angle)]
                for d in (lo, hi)
            ]
            for end in ends:
                point(b, end)
            cuts[b].append(ends)
            slot_idx += 1
            pins.append((a, b, q))
        if t == "mesh":
            ca, cb = scaled(g["centres"][a]), scaled(g["centres"][b])
            module = 2 * math.dist(ca, cb) / (p[0] + p[1])
            for k, centre, count in ((a, ca, p[0]), (b, cb, p[1])):
                add(
                    k,
                    "pitch_disc",
                    center=centre,
                    radius=module * count / 2,
                    teeth=count,
                    module_mm=module,
                    mode=p[2] if len(p) > 2 else None,
                )
                pitch.add(k)
            level += 1
        if t == "rack":
            ca = scaled(g["centres"][a])
            radius = report["metrics"].get("pitch_radius_mm", p[0] / 2)
            add(
                a,
                "pitch_disc",
                center=ca,
                radius=radius,
                teeth=p[0],
                module_mm=2 * radius / p[0],
            )
            side = p[1]
            normal = "XY".index(side[1])
            axis = 1 - normal
            displacements = [
                pose[v["ids"].index(b)][axis] for v in traces for pose in v["poses"]
            ]
            middle = ca.copy()
            middle[normal] += (1 if side[0] == "+" else -1) * (radius + 4)
            middle[axis] -= (min(displacements) + max(displacements)) / 2
            size = [8.0, 8.0]
            size[axis] = max(displacements) - min(displacements) + 16
            add(b, "pitch_bar", center=middle, size=size)
            pitch.update((a, b))
            level += 1
    for k, ps in points.items():
        if k in pitch:
            require(
                len(ps) <= 1 and len(cuts[k]) <= 1 and k not in g["tips"],
                "Compound pitch and link stock unsupported",
            )
            continue
        if not ps and k == "G":
            continue
        require(ps, "No stock location for " + k)
        add(k, "plate", points=ps, holes=cuts[k])
        level += 1
    for i, (a, b, q) in enumerate(pins):
        stack = [item["z"] for item in parts if item["body"] in (a, b)]
        require(stack, "Missing joint stock")
        parts.append(
            dict(
                body=f"pin_{i}",
                kind="pin",
                center=q,
                z=min(stack) - 1,
                height=max(stack) - min(stack) + 6,
            )
        )
    require(
        len(parts) <= 96 and all(0 < p["height"] <= 600 for p in parts),
        "Invalid stock count or size",
    )
    return parts


def write_step(report, directory):
    import cadquery as cq

    parts = stock(report)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    solids = []
    for part in parts:
        z, h = part["z"], part["height"]

        def plane(depth):
            return cq.Workplane("XY", origin=(0, 0, depth))

        def capsule(a, b, width, cut=False):
            w = plane(z - 1 if cut else z).center((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            length = math.dist(a, b)
            angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            profile = (
                w.circle(width / 2)
                if length < 1e-6
                else w.slot2D(length + width, width, angle)
            )
            return profile.extrude(h + 2 if cut else h)

        kind = part["kind"]
        if kind == "plate":
            points = part["points"]
            solid = capsule(points[0], points[0], 12)
            for p in points[1:]:
                solid = solid.union(capsule(points[0], p, 12))
            for a, b in part["holes"]:
                solid = solid.cut(capsule(a, b, 4.5, True))
        else:
            w = plane(z).center(*part["center"])
            if kind == "pitch_disc":
                require(part["radius"] > 2.25, "Pitch radius is smaller than the bore")
                solid = w.circle(part["radius"]).circle(2.25).extrude(h)
            elif kind == "pitch_bar":
                solid = w.rect(*part["size"]).extrude(h)
            else:
                solid = w.circle(2).extrude(h)
        actual = solid.solids().vals()
        require(
            len(actual) == 1 and actual[0].isValid() and actual[0].Volume() > 0,
            "Invalid or split part " + part["body"],
        )
        part["volume_mm3"] = actual[0].Volume()
        solids.append(actual[0])
    interference = []
    for i, a in enumerate(solids):
        for j, b in enumerate(solids[:i]):
            if (
                parts[i]["z"] >= parts[j]["z"] + parts[j]["height"]
                or parts[j]["z"] >= parts[i]["z"] + parts[i]["height"]
            ):
                continue
            volume = sum(v.Volume() for v in a.intersect(b).Solids())
            if volume > 1e-5:
                interference.append(dict(indices=[j, i], volume_mm3=volume))
    path = directory / "preview.step"
    cq.exporters.export(cq.Compound.makeCompound(solids), str(path))
    confirm_step(path, parts)
    summary = dict(
        parts=parts,
        rest_interference=interference,
        native_motion_verified=False,
        limitations="Rest stock only. Reference pitch surfaces, no teeth, selection hardware, guide hardware, retention or load rating.",
    )
    (directory / "preview.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    return summary


def confirm_step(path, parts):
    import cadquery as cq

    solids = cq.importers.importStep(str(path)).solids().vals()
    require(
        len(solids) == len(parts) and all(s.isValid() for s in solids),
        "Invalid STEP solid count or topology",
    )
    expected = sorted(p["volume_mm3"] for p in parts)
    volumes = sorted(s.Volume() for s in solids)
    require(
        all(
            math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-4)
            for a, b in zip(expected, volumes)
        ),
        "STEP volumes changed",
    )


def solidcraft(directory):
    from engine import Engine
    from subsystem_cad import native

    folder = Path(directory).resolve()
    parts = json.loads((folder / "preview.json").read_bytes())["parts"]
    require(not (folder / "preview.sc").exists(), "Use a fresh folder")
    for stage in ("import", "reopen"):
        e = Engine(folder)
        try:
            native(
                e, "open", path="preview.step" if stage == "import" else "preview.sc"
            )
            doc = native(e, "inspect_design", measure=True, limit=100)
            require(len(doc["bodies"]) == len(parts), "Missing SolidCraft bodies")
            if stage == "import":
                native(e, "save", path="preview.sc", overwrite=False)
            else:
                native(e, "export", path="reopened.step", format="step")
        finally:
            e.close()
    confirm_step(folder / "reopened.step", parts)
    (folder / "static-reopen.json").write_text(
        json.dumps(dict(solids=len(parts), volumes_checked=True, motion_verified=False))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--solidcraft", action="store_true")
    args = parser.parse_args()
    info = write_step(json.loads(args.motion.read_bytes()), args.folder)
    if args.solidcraft:
        solidcraft(args.folder)
    print(
        len(info["parts"]),
        "solids,",
        len(info["rest_interference"]),
        "rest overlaps. Static preview only.",
    )
