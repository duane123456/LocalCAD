"""Constrained local planning and numerical motion checks for mixed planar joints."""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np

from joint_audit import audit_failures, row_diagnostics
from joint_motion import graph, number, require, rotation, trace
from transmission_solver import tooth_pairs


def json_text(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


SYSTEM = """Choose the bodies, connections and rest sketch for a single-input planar mechanism. Return JSON. No previous design is supplied. Use a single body ID per distinct rigid motion. Fixed frame G is implicit. bodies contains [ID,role] pairs. Every moving body needs a constraint path to G. Each has XY translation and rotation, pin/slide constrain 2 and slot/gear contact 1. One free motion before actuation. No coincident lever arms. Sketch XY in mm, angles in degrees. All joints share this rest sketch. DEX may rescale free dimensions to specified motion.
drive=[body,R/X/Y,signed NONZERO sweep from rest]. Use R for rotation. Set the total change, never the start angle. One whole revolution is 360 degrees. For an unspecified sweep choose a nonzero test excursion. output=[different body,R/X/Y] measures rotation or material point displacement.
Choose joint rows:
[pin,A,B,x,y] shared pivot.
[rocker,A,B,x,y,low,high] pivot with limits on B angle relative to A from rest. Signed limits include zero.
[slide,A,B,X/Y] B translates in A's local axis without relative rotation.
[slot,A,B,x,y,angle] pin on A runs in a slot on B through (x,y) along angle from X. Add signed low,high travel bounds when fixed. Distinct from a slide: relative rotation is free.
[tip,A,x,y] tracked material point; otherwise first pivot. For an opening give each blade role blade and a tip on its inner edge. Opening centre is (0,0).
[pattern,A,count] copy A, its joints and tip in a circular pattern about origin. Count includes A. Other endpoints shared, do not list copies.
Support and contact are separate. Declare each support once. Every shaft needs its own pin to G at a distinct centre. Every guided member needs a slide. Add only the contacts required:
[rack,wheel,bar,teeth,side] tangent contact on +Y/-Y for X motion or +X/-X for Y motion.
[mesh,A,B,teethA,teethB] one external gear mesh.
[select,A,B] one selectable transmission between two shafts covering ALL requested ratios. Tooth sizing and mode count are automatic.
Use the fewest moving bodies needed. The fixed frame alone cannot transmit motion. Start away from collinear pivots. DEX can reposition free pivots without changing connections."""


def worked_examples():
    """Unrelated complete syntax examples, identical for all briefs."""
    return [
        (
            "Coupled rollers",
            dict(
                bodies=[["P", "feed"], ["Q", "idler"]],
                joints=[
                    ["pin", "G", "P", 0, 0],
                    ["pin", "G", "Q", 45, 0],
                    ["mesh", "P", "Q", 30, 30],
                ],
                drive=["P", "R", 90],
                output=["Q", "R"],
            ),
        ),
        (
            "Pivoted angle indicator driven by a sliding probe",
            dict(
                bodies=[["Sty", "probe"], ["Arm", "pointer"]],
                joints=[
                    ["slide", "G", "Sty", "Y"],
                    ["rocker", "G", "Arm", 0, 0, -40, 40],
                    ["slot", "Sty", "Arm", 25, 0, 0],
                    ["tip", "Arm", 50, 0],
                ],
                drive=["Sty", "Y", 8],
                output=["Arm", "Y"],
            ),
        ),
        (
            "Parallel swinging links carrying a floating beam",
            dict(
                bodies=[["L", "link"], ["R", "link"], ["B", "beam"]],
                joints=[
                    ["pin", "G", "L", 0, 0],
                    ["pin", "G", "R", 55, 0],
                    ["pin", "L", "B", 12, 32],
                    ["pin", "R", "B", 67, 32],
                ],
                drive=["L", "R", 18],
                output=["B", "X"],
            ),
        ),
    ]


def common_pairs(rows, a, b, goals):
    """Use a common preferred module when the supplied centre spacing permits."""
    centres = {
        next(k for k in row[1:3] if k != "G"): row[3:5]
        for row in rows
        if row[0] in ("pin", "rocker") and row[1:3].count("G") == 1
    }
    require(
        a in centres and b in centres, "Selectable gears need two fixed shaft centres"
    )
    distance = math.dist(*[[number(x) for x in centres[k]] for k in (a, b)])
    for module in (5, 4, 3, 2.5, 2, 1.5, 1.25, 1, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25):
        total = 2 * distance / module
        if abs(total - round(total)) > 1e-8:
            continue
        pairs = []
        for ratio in goals:
            x = round(total / (1 + ratio))
            y = round(total) - x
            if min(x, y) < 18 or max(x, y) > 180 or y / x != ratio:
                break
            pairs.append([x, y])
        if len(pairs) == len(goals):
            return pairs
    # No common pitch fits. Preserve exact motion, report modules individually.
    return [
        [p["driver_teeth"], p["driven_teeth"]]
        for p in (tooth_pairs(["gear"], -1 / g)[0] for g in goals)
    ]


def fit_opening(data, spec, steps):
    """Find the first bracket on the proposed direction, then fit scale separately."""
    goal = spec["max_mm"] / spec["min_mm"]
    original = data["drive"][2]
    require(data["drive"][1] == "R", "Automatic opening fit needs a rotary drive")

    def measure(magnitude, n):
        trial = deepcopy(data)
        trial["drive"][2] = math.copysign(magnitude, original)
        g = graph(trial)
        t = trace(g, steps=n)
        v = aperture(g, t, spec)
        require(min(v) > 1e-7, "Tip at origin")
        return max(v) / min(v), trial

    # Increasing range only adds samples to the underlying branch. A failed
    # interval may still contain a viable shorter stroke before the limit.
    low = 0.0
    high = min(180.0, max(90.0, abs(original)))
    for angle in sorted(
        set([min(high, abs(original)), high, *[high * k / 12 for k in range(1, 12)]])
    ):
        try:
            ratio, trial = measure(angle, 24)
        except ValueError:
            high = angle
            break
        if ratio >= goal:
            high = angle
            break
        low = angle
    else:
        raise ValueError(
            "Available drive interval cannot span the required tip diameter ratio"
        )
    for i in range(24):
        mid = (low + high) / 2
        try:
            ratio, trial = measure(mid, steps if i >= 9 else 32)
        except ValueError:
            high = mid
            continue
        if abs(ratio - goal) * spec["min_mm"] < 0.002:
            ratio, trial = measure(mid, steps)
            if abs(ratio - goal) * spec["min_mm"] < 0.005:
                return trial
        if ratio < goal:
            low = mid
        else:
            high = mid
    raise ValueError("No closing sweep reaches the requested tip range on this branch")


def joint_schema(target=None):
    target = target or {}

    def enum(*values):
        return dict(type="string", enum=list(values))

    def row(*fields):
        return dict(
            type="array",
            prefixItems=list(fields),
            minItems=len(fields),
            maxItems=len(fields),
        )

    def many(item, count):
        return dict(type="array", items=item, minItems=1, maxItems=count)

    name = dict(type="string", pattern="^[A-Za-z][A-Za-z0-9]{0,10}$")
    n = {"type": "number"}
    i = {"type": "integer"}
    axis = enum("X", "Y", "R")
    rules = [
        ("pin", name, n, n),
        ("rocker", name, n, n, n, n),
        ("slide", name, enum("X", "Y")),
        ("slot", name, n, n, n),
        ("slot", name, n, n, n, n, n),
        ("tip", n, n),
        ("pattern", i),
        (
            "rack",
            name,
            dict(type="integer", minimum=6, maximum=240),
            enum("+X", "-X", "+Y", "-Y"),
        ),
        ("mesh", name, i, i),
        ("select", name),
    ]
    choices = [row(enum(kind), name, *params) for kind, *params in rules]
    # Numerical solver accepts fractions. Limit free model commands to signed
    # whole units during sampling so zero is excluded by the decoder.
    span = {
        "anyOf": [
            dict(type="integer", minimum=1, maximum=720),
            dict(type="integer", minimum=-720, maximum=-1),
        ]
    }
    drive_axis = axis
    if "input_deg" in target:
        required = target["input_deg"]
        span = {"enum": [required, -required]}
        drive_axis = enum("R")
    props = dict(
        bodies=many(row(name, dict(type="string", maxLength=42)), 16),
        joints=many(dict(anyOf=choices), 36),
        drive=row(name, drive_axis, span),
        output=row(name, axis),
    )
    return dict(
        type="object",
        properties=props,
        required=list(props),
        additionalProperties=False,
    )


def compile_proposal(obj, target):
    """Expand only requested repetitions and gear stages. Preserve the proposal."""
    data = deepcopy(obj)
    rows = data["joints"]
    require(
        not any(p[0].lower() == "g" for p in data["bodies"] if isinstance(p[0], str)),
        "G is already the frame. Omit it from bodies and keep frame connections in joints.",
    )
    patterns = [r for r in rows if r[0] == "pattern"]
    require(len(patterns) <= 1, "Use at most one pattern")
    if patterns:
        _, body, count = patterns[0]
        require(type(count) is int and 2 <= count <= 16, "Invalid pattern count")
        role = dict(data["bodies"]).get(body)
        require(role is not None, "Pattern body missing")
        require(
            len(data["bodies"]) + count - 1 <= 24,
            "Pattern exceeds 24 moving bodies. Declare the seed once, omit the copies.",
        )
        rows.remove(patterns[0])
        members = [r for r in rows if body == r[1] or (r[0] != "tip" and body == r[2])]
        for k in range(1, count):
            angle = 360 * k / count
            copy_id = body + "_" + str(k)
            data["bodies"].append([copy_id, role])
            for r in members:
                require(
                    r[0] in ("tip", "pin", "rocker", "slot"),
                    "Pattern supports pivots, slots and tips",
                )
                q = [copy_id if x == body else x for x in r]
                q[0] = r[0]
                j = 2 if r[0] == "tip" else 3
                q[j : j + 2] = (
                    rotation(angle) @ np.array([number(x) for x in r[j : j + 2]])
                ).tolist()
                if q[0] == "slot":
                    q[5] = number(q[5]) + angle
                rows.append(q)
    for k, row in enumerate(rows):
        if row[0] == "select":
            require(len(row) == 3, "Use just two endpoints for select")
            row = ["speeds", *row[1:], len(target.get("reductions", []))]
        if row[0] != "speeds":
            continue
        _, a, b, count = row
        goals = target.get("reductions", [])
        require(
            type(count) is int and count == len(goals) and 2 <= count <= 8,
            "Mode count must match required reductions",
        )
        pairs = common_pairs(rows, a, b, goals)
        rows[k] = ["ratios", a, b, *pairs]
    return data


def point_path(g, t, key, p):
    pose = np.array(t["poses"])[:, t["ids"].index(key)]
    return np.array(
        [xy[:2] + rotation(xy[2]) @ np.array(p) * t["scale"] for xy in pose]
    )


def aperture(g, t, spec):
    blades = [k for k, v in g["names"].items() if "blade" in v.lower()]
    require(
        len(blades) >= spec["count"] and all(k in g["tips"] for k in blades),
        "Missing blades or edge tips",
    )
    radii = np.array(
        [np.linalg.norm(point_path(g, t, k, g["tips"][k]), axis=1) for k in blades]
    )
    require(np.min(np.ptp(radii, axis=1)) > 0.01, "Some tips do not move radially")
    return 2 * np.min(radii, axis=0)


def crossed(g, t):
    # At a shared pivot each of the two links must extend on both sides.
    def ends(k, c):
        vectors = []
        for r in g["links"]:
            if r[0] in ("pin", "slot") and k in r[1:3]:
                v = np.array(r[3:5]) - c
                if np.linalg.norm(v) > 1e-6:
                    vectors.append(v / np.linalg.norm(v))
        return [v for v in vectors if any(v @ w < -0.98 for w in vectors)]

    for typ, a, b, *p in g["links"]:
        if typ != "pin" or "G" in (a, b):
            continue
        c = np.array(p)
        angles = np.array(t["poses"])[:, :, 2]
        if np.ptp(angles[:, t["ids"].index(a)] - angles[:, t["ids"].index(b)]) < 0.01:
            continue
        if any(abs(v @ w) < 0.999 for v in ends(a, c) for w in ends(b, c)):
            return True
    return False


def validate_target(target):
    require(isinstance(target, dict), "Provide a motion target object")
    fields = {"reductions", "rack_mm", "rise_mm", "reversal_mm", "opening"}
    require(
        set(target) <= fields | {"input_deg", "crossed"}
        and len(fields & target.keys()) <= 1,
        "Specify one supported output objective",
    )
    for k in ("input_deg", "rack_mm", "rise_mm", "reversal_mm"):
        if k in target:
            require(number(target[k]) > 0, "Target magnitude must be positive")
    if "input_deg" in target:
        require(target["input_deg"] <= 720, "Input exceeds 720 degrees")
    if "crossed" in target:
        require(type(target["crossed"]) is bool, "Use a Boolean for crossed")
    if "reductions" in target:
        r = target["reductions"]
        require(
            isinstance(r, list)
            and 1 <= len(r) <= 8
            and all(number(v) > 0 for v in r)
            and len(set(r)) == len(r),
            "Expected distinct positive reductions",
        )
    if "opening" in target:
        s = target["opening"]
        require(
            isinstance(s, dict)
            and set(s) == {"count", "min_mm", "max_mm"}
            and type(s["count"]) is int
            and 1 <= s["count"] <= 24
            and 0 < number(s["min_mm"]) < number(s["max_mm"]),
            "Invalid opening dimensions",
        )


def check_connections(g):
    """Ground is a support, not a path that transmits motion between shafts."""
    for mode in g["modes"]:
        active = [
            r for r in g["links"] if r[0] != "mesh" or len(r) == 5 or r[5] == mode
        ]
        moving = {g["drive"][0]}
        for _ in g["names"]:
            for _, a, b, *_ in active:
                if "G" not in (a, b) and (a in moving or b in moving):
                    moving.update((a, b))
        missing = sorted(set(g["names"]) - moving - {"G"})
        require(
            not missing,
            f"Mode {mode}: no moving connection to drive for {missing}. Frame supports do not transmit motion.",
        )
        if any("G" in row[1:3] for row in active):
            equations = sum(2 if row[0] in ("pin", "slide") else 1 for row in active)
            shortage = 3 * len(moving) - equations - 1
            require(
                shortage <= 0,
                f"Mode {mode} missing at least {shortage} independent constraints with drive held. Check free members.",
            )


def search_free_layout(proposal, target, steps=180):
    """Try bounded changes to individual free pin locations only. Replay the winner."""
    try:
        report = evaluate(proposal, target, steps)
        report["placement"] = dict(trials=1, changes=[])
        return report
    except ValueError as exc:
        reason = str(exc)
    require(
        "singular" in reason
        or "cannot close" in reason
        or "Tip must reverse" in reason,
        reason,
    )
    # No relayout of stock, tooth pairs, specified slot limits or repetitive patterns.
    joints = proposal["joints"]
    require(
        all(
            r[0] in ("pin", "rocker", "slide", "tip", "slot")
            and not (r[0] == "slot" and len(r) > 6)
            for r in joints
        ),
        reason,
    )
    candidates = [
        i for i, r in enumerate(joints) if r[0] == "pin" and "G" not in r[1:3]
    ]
    require(bool(candidates), reason)
    coords = np.array(
        [r[3:5] for r in joints if r[0] in ("pin", "rocker", "slot")], dtype=float
    )
    size = float(max(np.ptp(coords, axis=0)))
    require(size > 0, reason)
    # Explore offsets normal to the longest sketch direction first.
    order = np.argsort(np.ptp(coords, axis=0))
    trials = 1
    for fraction in (0.18, -0.18, 0.38, -0.38, 0.65, -0.65):
        for i in candidates:
            for axis in order:
                trial = deepcopy(proposal)
                row = trial["joints"][i]
                row[3 + int(axis)] += size * fraction
                trials += 1
                try:
                    evaluate(trial, target, min(steps, 36))
                    report = evaluate(trial, target, steps)
                except (ValueError, np.linalg.LinAlgError):
                    if trials >= 49:
                        raise ValueError(
                            reason + " Free pin search exhausted."
                        ) from None
                    continue
                report["placement"] = dict(
                    trials=trials,
                    changes=[
                        dict(
                            joint_row=i,
                            original_xy=joints[i][3:5],
                            adjusted_xy=row[3:5],
                        )
                    ],
                )
                return report
    raise ValueError(reason + " Free pin search exhausted.")


def evaluate(obj, target, steps=180):
    validate_target(target)
    data = compile_proposal(obj, target)
    g = graph(data)
    drive, kind, span = g["drive"]
    out, axis = g["out"]
    require(drive != out, "Use distinct input and output bodies")
    if "input_deg" in target:
        require(
            kind == "R" and abs(span) == target["input_deg"], "Wrong input rotation"
        )
    pitch = None
    if "rack_mm" in target:
        require(
            kind == "R"
            and axis in ("X", "Y")
            and any(r[:3] == ["rack", drive, out] for r in g["links"]),
            "Need a rotary input and guided rack output",
        )
        pitch = number(target["rack_mm"]) / abs(math.radians(span))
    if "reductions" in target:
        require(
            kind == axis == "R" and len(g["modes"]) == len(target["reductions"]),
            "Need the requested modes sharing rotary input and output",
        )
    elif len(g["modes"]) != 1:
        raise ValueError("Unrequested switchable modes")
    check_connections(g)
    if "opening" in target and "input_deg" not in target:
        data = fit_opening(data, target["opening"], steps)
        g = graph(data)
    trials = [trace(g, m, steps, pitch=pitch) for m in g["modes"]]
    t = trials[0]
    require(t["travel"] > 0.001, "Stationary output")
    metrics = {}
    if "reductions" in target:
        measured = []
        for result in trials:
            v = np.array(result["values"])
            require(
                abs(v[-1]) > 0.001
                and np.max(abs(v - np.linspace(0, v[-1], len(v)))) < 1e-5,
                "Output is not a constant ratio",
            )
            measured.append(abs(span / v[-1]))
        require(
            np.allclose(
                sorted(measured), sorted(target["reductions"]), atol=1e-6, rtol=0
            ),
            f"Measured reductions {measured}",
        )
        metrics["reductions"] = measured
        modules = [m["module_mm"] for trace_row in trials for m in trace_row["meshes"]]
        metrics["modules_mm"] = modules
        metrics["shared_module"] = bool(modules) and max(modules) - min(modules) < 1e-7
    if "rack_mm" in target:
        require(
            abs(abs(t["values"][-1]) - target["rack_mm"]) < 1e-5, "Rack travel mismatch"
        )
        metrics.update(pitch_radius_mm=pitch, travel_mm=t["travel"])
    if target.get("crossed"):
        require(
            crossed(g, t),
            "No moving crossed links spanning a shared intermediate pivot",
        )
    scale = 1.0
    if "rise_mm" in target:
        require(axis == "Y" and t["values"][-1] > 0, "Output must rise")
        require(
            max(abs(v[t["ids"].index(out)][2]) for v in t["poses"]) < 1e-4,
            "Output must stay level",
        )
        scale = number(target["rise_mm"]) / t["values"][-1]
    if "reversal_mm" in target:
        require(
            axis != "R" and out in g["tips"],
            "Identify a material tip and its linear output axis",
        )
        scale = max(1.0, number(target["reversal_mm"]) / t["travel"])
    if "opening" in target:
        diam = aperture(g, t, target["opening"])
        require(min(diam) > 0, "Tip at centre")
        scale = target["opening"]["min_mm"] / float(min(diam))
    require(0 < scale <= 1000, "Invalid travel scale")
    if scale != 1:
        require(
            not any(r[0] in ("rack", "mesh") for r in g["links"]),
            "Cannot rescale mixed fixed pitch geometry",
        )
        t = trace(g, steps=steps, scale=scale)
        trials = [t]
    if "rise_mm" in target:
        require(
            abs(t["values"][-1] - target["rise_mm"]) < 0.01
            and min(np.diff(t["values"])) >= -1e-5,
            "Rise target failed",
        )
        metrics["rise_mm"] = t["values"][-1]
    if "reversal_mm" in target:
        v = t["values"]
        reversal = max(max(v) - max(0, v[-1]), min(0, v[-1]) - min(v))
        require(
            t["travel"] >= target["reversal_mm"] - 1e-5 and reversal > 0.01,
            "Tip must reverse before the input travel ends",
        )
        metrics.update(
            travel_mm=t["travel"], reversal_mm=reversal, locking_verified=False
        )
    if "opening" in target:
        diam = aperture(g, t, target["opening"])
        require(
            abs(min(diam) - target["opening"]["min_mm"]) < 0.01
            and abs(max(diam) - target["opening"]["max_mm"]) < 0.01,
            f"Tip diameter spans {min(diam):.3f} to {max(diam):.3f} mm",
        )
        metrics.update(
            tip_diameters_mm=[float(min(diam)), float(max(diam))],
            clear_aperture_verified=False,
        )
    return dict(
        compiled=data,
        traces=trials,
        metrics=metrics,
        stage="sampled_kinematics",
        native_verified=False,
    )


def run_joint_brief(client, brief, target, root, attempts=4, before_request=None):
    """Start with an empty conversation. Keep this journal outside plate training data."""
    require(not client.topology, "Use the mixed joint schema alone")
    require(type(attempts) is int and 1 <= attempts <= 4, "Use one to four attempts")
    validate_target(target)
    seen = set()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    messages = [
        dict(
            role="system",
            content=SYSTEM
            + "\nSyntax examples only. Use the requested mechanism and no unrelated parts.\n"
            + "\n".join(
                label + " " + json_text(example) for label, example in worked_examples()
            ),
        ),
        dict(role="user", content=json_text(dict(brief=brief, targets=target))),
    ]
    with (root / "joint_attempts.jsonl").open("x", encoding="utf8") as log:
        for n in range(attempts):
            if before_request:
                before_request()
            temperature = (0, 0.25, 0.45, 0.6)[n]
            raw, finish = client.generate(
                messages, schema=joint_schema(target), temperature=temperature
            )
            row = dict(
                attempt=n + 1,
                brief=brief,
                target=target,
                raw=raw,
                finish=finish,
                temperature=temperature,
            )
            duplicate = False
            obj = None
            try:
                require(finish == "stop", "Incomplete reply")
                obj = json.loads(raw)
                signature = json.dumps(obj, sort_keys=True, allow_nan=False)
                duplicate = signature in seen
                require(
                    not duplicate, "Repeated rejected mechanism. Paused for feedback."
                )
                seen.add(signature)
                report = search_free_layout(obj, target)
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                ArithmeticError,
                np.linalg.LinAlgError,
            ) as exc:
                row.update(stage="rejected", error=str(exc)[:480])
                row["diagnostics"] = row_diagnostics(obj, target, row["error"])
            else:
                (root / "motion.json").write_text(json_text(report), encoding="utf8")
                row.update(stage=report["stage"], metrics=report["metrics"])
            log.write(json_text(row) + "\n")
            log.flush()
            if duplicate or row["stage"] != "rejected":
                break
            messages.extend(
                [
                    dict(role="assistant", content=raw),
                    dict(
                        role="user",
                        content="Solver rejection: "
                        + json_text(
                            dict(
                                error=row["error"],
                                zero_based_joint_diagnostics=row["diagnostics"],
                            )
                        )
                        + ". Revise the complete mechanism and retain the original requirements.",
                    ),
                ]
            )
    return row


if __name__ == "__main__":
    from agent_loop import LocalCADOrchestrator

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("brief")
    cli.add_argument("target", type=json.loads)
    cli.add_argument("out", type=Path)
    cli.add_argument("--skip-audit", action="store_true")
    args = cli.parse_args()
    client = LocalCADOrchestrator()
    r = run_joint_brief(client, args.brief, args.target, args.out)
    if r["stage"] == "rejected" and not args.skip_audit:
        audit_failures(client, [args.out], args.out / "failure-review.json")
    print(
        json_text(
            {
                k: v
                for k, v in r.items()
                if k in ("stage", "attempt", "metrics", "error")
            }
        )
    )
    raise SystemExit(int(r["stage"] == "rejected"))
