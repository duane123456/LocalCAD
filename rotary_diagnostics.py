"""First-fault attribution for portable station measurements, DEX proposals and serial probes."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from coaxial import aligned
from feedback import repair_feedback
from rotary_evidence import verify_poses
from rotary_fit import resolve

STAGES = (
    "schema_and_keys",
    "coaxial_and_axial_stack",
    "fit_and_engagement",
    "capacity_and_stops",
    "transmission_motion",
)


class Fault(Exception):
    def __init__(self, stage, code, reason, **metrics):
        self.stage = stage
        self.code = code
        self.reason = reason
        self.metrics = metrics


def number(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise Fault(0, "number", "Use finite numeric measurements")
    return x


def require(ok, stage, code, reason, **metrics):
    if not ok:
        raise Fault(stage, code, reason, **metrics)


def _raw(proposal, stock):
    """Run the same resolver, including its capacity and key-seat modules."""
    for key, n in (("base", 3), ("shaft", 2), ("mount", 4)):
        require(len(proposal[key]) == n, 0, "record_width", "Check " + key + " array")
    names = set()
    targets = set()
    for row in proposal["chain"]:
        kind = row[0]
        require(
            len(row) == {"journal": 7, "lock": 4, "space": 2, "pattern": 6}.get(kind),
            0,
            "station_record",
            "Check station kind and field count",
        )
        if kind != "space":
            require(row[1] not in names, 0, "duplicate", "Assign unique station names")
            names.add(row[1])
        if kind in ("lock", "pattern"):
            targets.add(row[1])
    drive = proposal.get("drive") or {}
    if drive.get("method") == "parallel_key" and "targets" in drive:
        require(set(drive["targets"]) == targets, 0, "key_reference", "Check keyed lock/pattern IDs")
    try:
        return resolve(proposal, stock)
    except ValueError as e:
        reason = str(e)
        for stage, code, terms in (
            (
                0,
                "schema",
                (
                    "unknown",
                    "unsupported",
                    "invalid locked",
                    "duplicate",
                    "id conflict",
                    "positive dimension",
                ),
            ),
            (1, "stack", ("stack", "axis", "station", "space", "support", "footprint")),
            (
                2,
                "engagement",
                ("engagement", "seat", "journal", "key", "sleeve", "interferes", "wall", "bridge"),
            ),
            (3, "capacity", ("pack", "line", "flange", "diameter")),
        ):
            if any(term in reason.lower() for term in terms):
                raise Fault(stage, code, reason) from e
        raise Fault(0, "proposal", reason) from e


def _motion(case, margins):
    rows = case["stages"]
    spec = case["probe"]
    expected = spec["stages"]
    require(
        isinstance(rows, list) and len(rows) == len(expected) > 0,
        0,
        "stage_count",
        "Return exactly one transfer per requested interface",
        expected=len(expected),
    )
    for i, r in enumerate(rows):
        require(isinstance(r, list) and len(r) == 5, 0, "transfer_row", "Use five fields per stage")
        a, b, s, p, u = r
        require(
            all(type(v) is int and abs(v) == 1 for v in (s, p)),
            0,
            "sign_power",
            "Sign and ratio power must be integers of magnitude one",
        )
        require(
            u == ("mm" if expected[i] == "rack_pinion" else "deg"),
            0,
            "units",
            "Use degrees for rotation and mm for rack displacement",
            index=i,
        )
    require(bool(spec["samples"]), 0, "samples", "Need independent reference samples")
    for sample in spec["samples"]:
        value = number(sample["input_angle"])
        for i, (a, b, s, p, u) in enumerate(rows):
            require(
                a == ("driver" if i == 0 else f"output_{i}") and b == f"output_{i + 1}",
                4,
                "path",
                "Restore the immediate input/output path",
                index=i,
            )
            value *= s * number(sample["ratios"][i]) ** p
            if u == "mm":
                value = math.radians(value) * 6 * number(sample["layout_scale"])
            delta = abs(value - number(sample["targets"][i]))
            require(
                delta <= 1.0e-6,
                4,
                "transfer",
                "Check direction and driven/driver ratio",
                **{"error_" + u: delta, "index": i},
            )
    margins["matched_stages"] = len(rows)


def _check(c, margins):
    require(
        c.get("units", "mm") == "mm" and c.get("angles", "deg") in ("deg", "degrees"),
        0,
        "units",
        "Use mm and degrees",
    )
    require(any(k in c for k in ("proposal", "stations", "probe")), 0, "empty", "No probe or assembly")
    stations = c.get("stations", [])
    require(
        isinstance(stations, list) and ("stations" not in c or stations),
        0,
        "stations",
        "Missing stations",
    )
    ids = set()
    for r in stations:
        k = r["id"]
        require(isinstance(k, str) and k and k not in ids, 0, "reference", "Check unique station IDs")
        ids.add(k)
        require(number(r["end"]) > number(r["start"]), 0, "span", "Station length must be positive")
        require(len(r.get("center", [0, 0])) == 2, 0, "center", "Expected two transverse coordinates")
        for x in r.get("center", [0, 0]):
            number(x)
    for key in c.get("keys", []):
        require(key["station"] in ids, 0, "key_reference", "Unknown key target")
    # Validate serial record shape before making any mechanical claim.
    motion_error = None
    if "probe" in c:
        try:
            _motion(c, margins)
        except Fault as exc:
            if exc.stage == 0:
                raise
            motion_error = exc
    native = None
    if "proposal" in c:
        native = _raw(c["proposal"], c["stock"])
    datum = dict(axis=c.get("axis", "X"), center=c.get("center", [0, 0]), socket=1.0)
    require(datum["axis"] in ("X", "Y", "Z") and len(datum["center"]) == 2, 0, "axis", "Invalid axis")
    for i, r in enumerate(stations):
        k = r["id"]
        current = dict(axis=r.get("axis", datum["axis"]), center=r.get("center", [0, 0]), socket=1.0)
        require(
            aligned(datum, current),
            1,
            "coaxial",
            "Align " + k + " with the common centreline",
            offset_mm=math.dist(datum["center"], current["center"]),
        )
        if i:
            gap = r["start"] - stations[i - 1]["end"]
            diff = gap - number(r.get("gap_before", 0))
            require(abs(diff) <= 1.0e-6, 1, "axial_gap", "Check gap before " + k, axial_error_mm=diff)
    for r in stations:
        if "bore" in r:
            gap = (number(r["bore"]) - number(r["shaft"])) / 2
            margin = gap - number(r.get("radial_gap", 0))
            require(
                margin >= -1.0e-6,
                2,
                "radial_fit",
                "Check bore clearance at " + r["id"],
                radial_shortfall_mm=-margin,
            )
            margins["min_radial_margin_mm"] = min(margins.get("min_radial_margin_mm", margin), margin)
        length = r["end"] - r["start"]
        engagement = min(length, number(r.get("engagement_mm", length)))
        short = number(r.get("required_engagement_mm", 0)) - engagement
        require(
            short <= 1.0e-6,
            2,
            "engagement",
            "Increase contact length at " + r["id"],
            engagement_deficit_mm=short,
        )
    for key in c.get("keys", []):
        require(
            number(key["engagement_mm"]) > number(key["width_mm"]) / 2 > 0
            and 0 < number(key["floor"]) < number(key["top"])
            and math.hypot(key["top"], key["width_mm"] / 2) < number(key["outer_diameter"]) / 2,
            2,
            "key_seat",
            "Check seated engagement and remaining hub wall at " + key["station"],
        )
    for subject in [c, *stations]:
        for load, limit in (
            ("torque_nm", "capacity_nm"),
            ("load_n", "capacity_n"),
            ("travel_mm", "stop_mm"),
        ):
            if load in subject:
                margin = number(subject[limit]) - abs(number(subject[load]))
                require(margin >= 0, 3, limit, "Check declared " + limit, **{limit + "_margin": margin})
                margins[limit + "_margin"] = min(margins.get(limit + "_margin", margin), margin)
    if motion_error:
        raise motion_error
    if "poses" in c:
        require(native is not None, 0, "poses", "Pose replay requires a resolved design")
        try:
            verify_poses(native, c["poses"])
        except ValueError as exc:
            raise Fault(4, "pose", str(exc)) from exc
    for edge in c.get("transfers", []):
        require(edge["a"] in ids and edge["b"] in ids, 0, "unknown_shaft", "Use existing shaft IDs")
    previous = None
    for edge in c.get("transfers", []):
        require(
            (previous is None or previous == edge["a"])
            and edge["a"] != edge["b"]
            and edge.get("engaged", True) is True,
            4,
            "path",
            "Broken torque path at " + edge["a"],
        )
        delta = abs(number(edge["actual"]) - number(edge["expected"]))
        require(delta <= 1.0e-6, 4, "ratio", "Check signed transmission ratio", ratio_mismatch=delta)
        previous = edge["b"]
    if "sweep" in c:
        sweep = c["sweep"]
        require(
            not any(
                sweep.get(k) for k in ("stopped_by", "touching_at_start", "budget_exceeded", "error")
            )
            and sweep.get("stopped_at") is None
            and len(sweep["samples"]) == 181
            and all(abs(number(x["value"]) - 2 * i) < 1e-6 for i, x in enumerate(sweep["samples"])),
            4,
            "binding",
            "Incomplete or obstructed sweep",
        )
    if "report" in c:
        report = c["report"]
        require(
            not report["drive"]["unreached"] and not report["drive"]["errors"],
            4,
            "path",
            "Native torque path incomplete",
        )
        require(
            not report["swept"]["errors"] and not report["errors"],
            4,
            "binding",
            "Native sweep or interface errors",
            minimum_mm=report["swept"]["minimum_mm"],
        )


def diagnose(case):
    margins = {}
    try:
        _check(case, margins)
    except (Fault, ValueError, AttributeError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
        f = exc if isinstance(exc, Fault) else Fault(0, "malformed", "Missing or invalid probe fields")
        stage = STAGES[f.stage]
        return dict(
            passed=False,
            stage=stage,
            code=f.code,
            metrics={**margins, **f.metrics},
            feedback=repair_feedback(stage, [f.reason], **f.metrics),
        )
    return dict(passed=True, stage="passed", code="ok", metrics=margins, feedback={})


def minimize_failing_case(case):
    """Greedy 1-minimal reproducer over removable records. Never mutates the input."""
    current = deepcopy(case)

    def signature(c):
        r = diagnose(c)
        return r["stage"], r["code"]

    wanted = signature(current)
    if wanted[0] == "passed":
        raise ValueError("A failing case is required")
    changed = True
    while changed:
        changed = False
        for field in ("stations", "transfers", "keys", "components", "stages", "chain"):
            source = current.get("proposal", {}) if field == "chain" else current
            records = source.get(field)
            if not isinstance(records, list):
                continue
            for i in reversed(range(len(records))):
                candidate = deepcopy(current)
                target = candidate["proposal"] if field == "chain" else candidate
                del target[field][i]
                if field == "stages" and "probe" in candidate:
                    spec = candidate["probe"]
                    if i >= len(spec["stages"]):
                        continue
                    del spec["stages"][i]
                    for sample in spec["samples"]:
                        for name in ("ratios", "targets"):
                            del sample[name][i]
                if signature(candidate) == wanted:
                    current = candidate
                    changed = True
                    break
            if changed:
                break
    return current


def run_suite(cases, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reports = [diagnose(case) for case in cases]
    counts = Counter(x["stage"] for x in reports)
    signatures = Counter(x["stage"] + "/" + x["code"] for x in reports if not x["passed"])
    values = defaultdict(list)
    for item in reports:
        for key, v in item["metrics"].items():
            if key != "index":
                values[key].append(v)
    metrics = {
        k: dict(count=len(v), minimum=min(v), median=statistics.median(v), maximum=max(v))
        for k, v in values.items()
    }
    data = dict(stages=counts, signatures=signatures.most_common(), metrics=metrics, cases=reports)
    table = ["| First failure or pass | Cases |", "|---|---:|"]
    table.extend(f"| {s} | {counts[s]} |" for s in (*STAGES, "passed"))
    table.extend(["", "| Signature | Count |", "|---|---:|"])
    table.extend(f"| {s} | {n} |" for s, n in signatures.most_common())
    table.extend(["", "| Metric | Min | Median | Max |", "|---|---:|---:|---:|"])
    table.extend(
        f"| {k} | {v['minimum']:.5g} | {v['median']:.5g} | {v['maximum']:.5g} |"
        for k, v in metrics.items()
    )
    with (output / "probe_report.json").open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    with (output / "probe_report.md").open("x", encoding="utf8") as f:
        f.write("\n".join(table) + "\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON array of cases")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--minimize", action="store_true", help="Local records only. Review before sharing."
    )
    args = parser.parse_args()
    cases = json.loads(args.input.read_bytes())
    report = run_suite(cases, args.output)
    if args.minimize:
        for i, (c, r) in enumerate(zip(cases, report["cases"])):
            if not r["passed"]:
                with (args.output / f"minimal-{i}.json").open("x", encoding="utf8") as f:
                    json.dump(minimize_failing_case(c), f, indent=2)
