"""Local trajectory conversion and deterministic verifier rewards. Never trains a model."""

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from agent_loop import prompt_messages, run_local, valid_motion, valid_stroke
from linkage_solver import TOPOLOGY_SCHEMA, dimension_linkage
from planar_fit import resolve_plates
from planar_tool import screen_candidate
from schemas import _matches, normalized

LEVELS = (
    "invalid",
    "schema_valid",
    "topology",
    "tier1_layout",
    "funcad_evidence",
    "tier2_verified_motion",
)


def canonical(obj):
    def rounded(x):
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rounded(v) for v in x]
        if isinstance(x, float):
            x = round(x, 4)
            return int(x) if x.is_integer() else x
        return x

    return json.dumps(rounded(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def brief_hash(brief):
    return digest(" ".join(brief.casefold().split()))


def split_for(brief, eval_fraction=0.2):
    return "eval" if int(brief_hash(brief)[:12], 16) / 16**12 < eval_fraction else "train"


def requested_stroke(brief):
    match = re.search(r"(?i)(?:stroke|travel)(?:\s+of)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*mm\b", brief)
    if not match:
        match = re.search(r"(?i)(\d+(?:\.\d+)?)\s*mm\s+(?:stroke|travel)\b", brief)
    return float(match[1]) if match else None


def costs(candidate):
    """Complexity and conservative swept footprint proxy. Only compare verified peers."""
    p = resolve_plates(normalized(candidate))
    boxes = [v for group in p["stock"].values() for v in group]
    low = [min(v[j] for v in boxes) for j in range(2)]
    high = [max(v[j + 3] for v in boxes) for j in range(2)]
    for idx in {0, *(candidate.get("full_turns") or [])}:
        _, _, name, _, x, y, *_ = candidate["joints"][idx]
        radius = max(r["outer_radius"] for r in p["sweep_bounds"] if r["body"] == name)
        for k, c in enumerate((x, y)):
            low[k] = min(low[k], c - radius)
            high[k] = max(high[k], c + radius)
    return len(candidate["plates"]) + len(candidate["joints"]), (high[0] - low[0]) * (high[1] - low[1])


@dataclass(frozen=True)
class RewardResult:
    reward: float
    stage: str
    diagnostics: dict


def compute_cad_reward(brief: str, candidate_json: dict, run_tier2: bool = False) -> RewardResult:
    """Evaluate data only. The optional native process owns a new temporary workspace."""
    obj = candidate_json
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except (ValueError, RecursionError):
            obj = None
    stroke = requested_stroke(brief)
    stage, diag = screen_candidate(obj, stroke, brief)
    if stage == "invalid":
        return RewardResult(-1.0, stage, diag)
    if stage == "schema_valid":
        return RewardResult(-0.6, stage, diag)
    if stage != "funcad_evidence":
        trials = diag["measurements"].get("adaptive", [])
        deficit = max([0.0] + [v.get("shortfall_mm", 0.0) for t in trials for v in t["violations"]])
        return RewardResult(-0.3 - 0.25 * deficit / (1 + deficit), stage, diag)
    if run_tier2:
        with tempfile.TemporaryDirectory() as tmp:
            code, failure = run_local(normalized(obj), Path(tmp), stroke)
            if code == 0:
                return RewardResult(1.0, LEVELS[-1], {})
            if failure.get("stage") == "infrastructure":
                raise RuntimeError("Verification unavailable. Discard this rollout.")
            return RewardResult(-0.3, "tier2_rejected", failure)
    # Count only passive leaves outside all input-to-output paths, never necessary links.
    neighbors = {p[0]: set() for p in obj["plates"]}
    required = {obj["plates"][0][0], obj["joints"][0][2]}
    for kind, a, b, *_ in obj["joints"]:
        neighbors[a].add(b)
        neighbors[b].add(a)
        if kind == "slider":
            required.add(b)
    surplus = sum(k not in required and len(v) < 2 for k, v in neighbors.items())
    return RewardResult(0.4 - min(0.1, 0.02 * surplus), stage, diag)


def read(path):
    return json.loads(path.read_bytes())


def evidence(path, root, obj, stroke, fingerprint=None):
    """Bind native receipts to the original design, not just the logged boolean."""
    try:
        path = path.resolve()
        if path.name != "verified-motion.json" or not path.is_relative_to(root):
            return False
        if fingerprint and hashlib.sha256(path.read_bytes()).hexdigest() != fingerprint:
            return False
        native = path.parent
        for name in ("design.json", "result.step"):
            f = native / name
            if not f.is_file() or f.is_symlink() or not f.stat().st_size:
                return False
        return normalized(read(native / "design.json")) == normalized(obj) and valid_motion(
            read(path), stroke
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _events(roots):
    seen = set()
    for root in sorted({Path(r).resolve() for r in roots}):
        if not root.is_dir():
            raise ValueError("Expected a run root")
        for log in sorted(root.rglob("trajectory.jsonl")):
            if log.resolve() in seen or not log.resolve().is_relative_to(root):
                continue
            seen.add(log.resolve())
            with log.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            raise ValueError
                    except ValueError:
                        event = {}
                    yield log, log.parent, event
        for receipt in sorted(root.rglob("verified-motion.json")):
            if not receipt.resolve().is_relative_to(root):
                continue
            parent = receipt.parent
            ancestry = [p for p in (parent, *parent.parents) if p.is_relative_to(root)]
            if any((p / "trajectory.jsonl").exists() for p in ancestry):
                continue
            job = next((p / "job.json" for p in ancestry if (p / "job.json").is_file()), None)
            try:
                if not job or not (parent / "design.json").is_file():
                    continue
                info = read(job)
                yield (
                    job,
                    root,
                    dict(
                        prompt=info["brief"],
                        fit_profile=info.get("fit_profile"),
                        stroke=info.get("stroke_mm"),
                        candidate=read(parent / "design.json"),
                        verified_motion_path=str(receipt),
                    ),
                )
            except (ValueError, KeyError, TypeError, OSError):
                continue


def training_target(event, design, brief, stroke):
    """Keep the model's contract distinct from geometry compiled for scoring."""
    raw = event.get("raw_json")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    answer = event.get("proposal", raw)
    if "proposal" in event and "raw_json" in event and answer != raw:
        raise ValueError("Logged answer disagrees with source")
    # Old trajectories stored the topology only in raw_json.
    graph = isinstance(answer, dict) and ("pivots" in answer or "guides" in answer)
    mode = event.get("proposal_mode", "topology" if graph else "plates")
    if mode not in ("plates", "topology") or graph and mode == "plates":
        raise ValueError("Inconsistent proposal mode")
    messages = prompt_messages(brief, stroke, topology=mode == "topology")
    if event.get("initial_messages", messages) != messages:
        raise ValueError("Unknown prompt contract")
    if mode == "topology":
        if not _matches(answer, TOPOLOGY_SCHEMA):
            raise ValueError("Invalid topology response")
        if design is not None:
            compiled = dimension_linkage(answer, stroke)
            if compiled != design:
                raise ValueError("Topology does not recreate the logged design")
        return mode, messages, answer
    return mode, messages, design


def build_dataset(roots, out_dir, eval_fraction=0.2):
    if not 0 <= eval_fraction <= 1:
        raise ValueError("Invalid evaluation fraction")
    if isinstance(roots, (str, Path)):
        roots = [roots]
    rows = []
    stages = Counter()
    failures = Counter()
    skipped = 0
    for log, root, r in _events(roots):
        # The current training template has no process fields. Do not lose the
        # constraint and teach two incompatible answers for the same brief.
        if r.get("fit_profile") is not None:
            skipped += 1
            continue
        brief = r.get("prompt") or r.get("brief")
        if not isinstance(brief, str) or not brief.strip() or r.get("status") == "worker_error":
            skipped += 1
            continue
        stroke = r.get("stroke")
        if stroke is None:
            stroke = requested_stroke(brief)
        if not valid_stroke(stroke):
            skipped += 1
            continue
        obj = r.get("candidate", r.get("raw_json"))
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except ValueError:
                pass
        try:
            stage, diag = screen_candidate(obj, stroke, brief)
            if stage != "invalid":
                obj = normalized(obj)
            mode, messages, answer = training_target(r, obj, brief, stroke)
            geo = digest(canonical(obj if obj is not None else answer))
        except (TypeError, ValueError, RecursionError, KeyError, IndexError, ArithmeticError):
            skipped += 1
            continue
        file = r.get("verified_motion_path")
        if stage == "funcad_evidence" and isinstance(file, str) and file:
            if evidence(root / file, root, obj, stroke, r.get("receipt_sha256")):
                stage = LEVELS[-1]
            else:
                skipped += 1
                continue
        if (
            stage != "invalid"
            and isinstance(r.get("diagnostics"), dict)
            and r["diagnostics"].get("errors")
        ):
            diag = r["diagnostics"]
        stages[stage] += 1
        if diag.get("errors"):
            failures[diag.get("stage", stage)] += 1
        rows.append(
            dict(
                brief=brief,
                stroke=stroke,
                log=log,
                split=split_for(brief, eval_fraction),
                key=(brief_hash(brief), stroke, mode),
                mode=mode,
                messages=messages,
                answer=answer,
                obj=obj,
                geo=geo,
                level=LEVELS.index(stage),
                stage=stage,
                diag=diag,
                failed=bool(diag.get("errors") or r.get("tier2_passed") is False),
            )
        )

    # Reserve a geometry for eval if it occurs in both splits, even under a different brief.
    held = {r["geo"] for r in rows if r["split"] == "eval" and r["level"] > 0}
    histories = defaultdict(list)
    winners = defaultdict(dict)
    pairs = {}
    sft = {}

    def prefer(good, bad, reason):
        if good["geo"] == bad["geo"] or not bad["answer"] or good["answer"] == bad["answer"]:
            return
        key = (good["key"], good["geo"], bad["geo"])
        meta = dict(
            brief_hash=good["key"][0],
            reason=reason,
            chosen_stage=good["stage"],
            rejected_stage=bad["stage"],
            diagnostics=bad["diag"] if bad["failed"] else {},
        )
        pairs.setdefault(
            key,
            dict(
                prompt=good["brief"],
                stroke=good["stroke"],
                split=good["split"],
                proposal_mode=good["mode"],
                messages=good["messages"],
                chosen=good["answer"],
                rejected=bad["answer"],
                metadata=meta,
            ),
        )

    for r in rows:
        if r["split"] == "train" and r["geo"] in held:
            skipped += 1
            continue
        history = histories[r["log"], r["key"]]
        if not r["failed"] or r["level"] >= 3:
            for old in history:
                if old["failed"] and old["level"] < r["level"]:
                    prefer(r, old, "repair")
        history.append(r)
        if r["stage"] == LEVELS[-1] and not r["failed"]:
            winners[r["key"]][r["geo"]] = r
            sample_id = digest(r["mode"] + ":" + r["geo"])
            sft.setdefault(
                sample_id,
                dict(
                    id=sample_id,
                    proposal_mode=r["mode"],
                    split=r["split"],
                    brief_hash=r["key"][0],
                    messages=r["messages"],
                    answer=r["answer"],
                ),
            )
    for group in winners.values():
        ranked = sorted((costs(r["obj"]), k) for k, r in group.items())
        for i, (cost, key) in enumerate(ranked):
            for other, k in ranked[i + 1 :]:
                if cost != other and cost[0] <= other[0] and cost[1] <= other[1]:
                    prefer(group[key], group[k], "smaller_verified_assembly")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(
        stages=dict(stages),
        failures=dict(failures),
        skipped=skipped,
        unique_briefs=len({x["key"][0] for x in rows}),
        splits={},
    )
    files = {"sft_verified": list(sft.values()), "dpo_pairs": list(pairs.values())}
    if any((out / name).exists() for name in ["dataset_stats.json", *(n + ".jsonl" for n in files)]):
        raise FileExistsError("Choose an unused dataset output")
    for name, records in files.items():
        with (out / (name + ".jsonl")).open("x", encoding="utf8") as stream:
            for r in records:
                stream.write(json.dumps(r, allow_nan=False, sort_keys=True) + "\n")
        stats[name] = len(records)
        stats["splits"][name] = dict(Counter(x["split"] for x in records))
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--eval-fraction", type=float, default=0.2)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.roots, args.out, args.eval_fraction), indent=2))
