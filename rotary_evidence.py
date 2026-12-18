"""Independent evidence gates for single-axis, direct-drive assemblies."""
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path

from adapter_fit import sha
from rotary_fit import resolve
from subsystem_cad import require


def filtered_candidate(proposal, inventory):
    """Return a separate candidate only for a unique exact ordered match.
    inventory comes from the explicit user specification, independent of scoring.
    Preserve supports and spacings. Always solve and revalidate the new proposal.
    """
    keys = [tuple(x) for x in inventory]
    if not keys or len(keys) != len(set(keys)):
        return None
    matched, chain = [], []
    for item in proposal["chain"]:
        if item[0] in ("lock", "pattern"):
            key = (item[0], *item[2:])
            if key not in keys:
                continue
            matched.append(key)
        chain.append(item)
    if matched != keys or len(chain) == len(proposal["chain"]):
        return None
    return deepcopy(dict(proposal, chain=chain))


def verify_poses(design, poses):
    """Check rotation about X at the design height and fixed components at rest."""
    h = design["axis_height"]
    fixed = {"Base","Housing"} | {p[0] for p in design["plates"]}
    fixed.update(k for k, role, _ in design["rounds"] if role == "fixed")
    moving = {"Output"} | {k["id"] for k in design["keys"]}
    moving.update(k for k, role, _ in design["rounds"] if role == "rotating")
    require(not fixed & moving and len(poses) == 61, "Body groups or pose count")
    identity = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    for i, pose in enumerate(poses):
        require(abs(pose["angle"] - 6*i) < 1e-8, "Drive angle")
        a = math.radians(6*i)
        s, c = math.sin(a), math.cos(a)
        target = [[1,0,0,0],[0,c,-s,h*s],[0,s,c,h*(1-c)],[0,0,0,1]]
        require(set(pose["transforms"]) == fixed | moving, "Unexpected body inventory")
        for name, matrix in pose["transforms"].items():
            ref = target if name in moving else identity
            require(len(matrix)==4 and all(len(row)==4 for row in matrix), "Transform shape")
            require(all(abs(v-w)<1e-5 for row,expected in zip(matrix,ref)
                        for v,w in zip(row,expected)), f"Transform mismatch for {name} at sample {i}")


def verify_example(folder, proposal, stock):
    """Verify existing native evidence after the caller checks the brief separately."""
    folder = Path(folder)
    def read(name):
        return json.loads((folder/name).read_bytes())
    report = read("step-check.json")
    require(not report["errors"] and not report["drive"]["unreached"]
            and not report["swept"]["errors"], "STEP, engagement or clearance failure")
    require(report["step_sha"] == sha(folder/"project/result.step")
            and report["model_sha"] == sha(folder/"project/result.sc"), "Export mismatch")
    require(len(read("sweep.json")["samples"]) == 181, "Incomplete native sweep")
    design = read("design.json")
    require(design == resolve(proposal, stock), "Proposal and geometry disagree")
    verify_poses(design, read("motion.json"))
    return dict(parts=len(report["parts"]), min_gap=report["swept"]["minimum_mm"])


def paired(before, after):
    """Compare boolean outcomes by immutable task key, never by input order."""
    if not before or before.keys() != after.keys():
        raise ValueError("Unmatched cases")
    if any(type(x) is not bool for x in [*before.values(), *after.values()]):
        raise ValueError("Require a decision on every case")
    labels = {(True,True):"both", (False,True):"gain", (True,False):"loss", (False,False):"neither"}
    return dict(Counter(labels[before[k],after[k]] for k in before))
