"""LocalCAD subset of FunCAD-Harness, commit 34b6dbe8573ebbdc02d495bdc7cf90a1ef7a5d4b.
https://github.com/thegenlab/fun-CAD-harness
Adapted from mechanism/joint_realization.py and slim_harness/measurements.py.
Use ValueError, local joint metadata, millimetre adapters and measured body poses.

MIT License

Copyright (c) 2026 The FunCAD-Harness Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations
from typing import Sequence, Mapping, Any
from dataclasses import dataclass
import math
import numpy as np

MAXIMUM_AXIS_OFFSET_M = 0.001
MAXIMUM_AXIS_ANGLE_ERROR_RAD = 0.01

@dataclass(frozen=True)
class RevoluteProofRequirement:
    origin_abs_m: tuple
    axis_abs: tuple

def _unit(value: Sequence[float], *, label: str) -> tuple[float, float, float]:
    length = math.sqrt(sum(float(item) ** 2 for item in value))
    if length <= 1.0e-12:
        raise ValueError(
            "JOINT_REALIZATION_REQUIREMENT_INVALID",
            f"{label} must be nonzero",
        )
    return tuple(float(item) / length for item in value)

def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(left, right))

def _sub(
    left: Sequence[float],
    right: Sequence[float],
) -> tuple[float, float, float]:
    return tuple(float(a) - float(b) for a, b in zip(left, right))

def _norm(value: Sequence[float]) -> float:
    return math.sqrt(_dot(value, value))

def _cylindrical_features(shape: Any) -> list[dict[str, Any]]:
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    features: list[dict[str, Any]] = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    face_index = 0
    while explorer.More():
        face_index += 1
        face = TopoDS.Face_s(explorer.Current())
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() == GeomAbs_Cylinder:
            cylinder = surface.Cylinder()
            axis = cylinder.Axis()
            location = axis.Location()
            direction = axis.Direction()
            feature_axis = _unit(
                (
                    float(direction.X()),
                    float(direction.Y()),
                    float(direction.Z()),
                ),
                label="cylindrical feature axis",
            )
            first_u = float(surface.FirstUParameter())
            last_u = float(surface.LastUParameter())
            first_v = float(surface.FirstVParameter())
            last_v = float(surface.LastVParameter())
            middle_u = 0.5 * (first_u + last_u)
            axial_endpoints_abs_m: list[tuple[float, float, float]] = []
            for parameter in (first_v, last_v):
                point = surface.Value(middle_u, parameter)
                point_m = (
                    float(point.X()) * 1.0e-3,
                    float(point.Y()) * 1.0e-3,
                    float(point.Z()) * 1.0e-3,
                )
                axial_endpoints_abs_m.append(point_m)
            features.append(
                {
                    "face_index": face_index,
                    "origin_abs_m": (
                        float(location.X()) * 1.0e-3,
                        float(location.Y()) * 1.0e-3,
                        float(location.Z()) * 1.0e-3,
                    ),
                    "axis_abs": feature_axis,
                    "radius_m": float(cylinder.Radius()) * 1.0e-3,
                    "surface_role": (
                        "bore"
                        if face.Orientation() == TopAbs_REVERSED
                        else "pin"
                    ),
                    "axial_endpoints_abs_m": tuple(axial_endpoints_abs_m),
                }
            )
        explorer.Next()
    return features

def _axis_match(
    feature: Mapping[str, Any],
    requirement: RevoluteProofRequirement,
) -> tuple[float, float, tuple[float, float, float]]:
    declared_axis = _unit(requirement.axis_abs, label="declared joint axis")
    feature_axis = _unit(feature["axis_abs"], label="feature axis")
    alignment = _dot(declared_axis, feature_axis)
    angle_error = math.acos(max(-1.0, min(1.0, abs(alignment))))
    origin_to_joint = _sub(
        requirement.origin_abs_m,
        feature["origin_abs_m"],
    )
    axial = _dot(origin_to_joint, feature_axis)
    axis_anchor = tuple(
        float(feature["origin_abs_m"][index])
        + axial * feature_axis[index]
        for index in range(3)
    )
    offset_m = _norm(_sub(requirement.origin_abs_m, axis_anchor))
    return angle_error, offset_m, axis_anchor

def _matching_cylinders(
    features: Sequence[Mapping[str, Any]],
    requirement: RevoluteProofRequirement,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    declared_axis = _unit(requirement.axis_abs, label="declared joint axis")
    for feature in features:
        angle_error, offset_m, axis_anchor = _axis_match(feature, requirement)
        if (
            angle_error <= MAXIMUM_AXIS_ANGLE_ERROR_RAD
            and offset_m <= MAXIMUM_AXIS_OFFSET_M
        ):
            axial_coordinates = [
                _dot(endpoint, declared_axis)
                for endpoint in feature["axial_endpoints_abs_m"]
            ]
            matches.append(
                {
                    **dict(feature),
                    "axis_angle_error_rad": angle_error,
                    "axis_offset_m": offset_m,
                    "axis_anchor_abs_m": axis_anchor,
                    "axial_interval_abs_m": (
                        min(axial_coordinates),
                        max(axial_coordinates),
                    ),
                }
            )
    return matches

def _axis_point_at_declared_coordinate(
    feature: Mapping[str, Any],
    declared_axis: Sequence[float],
    coordinate_m: float,
) -> tuple[float, float, float]:
    axis = _unit(feature["axis_abs"], label="feature axis")
    declared = _unit(declared_axis, label="declared joint axis")
    denominator = _dot(axis, declared)
    if abs(denominator) <= 1.0e-12:
        raise ValueError(
            "JOINT_REALIZATION_REQUIREMENT_INVALID",
            "a matched cylindrical feature is perpendicular to the joint axis",
        )
    origin = tuple(float(item) for item in feature["origin_abs_m"])
    distance = (coordinate_m - _dot(origin, declared)) / denominator
    return tuple(
        origin[index] + distance * axis[index] for index in range(3)
    )

def _paired_measurements(
    parent_matches: Sequence[Mapping[str, Any]],
    child_matches: Sequence[Mapping[str, Any]],
    *,
    declared_axis: Sequence[float],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    axis = _unit(declared_axis, label="declared joint axis")
    for parent in parent_matches:
        for child in child_matches:
            if parent.get("surface_role") == child.get("surface_role"):
                continue
            pin = parent if parent.get("surface_role") == "pin" else child
            bore = parent if parent.get("surface_role") == "bore" else child
            radial_clearance_m = (
                float(bore["radius_m"]) - float(pin["radius_m"])
            )
            parent_interval = parent["axial_interval_abs_m"]
            child_interval = child["axial_interval_abs_m"]
            overlap_start_m = max(
                float(parent_interval[0]), float(child_interval[0])
            )
            overlap_end_m = min(
                float(parent_interval[1]), float(child_interval[1])
            )
            axial_overlap_m = max(0.0, overlap_end_m - overlap_start_m)
            sample_coordinates = (
                (overlap_start_m, overlap_end_m)
                if axial_overlap_m > 0.0
                else (0.5 * (overlap_start_m + overlap_end_m),)
            )
            separation_samples: list[dict[str, float]] = []
            for coordinate_m in sample_coordinates:
                parent_point = _axis_point_at_declared_coordinate(
                    parent, axis, coordinate_m
                )
                child_point = _axis_point_at_declared_coordinate(
                    child, axis, coordinate_m
                )
                separation_samples.append(
                    {
                        "declared_axis_coordinate_m": coordinate_m,
                        "axis_separation_m": _norm(
                            _sub(parent_point, child_point)
                        ),
                    }
                )
            axis_separation_m = max(
                item["axis_separation_m"] for item in separation_samples
            )
            pair_alignment = abs(
                _dot(parent["axis_abs"], child["axis_abs"])
            )
            pair_axis_angle_error_rad = math.acos(
                max(-1.0, min(1.0, pair_alignment))
            )
            candidates.append(
                {
                    "parent_feature": dict(parent),
                    "child_feature": dict(child),
                    "radial_clearance_m": radial_clearance_m,
                    "axis_separation_m": axis_separation_m,
                    "axis_separation_samples": separation_samples,
                    "pair_axis_angle_error_rad": pair_axis_angle_error_rad,
                    "axial_overlap_m": axial_overlap_m,
                }
            )
    return sorted(
        candidates,
        key=lambda item: (
            str(item["parent_feature"].get("solid_id") or ""),
            int(item["parent_feature"].get("face_index") or 0),
            str(item["child_feature"].get("solid_id") or ""),
            int(item["child_feature"].get("face_index") or 0),
        ),
    )

def _finite_scalar(value, label):
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "fiu" or not np.isfinite(array):
        raise ValueError(f"{label} must be a finite number")
    return float(array)

def cycles(values, minimum_stroke, return_tolerance) -> int:
    """Count complete consecutive-extrema excursions; see the module contract."""
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or not data.size or not np.isfinite(data).all():
        raise ValueError("Cycle counting requires a nonempty finite one-dimensional signal")
    stroke = _finite_scalar(minimum_stroke, "minimum_stroke")
    tolerance = _finite_scalar(return_tolerance, "return_tolerance")
    if stroke <= 0 or tolerance < 0:
        raise ValueError("minimum_stroke must be positive and return_tolerance nonnegative")
    if data.size < 3:
        return 0
    noise = 64 * np.finfo(float).eps * max(stroke, float(np.max(np.abs(data))))
    turning = [(0, float(data[0]))]
    direction = 0
    extreme_index, extreme = 0, float(data[0])
    for index in range(1, len(data)):
        value = float(data[index])
        if direction == 0:
            change = value - turning[0][1]
            if abs(change) > noise:
                direction = 1 if change > 0 else -1
                extreme_index, extreme = index, value
        elif direction * (value - extreme) >= 0:
            extreme_index, extreme = index, value
        elif direction * (value - extreme) < -noise:
            turning.append((extreme_index, extreme))
            direction = -direction
            extreme_index, extreme = index, value
    if turning[-1][0] != len(data) - 1:
        turning.append((len(data) - 1, float(data[-1])))
    count, index = 0, 0
    while index + 2 < len(turning):
        a, b, c = (point[1] for point in turning[index:index + 3])
        opposite_legs = (b > a and c < b) or (b < a and c > b)
        if (opposite_legs and abs(b-a) + noise >= stroke and abs(c-b) + noise >= stroke
                and abs(c-a) <= tolerance + noise):
            count += 1
            index += 2  # Adjacent cycles may share their returned endpoint only.
        else:
            index += 1
    return count

def surface_pairs(left, right, joint):
    """Read both STEP solids without treating an abstract joint as a pin."""
    req=RevoluteProofRequirement(tuple(float(x)/1000 for x in joint['pivot']),tuple(joint['axis']))
    def features(body):
        return _matching_cylinders(_cylindrical_features(body.wrapped),req)
    a,b=features(left),features(right)
    pairs=_paired_measurements(a,b,declared_axis=req.axis_abs)
    return [dict(pin_on_parent=v['parent_feature']['surface_role']=='pin',
                 pin_diameter_mm=2000*min(f['radius_m'] for f in (v['parent_feature'],v['child_feature']) if f['surface_role']=='pin'),
                 radial_gap_mm=1000*v['radial_clearance_m'],
                 overlap_mm=1000*v['axial_overlap_m'],
                 offset_mm=1000*v['axis_separation_m'],
                 angle_rad=v['pair_axis_angle_error_rad']) for v in pairs]

def pair_error(pairs, joint, observed):
    if not pairs:return 'No opposing pin and bore surfaces on this axis'
    facing=[p for p in pairs if p['overlap_mm']>.01]
    if not facing:return 'Pin and bore do not engage along the joint axis'
    clear=[p for p in facing if p['radial_gap_mm']>=-1e-6]
    if not clear:return 'Pin is too wide for the engaged bore'
    aligned=[p for p in clear if p['offset_mm']<=max(0,p['radial_gap_mm'])+1e-6 and
             p['angle_rad']<=MAXIMUM_AXIS_ANGLE_ERROR_RAD]
    if not aligned:return 'Pin axis runs outside available bore clearance'
    if 'gap_mm' in joint:
        target=joint['gap_mm']
        near=min(aligned,key=lambda p:abs(p['radial_gap_mm']-target))
        if abs(near['radial_gap_mm']-target)>.005:
            return f"Radial gap {near['radial_gap_mm']:.4g} mm, expected {target:g} mm"
    if not observed:return 'Cylindrical faces found but material probes did not verify the fit'
    for p in aligned:
        if (p['pin_on_parent']==(observed['pin']==joint['mate']) and
            abs(p['pin_diameter_mm']-observed['pin_diameter_mm'])<.005 and
            abs(p['radial_gap_mm']-observed['clearance_mm'])<.005 and
            p['overlap_mm']>=observed['engagement_mm']-.005):
            return None
    return 'Surface pair disagrees with measured pin or engagement'

def slider_cycle(poses, moving, axis, travel, tolerance=.005):
    """Require every driven body's actual transform to follow an out-and-back cycle."""
    from motion_bodies import world
    axis=np.asarray(axis,float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-8:
        raise ValueError('Invalid travel axis')
    axis=axis/np.linalg.norm(axis)
    if not math.isfinite(travel) or abs(travel)<=tolerance or not moving or len(poses)!=17:
        raise ValueError('Missing full slider cycle')
    states=[world(row) for row in poses[::2]]
    first=states[0]
    if not moving.issubset({k[1] for k in first}) or any(s.keys()!=first.keys() for s in states):
        raise ValueError('Slider cycle body inventory changed')
    for row in poses[1::2]:
        if not row.get('moved') or any(row.get(k) for k in ('errors','conflicts','stopped_by_contact','stopped_by_loop','held')):
            raise ValueError('Drive stopped during cycle')
    targets=np.array([0,1,2,3,4,3,2,1,0])*travel/4
    measurements=[]
    for key,t in first.items():
        delta=np.array([s[key] for s in states])-np.array(t)
        if key[1] in moving:
            signal=delta[:,:3,3]@axis
            count=cycles(signal,abs(travel)-tolerance,tolerance)
            if count!=1:raise ValueError('Incomplete return cycle on '+key[1])
            measurements.append(dict(body=key[1],cycles=count,stroke_mm=round(float(np.ptp(signal)),6),
                                     return_error_mm=round(float(abs(signal[-1])),6)))
            delta[:,:3,3]-=targets[:,None]*axis
        if not np.isfinite(delta).all() or np.max(abs(delta))>tolerance:
            raise ValueError('Unexpected position or orientation during cycle on '+key[1])
    return measurements
