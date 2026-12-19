"""Cross-check a planar closed-loop solver trace using measured body transforms."""
import numpy as np


def check_cycle(samples, fixed, input_body, output_body, axis, pivots, stroke, tol=0.005):
    """First-frame-relative 4x4 transforms, mm, degrees. Input turns about +Z.
    Pivots are (parent, child, initial world point). No inference or CAD required.
    """
    if len(samples) < 5:
        raise ValueError("Need at least five frames")
    angles = np.array([s["angle"] for s in samples], float)
    if not (np.isfinite(angles).all() and abs(angles[0]) < tol and
            abs(angles[-1]-360) < tol and np.all(np.diff(angles) > 0) and
            np.max(np.diff(angles)) <= 90):
        raise ValueError("Incomplete drive cycle")
    if not np.isfinite(stroke) or stroke <= 0 or not pivots:
        raise ValueError("Need a stroke and pivot evidence")
    direction = np.asarray(axis, dtype=float)
    if direction.shape != (3,) or not np.isclose(np.linalg.norm(direction), 1):
        raise ValueError("Slider axis must be a unit vector")
    travel = []
    for i, sample in enumerate(samples):
        poses = {k: np.asarray(t, float) for k, t in sample["transforms"].items()}
        for t in poses.values():
            if (t.shape != (4, 4) or not np.isfinite(t).all() or
                    not np.allclose(t[3], [0, 0, 0, 1]) or
                    not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-6) or
                    abs(np.linalg.det(t[:3,:3])-1) > 1e-6):
                raise ValueError("Invalid rigid pose")
            if i in (0, len(samples)-1) and np.max(abs(t-np.eye(4))) > tol:
                raise ValueError("Cycle is not closed")
        if np.max(abs(poses[fixed]-np.eye(4))) > tol:
            raise ValueError("Base moved")
        a = np.deg2rad(angles[i])
        if np.linalg.norm(poses[input_body][:3,0]-[np.cos(a), np.sin(a), 0]) > 1e-5:
            raise ValueError("Input rotation differs from command")
        out = poses[output_body]
        shift = out[:3,3] @ direction
        if np.linalg.norm(out[:3,3]-shift*direction) > tol or np.max(abs(out[:3,:3]-np.eye(3))) > 1e-5:
            raise ValueError("Output leaves guide axis")
        travel.append(float(shift))
        for parent, child, point in pivots:
            p = np.array([*point, 1.0])
            if not np.isfinite(p).all() or np.linalg.norm((poses[parent]-poses[child]) @ p) > tol:
                raise ValueError("Joint opens during motion")
    measured = max(travel)-min(travel)
    if abs(measured-stroke) > tol:
        raise ValueError(f"Measured stroke {measured:g} mm, expected {stroke:g} mm")
    return measured


def planar_rotation(angle_deg, pivot=(0., 0.)):
    """First-frame-relative transform for a rigid body turning around a fixed Z axis."""
    t = np.eye(4)
    c, s = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
    t[:2, :2] = [[c, -s], [s, c]]
    center = np.asarray(pivot[:2], float)
    t[:2, 3] = center - t[:2, :2] @ center
    return t


def _primitive(bounds):
    # A box is [x,y,z,X,Y,Z]. A round pin is [cx,cy,z,radius,Z].
    p = np.asarray(bounds, float)
    if p.shape not in ((5,), (6,)) or not np.isfinite(p).all() or p[-1] <= p[2]:
        raise ValueError("Invalid planar primitive")
    if len(p) == 5:
        if p[3] <= 0:
            raise ValueError("Invalid cylinder radius")
        return p[:2][None, :], p[3], p[2], p[-1]
    x, y, z, X, Y, Z = p
    if X <= x or Y <= y:
        raise ValueError("Invalid plate extents")
    return np.array([[x,y],[X,y],[X,Y],[x,Y]]), 0., z, Z


def _separation(a, b):
    """Signed XY distance for oriented rectangles and discs, plus a separating axis."""
    pa, ra, _, _ = a
    pb, rb, _, _ = b
    axes = []
    for p, q in ((pa, pb), (pb, pa)):
        if len(p) == 4:
            basis = p[1:3] - p[:2]
            basis /= np.linalg.norm(basis, axis=1)[:, None]
            axes.extend(basis)
            local = (q - p[0]) @ basis.T
            nearest = p[0] + np.clip(local, 0., (p[2]-p[0]) @ basis.T) @ basis
            delta = q-nearest
            dist = np.linalg.norm(delta, axis=1)
            j = dist.argmin()
            if dist[j] > 1.e-12:
                axes.append(delta[j]/dist[j])
    if not axes:
        d = pb[0] - pa[0]
        axes.append(d/np.linalg.norm(d) if np.linalg.norm(d) else np.array([1.,0.]))
    axes = np.array(axes)
    axes = np.vstack((axes, -axes))
    gap = (pb @ axes.T).min(axis=0) - (pa @ axes.T).max(axis=0) - ra - rb
    k = gap.argmax()
    return float(gap[k]), axes[k]


def adaptive_sweep(bounds, pose_at, angles, *, radii=None, deviation=None, gap=0.,
                   min_step_deg=.125, pairs=None, max_evals=4096):
    """Screen boxes and Z pins. Supply true poses, never interpolation of matrices.

    For a fixed-axis rotor give its maximum point radius, with one degree of
    body rotation per input degree. Zero denotes fixed or affine translation.
    For nonlinear couplers supply deviation(name, lo, hi), a certified upper
    bound on point-to-chord error in mm. No bound means no certification.
    Each body must keep its Z range fixed. XY margin applies across overlapping Z.
    """
    angles = np.asarray(angles, float)
    if (angles.ndim != 1 or len(angles) < 2 or not np.isfinite(angles).all()
            or np.any(np.diff(angles) <= 0) or np.max(np.diff(angles)) > 180
            or not np.isfinite([gap, min_step_deg]).all() or gap < 0 or min_step_deg <= 0):
        raise ValueError("Invalid sweep interval or clearance")
    raw = {k: _primitive(v) for k,v in bounds.items()}
    if deviation is None:
        if radii is None or not raw.keys() <= radii.keys():
            raise ValueError("Specify a chord bound for every body")
        def deviation(k, a, b):
            return 2*radii[k]*np.sin(np.deg2rad(b-a)/4)**2
    from itertools import combinations
    pairs = list(combinations(raw, 2) if pairs is None else pairs)
    report = dict(clear=True, subdivision_evals=0, min_clearance_mm=None,
                  min_clearance_angle_deg=None, closest_pair=None, violations=[])
    frames = {}
    cache = {}

    def frame(t):
        if t not in frames:
            values = pose_at(float(t))
            result = {}
            for k,(p,r,z,Z) in raw.items():
                m = np.asarray(values[k], float)
                if (m.shape != (4,4) or not np.isfinite(m).all()
                        or not np.allclose(m[2:], np.eye(4)[2:], atol=1.e-8, rtol=0)
                        or np.max(abs(m[:2,2])) > 1.e-8
                        or not np.allclose(m[:2,:2].T@m[:2,:2], np.eye(2), atol=1.e-7, rtol=0)
                        or np.linalg.det(m[:2,:2]) < 0):
                    raise ValueError("Expected planar rigid transform for "+k)
                result[k] = (p @ m[:2,:2].T + m[:2,3], r,z,Z)
            frames[t] = result
        return frames[t]

    def measure(i,j,t):
        key = (i,j,t)
        if key not in cache:
            f = frame(t)
            d, axis = _separation(f[i], f[j])
            cache[key] = d, axis
            if report["min_clearance_mm"] is None or d < report["min_clearance_mm"]:
                report.update(min_clearance_mm=d, min_clearance_angle_deg=float(t), closest_pair=[i,j])
        return cache[key]

    def check(i,j,a,b):
        left, right = measure(i,j,a), measure(i,j,b)
        for t,(d,_) in ((a,left),(b,right)):
            if d < gap - 1.e-9:
                return dict(pair=[i,j], angle_deg=float(t), shortfall_mm=gap-d,
                            penetration_mm=max(0.,-d), code="clearance")
        pads = [float(deviation(k,a,b)) for k in (i,j)]
        if not all(np.isfinite(pads)) or min(pads)<0:
            raise ValueError("Invalid chord bound")
        # One common separating axis at both ends separates the linearly
        # interpolated shapes for the entire interval, modulo chord errors.
        for axis in (left[1], right[1]):
            def projection(t):
                f = frame(t)
                return (min(f[j][0] @ axis) - max(f[i][0] @ axis) - f[i][1] - f[j][1])
            if min(projection(a),projection(b)) - sum(pads) >= gap + 1.e-10:
                return None
        m = (a+b)/2
        if b-a <= min_step_deg or report["subdivision_evals"] >= max_evals or m in (a,b):
            return dict(pair=[i,j], interval_deg=[float(a),float(b)], code="unresolved_bound")
        if m not in frames:
            report["subdivision_evals"] += 1
        return check(i,j,a,m) or check(i,j,m,b)

    for i,j in pairs:
        if raw[i][3] <= raw[j][2] or raw[j][3] <= raw[i][2]:
            continue
        for a,b in zip(angles,angles[1:]):
            fault = check(i,j,a,b)
            if fault:
                report["clear"] = False
                report["violations"].append(fault)
                break
    return report
