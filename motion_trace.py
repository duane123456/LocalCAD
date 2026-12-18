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
