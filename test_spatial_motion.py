import math
import unittest
from copy import deepcopy

import numpy as np
from spatial_motion import solve_spatial, fit_stroke


def joint(kind, a, b, p, axis=None, **extra):
    row = dict(type=kind, parent=a, child=b, position=p, **extra)
    if axis is not None:
        row["axis"] = axis
    return row


def skew_slider():
    return dict(
        bodies=["rotor", "link", "slide"],
        joints=[
            joint("revolute", "G", "rotor", [0, 0, 0], [0, 0, 1]),
            joint("spherical", "rotor", "link", [12, 0, 0]),
            joint("spherical", "link", "slide", [60, 6, 80]),
            joint("prismatic", "G", "slide", [60, 6, 80], [3, 0, 4]),
        ],
        drive=dict(joint=0, travel=360),
        output=dict(body="slide", point=[60, 6, 80], axis=[3, 0, 4]),
    )


class SpatialTests(unittest.TestCase):
    def test_out_of_plane_slider(self):
        result = solve_spatial(skew_slider(), closed=True)
        self.assertEqual(result["free_roll"], ["link"])
        self.assertFalse(result["native_verified"])
        # Independent line / sphere intersection, no shared pose solver code.
        u = np.array([0.6, 0, 0.8])
        start = np.array([60.0, 6.0, 80.0])
        length2 = 48**2 + 6**2 + 80**2
        for f, s in zip(result["frames"], result["values_mm"]):
            t = math.radians(f["input"])
            delta = start - 12 * np.array([math.cos(t), math.sin(t), 0])
            expected = -(u @ delta) + math.sqrt(
                (u @ delta) ** 2 + length2 - delta @ delta
            )
            self.assertAlmostEqual(s, expected, places=6)
            np.testing.assert_allclose(f["point_mm"], start + expected * u, atol=1e-6)
            for transform in f["transforms"].values():
                R = np.array(transform)[:3, :3]
                self.assertAlmostEqual(np.linalg.det(R), 1.0, places=7)
                np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-8)
        self.assertGreater(np.ptp([f["point_mm"][2] for f in result["frames"]]), 10)

    def test_cardan(self):
        angle = math.radians(32)
        c, s = math.cos(angle), math.sin(angle)
        obj = dict(
            bodies=["a", "b"],
            joints=[
                joint("revolute", "G", "a", [0, 0, 0], [0, 0, 1]),
                joint("revolute", "G", "b", [0, 0, 0], [s, 0, c]),
                joint(
                    "universal", "a", "b", [0, 0, 0], [1, 0, 0], child_axis=[0, 1, 0]
                ),
            ],
            drive=dict(joint=0, travel=-360),
            output=dict(body="b", point=[0, 10, 0], axis=[0, 0, 1]),
        )
        trial = solve_spatial(obj, 48, closed=True)
        for f in trial["frames"]:
            a = math.radians(f["input"])
            b = math.atan2(math.sin(a), c * math.cos(a))
            self.assertAlmostEqual(f["point_mm"][2], 10 * s * math.sin(b), places=6)
        obj["joints"][2]["child_axis"] = [1, 0, 0]
        with self.assertRaisesRegex(ValueError, "perpendicular"):
            solve_spatial(obj)

    def test_fit_one_dimension(self):
        obj = skew_slider()
        original = deepcopy(obj)
        r = fit_stroke(obj, 1, [1, 0, 0], [-5, 6], 16, steps=24, closed=True)
        self.assertLess(abs(r["motion"]["stroke_mm"] - 16), 0.001)
        dense = solve_spatial(r["design"], 720, closed=True)
        self.assertLess(abs(dense["stroke_mm"] - 16), 0.001)
        self.assertEqual(original, obj)
        self.assertNotEqual(r["design"]["joints"][1], obj["joints"][1])
        self.assertEqual(r["design"]["joints"][2:], obj["joints"][2:])
        with self.assertRaisesRegex(ValueError, "bracketed"):
            fit_stroke(obj, 1, [1, 0, 0], [-1, 1], 100, steps=12)

    def test_unresolved_dof_and_roll(self):
        obj = skew_slider()
        obj["output"]["body"] = "link"
        obj["output"]["point"] = [42, 3, 12]
        with self.assertRaisesRegex(ValueError, "off-axis"):
            solve_spatial(obj)
        for k in ("spherical", "planar", "cylindrical"):
            obj = skew_slider()
            obj["joints"][-1]["type"] = k
            if k == "spherical":
                del obj["joints"][-1]["axis"]
                obj["joints"][-1]["position"] = [70, 2, 81]
            with self.assertRaisesRegex(ValueError, "free motions"):
                solve_spatial(obj)

    def test_prismatic_drive_and_redundant_contacts(self):
        obj = dict(
            bodies=["rail"],
            joints=[
                joint("prismatic", "G", "rail", [1, 2, 3], [1, 0, 1]),
                joint("planar", "G", "rail", [4, 5, 6], [0, 1, 0]),
                joint("cylindrical", "G", "rail", [1, 2, 3], [1, 0, 1]),
            ],
            drive=dict(joint=0, travel=-24),
            output=dict(body="rail", point=[1, 2, 3], axis=[1, 0, 1]),
        )
        self.assertAlmostEqual(solve_spatial(obj, 6)["values_mm"][-1], -24)
        with self.assertRaisesRegex(ValueError, "return"):
            solve_spatial(obj, 6, closed=True)
        obj["joints"][1]["axis"] = [1, 0, 0]
        with self.assertRaisesRegex(ValueError, "cannot close"):
            solve_spatial(obj, 6)
