import math
import unittest
from joint_motion import graph, trace


def fixture(joints, drive=60, axis="R", ids="ab"):
    return graph(
        dict(
            bodies=[[k, "member"] for k in ids],
            joints=joints,
            drive=["a", "R", drive],
            output=["b", axis],
        )
    )


class JointTests(unittest.TestCase):
    def test_contact_signs(self):
        for side, axis, sign in [
            ("+X", "Y", 1),
            ("-X", "Y", -1),
            ("+Y", "X", -1),
            ("-Y", "X", 1),
        ]:
            g = fixture([["gearrack", "a", "b", 30, 20, 20, side]], -360, axis)
            result = trace(g, steps=36, pitch=9)
            self.assertAlmostEqual(result["values"][-1], -sign * 18 * math.pi)

    def test_fixed_and_switchable(self):
        fixed = fixture([["gears", "a", "b", 10, 10, 10, 70, 40, 80]])
        r = trace(fixed, steps=12)
        self.assertAlmostEqual(r["values"][-1], -30)
        self.assertEqual(r["meshes"][0]["module_mm"], 1)
        pins = [["pin", "G", "a", 10, 10], ["pin", "G", "b", 0, 70]]
        g = fixture(pins + [["ratios", "a", "b", [24, 36], [20, 40]]])
        for mode, target in ((1, -40), (2, -30)):
            self.assertAlmostEqual(trace(g, mode, 12)["values"][-1], target)
        with self.assertRaises(ValueError):
            trace(g)
        with self.assertRaises(ValueError):
            trace(g, 3)
        loose = fixture(
            pins
            + [
                ["pin", "G", "c", 40, 40],
                ["mesh", "a", "b", 24, 36, 1],
                ["mesh", "a", "c", 20, 40, 2],
            ],
            ids="abc",
        )
        with self.assertRaisesRegex(ValueError, "c.*R"):
            trace(loose, 1, 12)

    def test_slot_ends_and_relative_angle(self):
        rows = [
            ["rocker", "G", "a", 0, 0, -20, 60],
            ["slide", "G", "b", "X"],
            ["slot", "a", "b", 10, 0, 90, -6, 9],
        ]
        g = fixture(rows, 60, "X")
        result = trace(g, steps=20)
        self.assertAlmostEqual(result["slots"][0]["max_mm"], 5 * math.sqrt(3))
        self.assertAlmostEqual(result["values"][-1], -5)
        with self.assertRaisesRegex(ValueError, "rotation"):
            trace(fixture(rows, -25, "X"), steps=30)
        rows[-1][-1] = 8
        with self.assertRaisesRegex(ValueError, "runs out"):
            trace(fixture(rows, 60, "X"), steps=20)

    def test_redundant_but_consistent(self):
        rows = [
            ["pin", "G", "a", 0, 0],
            ["slide", "G", "b", "X"],
            ["slot", "a", "b", 10, 0, 90],
            ["slot", "a", "b", 10, 0, -90],
        ]
        self.assertEqual(
            trace(fixture(rows, 60, "X"), steps=12)["redundant_equations"], 1
        )
        rows[-1][3] = 12
        with self.assertRaisesRegex(ValueError, "cannot close"):
            trace(fixture(rows, 60, "X"), steps=12)

    def test_slot_on_rotating_member(self):
        g = fixture(
            [
                ["pin", "G", "a", 0, 0],
                ["slide", "G", "b", "Y"],
                ["slot", "b", "a", 10, 0, 0],
            ],
            30,
            "Y",
        )
        self.assertAlmostEqual(trace(g, steps=12)["values"][-1], 10 / math.sqrt(3))
