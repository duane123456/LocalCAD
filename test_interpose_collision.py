import math
import unittest

import numpy as np

from layout_check import rotating_bounds
from motion_trace import adaptive_sweep, planar_rotation


class InterposeTests(unittest.TestCase):
    def obstacle(self, extra):
        theta = math.radians(1)
        x, y = (100 + extra) * math.cos(theta), (100 + extra) * math.sin(theta)
        return {"rotor": [0, -0.1, 0, 100, 0.1, 3], "stop": [x, y, 1, 0.02, 2]}

    def check(self, extra):
        return rotating_bounds(self.obstacle(extra), {"rotor"}, [0, 0], [0, 2])

    def test_thin_obstacle(self):
        shape = self.obstacle(-0.03)
        for t in (0, 2):
            p = planar_rotation(-t) @ [*shape["stop"][:2], 0, 1]
            self.assertGreater(abs(p[1]), 0.1 + 0.02)
        r = self.check(-0.03)
        self.assertFalse(r["clear"])
        error = r["violations"][0]
        self.assertEqual(error["pair"], ["rotor", "stop"])
        self.assertAlmostEqual(error["angle_deg"], 1.0)
        self.assertGreater(error["penetration_mm"], 0)

    def test_genuine_near_miss(self):
        r = self.check(0.03)
        self.assertTrue(r["clear"], r)
        self.assertGreater(r["subdivision_evals"], 0)
        self.assertGreater(r["min_clearance_mm"], 0)
        self.assertLess(r["min_clearance_mm"], 0.2)

    def test_wide(self):
        r = self.check(10)
        self.assertTrue(r["clear"])
        self.assertEqual(r["subdivision_evals"], 0)

    def test_unresolved_is_not_a_pass(self):
        r = rotating_bounds(self.obstacle(-0.03), {"rotor"}, [0, 0], [0, 2], min_step_deg=2.0)
        self.assertFalse(r["clear"])
        self.assertEqual(r["violations"][0]["code"], "unresolved_bound")

    def test_non_affine_solver(self):
        def pose(t):
            tr = np.eye(4)
            tr[0, 3] = t * (2 - t)
            return dict(a=tr, b=np.eye(4))

        r = adaptive_sweep(
            {"a": [0, 0, 0, 0.3, 0.3, 1], "b": [1.1, 0, 0, 2, 0.3, 1]},
            pose,
            [0, 2],
            deviation=lambda k, a, b: (b - a) ** 2 / 4 if k == "a" else 0,
        )
        self.assertFalse(r["clear"])
