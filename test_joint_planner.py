import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from joint_planner import compile_proposal, evaluate, joint_schema, run_joint_brief


def data(rows, drive=90, out="R"):
    return dict(
        bodies=[["p", "input"], ["q", "output"]],
        joints=rows,
        drive=["p", "R", drive],
        output=["q", out],
    )


class PlannerTests(unittest.TestCase):
    def test_sized_modes(self):
        proposal = data(
            [["pin", "G", "p", 0, 0], ["pin", "G", "q", 90, 0], ["speeds", "p", "q", 2]]
        )
        report = evaluate(proposal, dict(reductions=[1.5, 4]), steps=12)
        self.assertEqual(len(report["traces"]), 2)
        self.assertAlmostEqual(report["metrics"]["reductions"][0], 1.5)
        self.assertAlmostEqual(report["metrics"]["reductions"][1], 4)
        self.assertEqual(proposal["joints"][-1][0], "speeds")
        self.assertFalse(report["native_verified"])

    def test_rack(self):
        proposal = data([["gearrack", "p", "q", 0, 10, 24, "+X"]], 180, "Y")
        r = evaluate(proposal, dict(input_deg=180, rack_mm=50), steps=18)
        self.assertAlmostEqual(r["metrics"]["travel_mm"], 50)
        with self.assertRaisesRegex(ValueError, "input rotation"):
            evaluate(proposal, dict(input_deg=90, rack_mm=50))

    def test_pattern(self):
        proposal = data(
            [
                ["pin", "G", "p", 0, 0],
                ["pin", "G", "q", 30, 0],
                ["slot", "q", "p", 20, 0, 90],
                ["tip", "q", 5, 0],
                ["pattern", "q", 4],
            ]
        )
        d = compile_proposal(proposal, {})
        self.assertEqual(len(d["bodies"]), 5)
        self.assertEqual(d["joints"][5][1:3], ["q_1", "p"])
        self.assertAlmostEqual(d["joints"][5][4], 20)
        self.assertEqual(d["joints"][5][5], 180)

    def test_no_false_lock_claim(self):
        obj = data(
            [
                ["rocker", "G", "p", 0, 0, 0, 210],
                ["slide", "G", "q", "X"],
                ["slot", "p", "q", 15, 0, 90],
                ["tip", "q", 0, 0],
            ],
            210,
            "X",
        )
        report = evaluate(obj, dict(reversal_mm=12), steps=42)
        self.assertFalse(report["metrics"]["locking_verified"])
        with self.assertRaisesRegex(ValueError, "reverse"):
            obj["drive"][2] = 120
            evaluate(obj, dict(reversal_mm=12), steps=24)

    def test_checked_targets_and_repeat_stop(self):
        client = Mock(topology=False)
        obj = data([["pin", "G", "p", 0, 0]], 0)
        client.generate.return_value = (json.dumps(obj), "stop")
        self.assertEqual(
            joint_schema({"input_deg": 180})["properties"]["drive"]["prefixItems"][2][
                "enum"
            ],
            [180, -180],
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run"
            with self.assertRaises(ValueError):
                run_joint_brief(client, "Synthetic", {"unknown": 1}, path)
            client.generate.assert_not_called()
            result = run_joint_brief(client, "Synthetic", {"input_deg": 180}, path)
            self.assertEqual(client.generate.call_count, 2)
            self.assertIn("Repeated", result["error"])
            self.assertFalse((path / "motion.json").exists())

    def test_no_free_floating_cluster(self):
        with self.assertRaisesRegex(ValueError, "no constraint path"):
            evaluate(data([["pin", "p", "q", 20, 0]]), {})

    def test_generic_examples_and_modules(self):
        from joint_planner import worked_examples

        for _, design in worked_examples():
            self.assertGreater(evaluate(design, {}, steps=18)["traces"][0]["travel"], 0)
        obj = data(
            [["pin", "G", "p", 0, 0], ["pin", "G", "q", 72, 0], ["speeds", "p", "q", 2]]
        )
        report = evaluate(obj, dict(reductions=[2, 3]), steps=16)
        self.assertTrue(report["metrics"]["shared_module"])
        self.assertEqual(report["metrics"]["modules_mm"], [2.0, 2.0])

    def test_sweep_and_scale(self):
        obj = data(
            [
                ["pin", "G", "p", 0, 0],
                ["pin", "G", "q", 30, 0],
                ["slot", "q", "p", 10, 0, 0],
                ["tip", "q", 5, 0],
                ["pattern", "q", 3],
            ],
            60,
        )
        obj["bodies"][1][1] = "blade"
        target = dict(opening=dict(count=3, min_mm=10, max_mm=30))
        report = evaluate(obj, target, steps=48)
        self.assertEqual(obj["drive"][2], 60)
        self.assertLess(report["compiled"]["drive"][2], 60)
        self.assertAlmostEqual(report["metrics"]["tip_diameters_mm"][1], 30, delta=0.01)
        self.assertFalse(report["metrics"]["clear_aperture_verified"])
        with self.assertRaises(ValueError):
            evaluate(obj, dict(target, input_deg=60), steps=48)
