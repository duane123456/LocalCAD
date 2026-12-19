import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rotary_diagnostics import STAGES, diagnose, minimize_failing_case, run_suite


def example():
    return dict(
        stations=[
            dict(
                id=k,
                start=i * 8,
                end=(i + 1) * 8,
                bore=10.5,
                shaft=10,
                radial_gap=0.2,
                required_engagement_mm=4,
            )
            for i, k in enumerate("ABCDE")
        ],
        transfers=[
            dict(a="A", b="B", expected=-0.5, actual=-0.5),
            dict(a="B", b="C", expected=-0.25, actual=-0.25),
        ],
    )


class RotaryDiagnosticsTest(unittest.TestCase):
    def test_attribution(self):
        self.assertTrue(diagnose(example())["passed"])
        for i in range(5):
            case = example()
            if i == 0:
                case["keys"] = [dict(station="absent")]
            elif i == 1:
                case["stations"][1]["start"] += 1
            elif i == 2:
                case["stations"][2]["engagement_mm"] = 2
            elif i == 3:
                case.update(capacity_nm=1, torque_nm=3)
            else:
                case["transfers"][1]["actual"] *= 2
            r = diagnose(case)
            self.assertEqual(r["stage"], STAGES[i])
            self.assertTrue(r["feedback"]["errors"])
            if i == 2:
                self.assertEqual(r["metrics"]["engagement_deficit_mm"], 2)

    def test_small_case(self):
        c = example()
        c["transfers"][1]["actual"] = 1
        original = deepcopy(c)
        result = minimize_failing_case(c)
        self.assertEqual(original, c)
        self.assertEqual(len(result["stations"]), 2)
        self.assertEqual(diagnose(result)["code"], "ratio")
        self.assertEqual(diagnose(result)["stage"], STAGES[-1])

    def test_serial(self):
        c = dict(
            probe=dict(stages=["gear"], samples=[dict(input_angle=12, ratios=[2], targets=[-6])]),
            stages=[["driver", "output_1", -1, -1, "deg"]],
        )
        self.assertTrue(diagnose(c)["passed"])
        c["stages"][0][2] = 1
        self.assertEqual(diagnose(c)["code"], "transfer")
        with tempfile.TemporaryDirectory() as d:
            r = run_suite([example(), c], d)
            self.assertEqual(r["metrics"]["error_deg"]["maximum"], 12)
            self.assertTrue((Path(d) / "probe_report.md").is_file())


class NativeResolverTest(unittest.TestCase):
    def test_gap_rows_do_not_count_as_stations(self):
        import test_rotary_fit

        fixture = test_rotary_fit.TestFit()
        fixture.setUp()
        fixture.p["chain"][1:2] = [["space", 1] for _ in range(20)]
        case = dict(proposal=fixture.p, stock=fixture.s)
        self.assertTrue(diagnose(case)["passed"])
        case["proposal"]["connection"][2] = 100
        self.assertEqual(diagnose(case)["code"], "engagement")


class TransferCompilerTests(unittest.TestCase):
    def test_solver(self):
        from transmission_solver import serial_transfer, tooth_pairs

        self.assertEqual(
            serial_transfer(["gear", "rack_pinion"])[-1], ["output_1", "output_2", -1, 1, "mm"]
        )
        a, b = tooth_pairs(["gear", "gear"], "1/6")
        self.assertEqual(
            6 * a["driver_teeth"] * b["driver_teeth"], a["driven_teeth"] * b["driven_teeth"]
        )
        with self.assertRaises(ValueError):
            tooth_pairs(["gear"], "1/2")
        with self.assertRaises(ValueError):
            serial_transfer(["rack_pinion", "gear"])
