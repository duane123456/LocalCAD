import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_loop import LocalCADOrchestrator
from dataset_builder import build_dataset
from fit_limits import check_fits, free_gaps, windows
from test_agent_loop import example


def profile():
    return json.loads(Path(__file__).with_name("example_fits.json").read_bytes())


class FitTest(unittest.TestCase):
    def test_size_vs_offset(self):
        data = example()
        data["joints"][1][7] = 0.36
        data["joints"][2][7] = 0.29
        r = check_fits(data, profile())
        self.assertEqual(len(r["errors"]), 3)
        self.assertIn("too tight", r["errors"][0])
        self.assertIn("too loose", r["errors"][1])
        self.assertEqual(r["joints"][2]["worst_min_mm"], 0.15)
        self.assertEqual(r["joints"][3]["worst_max_mm"], 0.53)
        self.assertEqual(data["joints"][0][7], 0.25)
        self.assertEqual(free_gaps(profile()), (0.32, 0.4))

    def test_bad_profile_stops_before_generation(self):
        for value in (float("nan"), -0.1, 0.5, True, None):
            p = profile()
            p["pin"]["offset_max"] = value
            with self.assertRaises(ValueError):
                windows(p)
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(LocalCADOrchestrator, "generate") as gen,
        ):
            with self.assertRaises(ValueError):
                LocalCADOrchestrator().run_brief(
                    "Return slide", Path(d), 20, fit_profile={}
                )
            gen.assert_not_called()

    def test_repair_blocks_native_and_unconditioned_training(self):
        data = example()
        for row in data["joints"][:-1]:
            row[7] = 0.32
        data["joints"][-1][6] = 0.4
        agent = LocalCADOrchestrator()
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(
                agent,
                "generate",
                side_effect=[
                    (json.dumps(example()), "stop"),
                    (json.dumps(data), "stop"),
                ],
            ) as gen,
            patch.object(agent, "verify", return_value=(False, {})) as native,
        ):
            root = Path(d)
            result = agent.run_brief("Slide", root, 20, 1, fit_profile=profile())
            self.assertEqual(gen.call_count, 2)
            self.assertEqual(native.call_count, 1)
            self.assertTrue(result["fit_report"]["passed"])
            first = json.loads((root / "trajectory.jsonl").read_text().splitlines()[0])
            self.assertFalse(first["tier1_passed"])
            self.assertEqual(first["diagnostics"]["stage"], "tolerance")
            self.assertEqual(build_dataset(root, root / "pairs")["skipped"], 2)

    def test_free_layout(self):
        intent = dict(
            base="b",
            driver="c",
            guides=[dict(body="s", axis="Y")],
            pivots=[
                dict(parent=a, child=b, x=0, y=0)
                for a, b in (("b", "c"), ("c", "l"), ("l", "s"))
            ],
        )
        agent = LocalCADOrchestrator(topology=True)
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(agent, "generate", return_value=(json.dumps(intent), "stop")),
        ):
            row = agent.run_brief(
                "Return slide", Path(d), 28, 0, True, fit_profile=profile()
            )
            self.assertEqual(row["status"], "screened")
            self.assertEqual(
                [v["nominal_mm"] for v in row["fit_report"]["joints"]],
                [0.32] * 3 + [0.4],
            )
