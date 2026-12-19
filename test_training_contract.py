import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from agent_loop import LocalCADOrchestrator
from dataset_builder import build_dataset
from linkage_solver import TOPOLOGY_PROMPT, dimension_linkage
from test_agent_loop import example
from test_dataset_builder import make_verified
from transmission_solver import tooth_pairs


def sketch():
    return dict(
        base="base",
        driver="drive",
        guides=[dict(body="slide", axis="X")],
        pivots=[
            dict(parent=a, child=b, x=0, y=0)
            for a, b in (("base", "drive"), ("drive", "link"), ("link", "slide"))
        ],
    )


class ProposalTests(unittest.TestCase):
    def test_topology_training_after_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = sketch()
            bad["driver"] = "absent"
            good = sketch()
            agent = LocalCADOrchestrator(topology=True)

            def verify(design, folder, stroke):
                make_verified(folder, "native", design)
                return True, {}

            with (
                patch.object(
                    agent,
                    "generate",
                    side_effect=[(json.dumps(x), "stop") for x in (bad, good)],
                ),
                patch.object(agent, "verify", side_effect=verify),
            ):
                result = agent.run_brief("Slide", root, 20, 1)
            self.assertEqual(result["status"], "verified")
            self.assertEqual(result["proposal"], good)
            self.assertIn("plates", result["candidate"])
            self.assertEqual(result["initial_messages"][0]["content"], TOPOLOGY_PROMPT)
            stats = build_dataset(root, root / "data")
            self.assertEqual(stats["dpo_pairs"], 1)
            pair = json.loads((root / "data/dpo_pairs.jsonl").read_bytes())
            self.assertEqual(pair["chosen"], good)
            self.assertEqual(pair["rejected"], bad)
            self.assertEqual(pair["messages"], result["initial_messages"])
            record = json.loads((root / "data/sft_verified.jsonl").read_bytes())
            self.assertEqual(record["answer"], good)
            self.assertEqual(record["messages"], pair["messages"])

    def test_old_graph_runs_replay_and_reject_unrelated_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent = sketch()
            design = dimension_linkage(intent, 20)
            row = dict(
                prompt="Slide",
                stroke=20,
                raw_json=json.dumps(intent),
                candidate=design,
                verified_motion_path=make_verified(root, "good", design),
            )
            other = sketch()
            other["guides"][0]["axis"] = "Y"
            misplaced = dict(row, raw_json=json.dumps(other))
            bad_plate = dict(prompt="Slide", stroke=20, candidate=example(False))
            (root / "trajectory.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in (bad_plate, misplaced, row))
            )
            stats = build_dataset(root, root / "data")
            self.assertEqual(stats["skipped"], 1)
            self.assertEqual(stats["dpo_pairs"], 0)
            record = json.loads((root / "data/sft_verified.jsonl").read_bytes())
            self.assertEqual(record["answer"], intent)
            self.assertEqual(record["messages"][0]["content"], TOPOLOGY_PROMPT)


class RatioTests(unittest.TestCase):
    def test_repeating_floats(self):
        for kinds, ratio in (
            (["belt"], 1 / 3),
            (["gear"], -1 / 3),
            (["gear", "gear"], 1 / 12),
        ):
            pairs = tooth_pairs(kinds, ratio)
            exact = Fraction(1, 3 if len(kinds) == 1 else 12)
            actual = Fraction(1)
            for pair in pairs:
                actual *= Fraction(pair["driver_teeth"], pair["driven_teeth"])
            self.assertEqual(actual, exact)
            self.assertEqual(pairs, tooth_pairs(kinds, exact if ratio > 0 else -exact))

    def test_nearby_ratios_and_wrong_directions_do_not_round_in(self):
        for ratio in (
            0.33333,
            1 / 3 + 1e-12,
            "0.3333333333333333",
            -1 / 3,
            float("inf"),
            "1/0",
        ):
            with self.assertRaises(ValueError):
                tooth_pairs(["belt"], ratio)
