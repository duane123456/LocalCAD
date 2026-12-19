import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from joint_audit import audit_failures, row_diagnostics
from joint_planner import run_joint_brief, evaluate


class AuditTests(unittest.TestCase):
    def test_rows_match_actual_solver_rejection(self):
        obj = dict(
            bodies=[["u", "rotor"], ["v", "bar"]],
            drive=["u", "R", 90],
            output=["v", "Y"],
            joints=[
                ["pin", "G", "u", 0, 0],
                ["slide", "G", "v", "Y"],
                ["gearrack", "u", "v", 0, 0, 25, "+X"],
            ],
        )
        with self.assertRaisesRegex(ValueError, "Duplicate fixed pivot"):
            evaluate(obj, dict(rack_mm=40))
        issues = row_diagnostics(obj, {}, "")
        self.assertEqual([r["joint_rows"] for r in issues], [[2, 0], [2, 1]])
        self.assertEqual(issues[0]["code"], "duplicate_support")
        obj["joints"] = obj["joints"][2:]
        self.assertAlmostEqual(
            evaluate(obj, dict(rack_mm=40), steps=12)["metrics"]["travel_mm"], 40
        )
        self.assertNotIn("duplicate_support", str(row_diagnostics(obj, {}, "unknown")))

    def test_no_trust_in_review_or_retry(self):
        obj = dict(
            bodies=[["x", "a"], ["y", "b"]],
            drive=["x", "R", 30],
            output=["y", "R"],
            joints=[
                ["pin", "G", "x", 0, 0],
                ["pin", "G", "y", 90, 0],
                ["speeds", "x", "y", 2],
                ["speeds", "x", "y", 4],
            ],
        )
        client = Mock(topology=False)
        client.generate.return_value = json.dumps(obj), "stop"
        with TemporaryDirectory() as temp:
            root = Path(temp) / "one"
            run_joint_brief(client, "Transmission", {"reductions": [2, 4]}, root)
            self.assertEqual(client.generate.call_count, 2)
            journal = root / "joint_attempts.jsonl"
            before = journal.read_bytes()
            self.assertEqual(
                json.loads(before.splitlines()[0])["diagnostics"][0]["joint_rows"],
                [2, 3],
            )
            review = Mock()
            item = dict(
                case_id="case1",
                attempt=2,
                joint_rows=[99],
                hypothesis="Untrusted",
                interface_change="Proposed",
                test="Control",
            )

            def audit():
                review.generate.return_value = json.dumps(dict(findings=[item])), "stop"
                return audit_failures(review, [root, root], root / "audit.json")

            self.assertEqual(audit()["unreviewed"], ["case1"])
            self.assertEqual(audit()["findings"], [])
            self.assertEqual(review.generate.call_count, 1)
            item["joint_rows"] = [2, 3]
            review.generate.return_value = json.dumps(dict(findings=[item])), "stop"
            report = audit_failures(review, [root], root / "second.json")
            self.assertTrue(report["findings"][0]["needs_review"])
            self.assertEqual(report["findings"][0]["source_rows"], obj["joints"][2:])
            self.assertEqual(before, journal.read_bytes())
            self.assertFalse((root / "motion.json").exists())

    def test_success_never_queries_reviewer(self):
        client = Mock()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "joint_attempts.jsonl").write_text(
                json.dumps(dict(stage="sampled_kinematics"))
            )
            self.assertIsNone(audit_failures(client, [root], root / "audit.json"))
            client.generate.assert_not_called()

    def test_collinear_is_an_observation(self):
        obj = dict(
            bodies=[["r", "rotor"], ["l", "link"], ["s", "rocker"]],
            drive=["r", "R", 25],
            output=["s", "R"],
            joints=[
                ["pin", "G", "r", 0, 0],
                ["pin", "r", "l", 12, 0],
                ["pin", "l", "s", 47, 0],
                ["pin", "G", "s", 60, 0],
            ],
        )
        with self.assertRaisesRegex(ValueError, "singular") as ex:
            evaluate(obj, {})
        self.assertEqual(
            row_diagnostics(obj, {}, str(ex.exception))[0]["code"], "aligned_pivots"
        )
        self.assertEqual(
            row_diagnostics(obj, {}, "unrelated")[0]["code"], "solver_rejection"
        )
