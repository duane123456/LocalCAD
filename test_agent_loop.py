import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from agent_loop import LocalCADOrchestrator
from schemas import validate_design_payload


def example(free=True):
    return dict(
        plates=[
            ["bed", 0, 3, 4, 4],
            ["driver", 1, 4, 4, 4],
            ["link", 2, 2, 3, 3],
            ["slide", 1, 4, 5, 5],
        ],
        joints=[
            ["pin", "bed", "driver", "driver", 0, 0, 3, 0.25],
            ["pin", "driver", "link", "link", 10, 0, 3, 0.25],
            ["pin", "link", "slide", "slide", 35, 0, 3, 0.25],
            ["slider", "bed", "slide", "X", -20, 0, 0.3, 2],
        ],
        free_guides=["slide"] if free else [],
        full_turns=[],
    )


def proof():
    return dict(
        pose_checks=61,
        sweep_samples=181,
        dynamics=[
            dict(steps_per_turn=n, passed=True, output={"slide": {"stroke": 20.0}})
            for n in (1440, 2880)
        ],
    )


class AgentTest(unittest.TestCase):
    def test_structured_repair(self):
        def response(x):
            return BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(x)}}]}).encode())

        with tempfile.TemporaryDirectory() as d, patch("urllib.request.OpenerDirector.open") as api:
            api.side_effect = [response(example(False)), response(example())]
            r = LocalCADOrchestrator(worker_url="").run_brief("20 mm stroke", Path(d), 20, 1, True)
            self.assertEqual(r["status"], "screened")
            req = json.loads(api.call_args.args[0].data)
            self.assertEqual(req["response_format"]["type"], "json_schema")
            self.assertEqual(
                [m["role"] for m in req["messages"]], ["system", "user", "assistant", "user"]
            )
            critique = json.loads(req["messages"][-1]["content"])
            self.assertEqual(critique["stage"], "clearance")
            self.assertIn("driver", critique["errors"][0])
            log = [json.loads(line) for line in (Path(d) / "trajectory.jsonl").read_text().splitlines()]
            self.assertEqual([r["tier1_passed"] for r in log], [False, True])
            self.assertIsNone(log[1]["tier2_passed"])
            self.assertIn("adaptive", log[0]["diagnostics"]["measurements"])

    def test_schema(self):
        self.assertTrue(validate_design_payload(dict(example(), free_guides=None, full_turns=None))[0])
        for field, index, k, value in (
            ("plates", 0, 1, 1),
            ("plates", 1, 1, True),
            ("joints", 0, 1, "link"),
            ("joints", 0, 5, float("nan")),
            ("joints", 3, 3, "Z"),
        ):
            obj = example()
            obj[field][index][k] = value
            self.assertFalse(validate_design_payload(obj)[0])

    def test_limit_and_wrong_stroke(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(
                LocalCADOrchestrator, "generate", return_value=(json.dumps(example()), "stop")
            ) as gen,
        ):
            r = LocalCADOrchestrator().run_brief("travel", Path(d), 35, 0, True)
            self.assertEqual(gen.call_count, 1)
            self.assertEqual(r["status"], "rejected")
            self.assertIn("35", str(r["diagnostics"]))
            with self.assertRaises(FileExistsError):
                LocalCADOrchestrator().run_brief("travel", Path(d), 35, 0, True)


class SynthesisTests(unittest.TestCase):
    def test_graph_fixes_coincident_pivots(self):
        from linkage_solver import dimension_linkage
        from planar_tool import screen_candidate

        for axis in ("X", "Y"):
            intent = dict(
                base="floor",
                driver="lever",
                pivots=[
                    dict(parent=a, child=b, x=0, y=0)
                    for a, b in (("floor", "lever"), ("lever", "bar"), ("bar", "runner"))
                ],
                guides=[dict(body="runner", axis=axis)],
            )
            design = dimension_linkage(intent, 24)
            self.assertEqual(
                [r[1:3] for r in design["joints"][:3]],
                [[p["parent"], p["child"]] for p in intent["pivots"]],
            )
            self.assertEqual(screen_candidate(design, 24)[0], "funcad_evidence")
            self.assertEqual(intent["pivots"][1]["x"], 0)

    def test_wrong_topology_fails(self):
        from linkage_solver import dimension_linkage

        with self.assertRaises(ValueError):
            dimension_linkage(dict(base="A", driver="B", pivots=[], guides=[]), 24)
