import unittest
from copy import deepcopy
from joint_preview import stock
from joint_planner import evaluate, worked_examples, search_free_layout, joint_schema


class MixedStockTests(unittest.TestCase):
    def test_decoder_separates_supports(self):
        variants = joint_schema()["properties"]["joints"]["items"]["anyOf"]
        kinds = {r["prefixItems"][0]["enum"][0] for r in variants}
        self.assertTrue({"rack", "select", "mesh"} <= kinds)
        self.assertFalse({"gears", "gearrack", "speeds"} & kinds)

    def test_independent_supports_and_multiple_modes(self):
        p = dict(
            bodies=[["u", "shaft"], ["v", "shaft"]],
            joints=[
                ["pin", "G", "u", 5, 5],
                ["pin", "G", "v", 77, 5],
                ["select", "u", "v"],
            ],
            drive=["u", "R", -90],
            output=["v", "R"],
        )
        targets = {"reductions": [2, 3]}
        r = evaluate(p, targets, steps=20)
        discs = [d for d in stock(r) if d["kind"] == "pitch_disc"]
        self.assertEqual(len(discs), 4)
        for m in (1, 2):
            self.assertAlmostEqual(
                sum(d["radius"] for d in discs if d["mode"] == m), 72
            )
        p["bodies"].append(["w", "unused"])
        p["joints"].append(["pin", "G", "w", 1, 7])
        with self.assertRaisesRegex(ValueError, "no moving connection"):
            evaluate(p, targets)

    def test_bar_contact_and_guide(self):
        p = dict(
            bodies=[["u", "shaft"], ["v", "slider"]],
            joints=[
                ["pin", "G", "u", 5, 5],
                ["slide", "G", "v", "X"],
                ["rack", "u", "v", 23, "-Y"],
            ],
            drive=["u", "R", 90],
            output=["v", "X"],
        )
        r = evaluate(p, {"rack_mm": 25}, steps=20)
        disc, bar = stock(r)[:2]
        self.assertAlmostEqual(
            disc["center"][1] - disc["radius"], bar["center"][1] + bar["size"][1] / 2
        )
        self.assertAlmostEqual(bar["size"][0], 41)
        self.assertFalse(r["native_verified"])
        p["joints"].pop(1)
        with self.assertRaisesRegex(ValueError, "guide"):
            evaluate(p, {"rack_mm": 25})

    def test_one_free_pin_and_frozen_connectivity(self):
        obj = dict(
            bodies=[["r", "arm"], ["l", "link"], ["s", "rocker"]],
            drive=["r", "R", 25],
            output=["s", "R"],
            joints=[
                ["pin", "G", "r", 0, 0],
                ["pin", "r", "l", 12, 0],
                ["pin", "l", "s", 47, 0],
                ["pin", "G", "s", 60, 0],
            ],
        )
        original = deepcopy(obj)
        with self.assertRaisesRegex(ValueError, "singular"):
            evaluate(obj, {})
        r = search_free_layout(obj, {}, steps=60)
        self.assertEqual(obj, original)
        self.assertEqual(len(r["traces"][0]["poses"]), 61)
        self.assertEqual(len(r["placement"]["changes"]), 1)
        self.assertEqual(
            [p[:3] for p in obj["joints"]], [p[:3] for p in r["compiled"]["joints"]]
        )
        self.assertEqual(r["compiled"]["drive"], obj["drive"])
        self.assertEqual(r["compiled"]["joints"][0], obj["joints"][0])
        self.assertEqual(r["compiled"]["joints"][-1], obj["joints"][-1])

    def test_slot_dimensions_come_from_solver(self):
        report = evaluate(worked_examples()[1][1], {})
        slot = report["traces"][0]["slots"][0]
        a, b = next(p for p in stock(report) if p["body"] == "Arm")["holes"][1]
        self.assertAlmostEqual(b[0] - a[0], slot["max_mm"] - slot["min_mm"])
        self.assertGreater(b[0] - a[0], 1)
        report["stage"] = "rejected"
        with self.assertRaises(ValueError):
            stock(report)
