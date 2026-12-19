import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset_builder import build_dataset, canonical, compute_cad_reward, split_for
from test_agent_loop import example, proof


def make_verified(root, name, obj):
    d = root / name
    d.mkdir()
    (d / "design.json").write_text(json.dumps(obj))
    (d / "result.step").write_text("synthetic")
    (d / "verified-motion.json").write_text(json.dumps(proof()))
    return name + "/verified-motion.json"


class DatasetTests(unittest.TestCase):
    def test_rewards(self):
        loose = example()
        loose["joints"][1][2] = "missing"
        results = [
            compute_cad_reward("20 mm stroke", x).reward
            for x in ("invalid", loose, example(False), example())
        ]
        with patch("dataset_builder.run_local", return_value=(0, {})):
            results.append(compute_cad_reward("20 mm stroke", example(), True).reward)
        self.assertEqual(results, sorted(set(results)))
        self.assertEqual(results[:2], [-1.0, -0.6])
        self.assertEqual(results[-2:], [0.4, 1.0])
        self.assertLess(compute_cad_reward("stroke 30 mm", example()).reward, 0)
        with patch("dataset_builder.run_local", return_value=(1, {"stage": "infrastructure"})):
            with self.assertRaises(RuntimeError):
                compute_cad_reward("test", example(), True)

    def test_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slim = example()
            bulky = example()
            bulky["plates"][0][3] = 30
            bigger = example()
            bigger["plates"][0][3] = 40
            rows = []

            def add(obj, path=None, brief="travel 20 mm"):
                rows.append(dict(prompt=brief, raw_json=json.dumps(obj), verified_motion_path=path))

            add({"plates": []})
            add(example(False))
            add(slim, make_verified(root, "one", slim))
            add(slim, "one/verified-motion.json")
            add(bulky, make_verified(root, "two", bulky))
            add(bigger, "one/verified-motion.json")
            other = next(
                f"other {i}" for i in range(99) if split_for(f"other {i}") != split_for("travel 20 mm")
            )
            add(bigger, make_verified(root, "three", bigger), other)
            (root / "trajectory.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            stats = build_dataset([root, root], root / "data")
            self.assertEqual(stats["sft_verified"], 3)
            self.assertEqual(stats["skipped"], 1)
            pairs = [json.loads(x) for x in (root / "data/dpo_pairs.jsonl").read_text().splitlines()]
            self.assertEqual(
                {r["metadata"]["reason"] for r in pairs}, {"smaller_verified_assembly", "repair"}
            )
            self.assertTrue(all("diagnostics" not in r["chosen"] for r in pairs))
            sft = [json.loads(x) for x in (root / "data/sft_verified.jsonl").read_text().splitlines()]
            groups = {r["brief_hash"]: r["split"] for r in sft}
            self.assertEqual(set(groups.values()), {"train", "eval"})
            for r in pairs:
                self.assertEqual(r["split"], groups[r["metadata"]["brief_hash"]])
            self.assertTrue(
                all(
                    r["chosen"] == slim
                    for r in pairs
                    if r["metadata"]["reason"] == "smaller_verified_assembly"
                )
            )

    def test_history_and_rounding(self):
        self.assertEqual(canonical({"z": 2.000001, "a": 0}), canonical({"a": 0.0, "z": 2}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_verified(root, "prior", example())
            (root / "job.json").write_text(json.dumps({"brief": "travel 20 mm"}))
            self.assertEqual(build_dataset(root, root / "out")["sft_verified"], 1)
