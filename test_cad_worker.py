import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from agent_loop import LocalCADOrchestrator
from cad_worker_client import SolidCraftWorkerClient
from cad_worker_server import WorkerServer
from feedback import repair_feedback
from test_agent_loop import example, proof


def fake_runner(design, folder, stroke):
    if stroke != 20:
        return 2, repair_feedback("motion", ["slide missed stroke"])
    d = folder / "native"
    d.mkdir()
    (d / "verified-motion.json").write_text(json.dumps(proof()))
    (d / "result.step").write_bytes(b"synthetic STEP placeholder")
    return 0, {}


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        server = WorkerServer(("127.0.0.1", 0), self.root, "test-token", fake_runner)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"
        self.api = SolidCraftWorkerClient(self.url, "test-token")

    def test_remote(self):
        self.assertIn("solidcraft_cli", self.api.health_check())
        with self.assertRaises(HTTPError) as fail:
            SolidCraftWorkerClient(self.url, "wrong").health_check()
        self.assertEqual(fail.exception.code, 401)
        d = self.root / "downloads"
        result = self.api.submit_and_wait(example(), 20, 0.01, 5, d)
        self.assertEqual(result.verified_motion, proof())
        self.assertEqual(json.loads((d / "verified-motion.json").read_bytes()), proof())
        self.assertTrue((d / "result.step").is_file())
        self.assertTrue((self.root / result.job_id / "design.json").is_file())
        second = self.api.submit_and_wait(example(), 25, 0.01, 5)
        self.assertNotEqual(second.job_id, result.job_id)
        self.assertEqual(second.exit_code, 2)
        self.assertEqual(second.diagnostics["stage"], "motion")
        for path in ("../design.json", "%2E%2E%2Fdesign.json", "design.json", "..%5Cdesign.json"):
            with self.assertRaises(HTTPError):
                self.api._json("/jobs/" + result.job_id + "/artifacts/" + path, time.monotonic() + 2)

    def test_sync_conflict_and_paths(self):
        def post(job):
            return self.api._json(
                "/jobs/planar?sync=true",
                time.monotonic() + 3,
                dict(job_id=job, stroke=20, design=example()),
            )

        self.assertEqual(post("test")["status"], "succeeded")
        for job in ("test", "../outside", "..", "a/b", "nul", "C:invalid"):
            with self.assertRaises(HTTPError) as fail:
                post(job)
            self.assertIn(fail.exception.code, (400, 409))

    def test_orchestrator(self):
        with (
            patch.dict("os.environ", LOCALCAD_WORKER_TOKEN="test-token", LOCALCAD_WORKER_URL=self.url),
            patch.object(
                LocalCADOrchestrator, "generate", return_value=(json.dumps(example()), "stop")
            ),
        ):
            row = LocalCADOrchestrator().run_brief("guided linkage", self.root / "run", 20, 0)
        self.assertEqual(row["status"], "verified")
        self.assertTrue((self.root / "run" / row["verified_motion_path"]).is_file())
