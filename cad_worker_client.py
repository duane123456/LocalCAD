"""Standard-library client for the optional Windows verification worker."""

import hashlib
import json
import math
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib import parse, request

from agent_loop import NoRedirect, json_text, valid_motion


@dataclass
class WorkerResult:
    job_id: str
    status: str
    exit_code: int
    diagnostics: dict
    artifacts: list
    verified_motion: dict | None = None


class SolidCraftWorkerClient:
    def __init__(self, base_url=None, token=None):
        self.url = (base_url or os.getenv("LOCALCAD_WORKER_URL", "http://127.0.0.1:8765")).rstrip("/")
        parts = parse.urlsplit(self.url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Invalid worker URL")
        self.token = os.getenv("LOCALCAD_WORKER_TOKEN", "") if token is None else token
        self.opener = request.build_opener(request.ProxyHandler({}), NoRedirect())

    def _open(self, path, deadline, payload=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Worker wait expired. The submitted job may still be running.")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        data = None if payload is None else json_text(payload).encode()
        return self.opener.open(request.Request(self.url + path, data, headers), timeout=remaining)

    def _json(self, *args):
        with self._open(*args) as response:
            return json.loads(response.read(2_000_000))

    def health_check(self) -> dict:
        return self._json("/health", time.monotonic() + 10)

    def submit_and_wait(
        self,
        design: dict,
        stroke: float | None = None,
        poll_interval: float = 1.0,
        timeout: float = 180.0,
        download_dir: Path | None = None,
    ) -> WorkerResult:
        if not (0 < timeout < math.inf and 0 <= poll_interval < math.inf):
            raise ValueError("Invalid wait settings")
        end = time.monotonic() + timeout
        key = uuid.uuid4().hex
        record = self._json("/jobs/planar", end, dict(design=design, stroke=stroke, job_id=key))
        route = "/jobs/" + key
        while record.get("status") in ("queued", "running"):
            if record.get("job_id") != key:
                raise ValueError("Unexpected job ID")
            time.sleep(min(poll_interval, max(0.0, end - time.monotonic())))
            record = self._json(route, end)
        if record.get("job_id") != key or record["status"] not in ("succeeded", "failed"):
            raise ValueError("Invalid final job state")
        job = WorkerResult(
            key,
            record["status"],
            record["exit_code"],
            record["diagnostics"],
            record["artifacts"],
            record.get("verified_motion"),
        )
        if job.status == "failed":
            return job
        allowed = {"result.step", "verified-motion.json"}
        if (
            job.exit_code
            or not valid_motion(job.verified_motion, stroke)
            or len(job.artifacts) != 2
            or {a["filename"] for a in job.artifacts} != allowed
        ):
            raise ValueError("Invalid verifier response")
        if download_dir is not None:
            folder = Path(download_dir)
            folder.mkdir(parents=True, exist_ok=True)
            for item in job.artifacts:
                name = item["filename"]
                target = folder / name
                tmp = folder / (key + "-" + name + ".part")
                digest = hashlib.sha256()
                if target.exists():
                    raise FileExistsError(target)
                with self._open(route + "/artifacts/" + name, end) as stream, tmp.open("xb") as f:
                    while chunk := stream.read(65536):
                        if time.monotonic() > end or f.tell() + len(chunk) > item["size"]:
                            raise TimeoutError("Artifact timed out or exceeds manifest")
                        digest.update(chunk)
                        f.write(chunk)
                if tmp.stat().st_size != item["size"] or digest.hexdigest() != item["sha256"]:
                    raise ValueError("Artifact checksum mismatch")
                if (
                    name == "verified-motion.json"
                    and json.loads(tmp.read_bytes()) != job.verified_motion
                ):
                    raise ValueError("Mismatched motion receipt")
                os.link(tmp, target)
                tmp.unlink()
            if not (folder / "design.json").exists():
                (folder / "design.json").write_text(json_text(design), encoding="utf8")
        return job
