"""Local asynchronous SolidCraft dispatcher. Defaults to one native job at a time."""

import hashlib
import hmac
import ipaddress
import json
import os
import platform
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from agent_loop import json_text, run_local, valid_motion, valid_stroke
from feedback import repair_feedback
from schemas import normalized, validate_design_payload

JOB = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
ALLOWED = ("result.step", "verified-motion.json")


def usable_id(key):
    return bool(
        isinstance(key, str)
        and JOB.fullmatch(key)
        and not re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM\d|LPT\d)", key)
    )


def health():
    from engine import exe

    def available(name):
        value = os.getenv(name)
        return bool(value and (Path(value).is_file() or shutil.which(value)))

    return dict(
        python=platform.python_version(),
        cad_python=available("LOCALCAD_CAD_PYTHON"),
        chrono_python=available("LOCALCAD_CHRONO_PYTHON"),
        solidcraft_cli=exe.is_file(),
        solidcraft=exe.with_name("solidcraft.exe").is_file(),
    )


def allowed_file(root, key, name):
    if not usable_id(key) or name not in ALLOWED:
        return None
    directory = root / key / "native"
    path = directory / name
    if (
        not path.is_file()
        or path.is_symlink()
        or path.resolve() != path
        or directory.resolve() != directory
    ):
        return None
    return path


class WorkerServer(ThreadingHTTPServer):
    def __init__(self, address=None, workspaces=None, token=None, runner=None):
        address = address or (
            os.getenv("LOCALCAD_WORKER_HOST", "127.0.0.1"),
            int(os.getenv("LOCALCAD_WORKER_PORT", "8765")),
        )
        self.token = os.getenv("LOCALCAD_WORKER_TOKEN", "") if token is None else token
        if (
            not self.token
            and address[0] != "localhost"
            and not ipaddress.ip_address(address[0]).is_loopback
        ):
            raise ValueError("Configure a bearer token for non-loopback binding")
        self.root = Path(workspaces or os.getenv("LOCALCAD_WORKER_WORKSPACES", "workspaces")).resolve()
        self.root.mkdir(exist_ok=True, parents=True)
        self.runner = runner or run_local
        self.jobs = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        super().__init__(address, Handler)

    def server_close(self):
        super().server_close()
        self.pool.shutdown(wait=True)

    def execute(self, key, design, stroke):
        folder = self.root / key
        with self.lock:
            self.jobs[key]["status"] = "running"
        try:
            code, diag = self.runner(design, folder, stroke)
            result = dict(exit_code=code, diagnostics=diag, status="failed", artifacts=[])
            if code == 0:
                artifacts = []
                for name in ALLOWED:
                    path = allowed_file(self.root, key, name)
                    if not path or not path.stat().st_size:
                        raise ValueError("Artifact missing")
                    with path.open("rb") as f:
                        artifacts.append(
                            dict(
                                filename=name,
                                size=path.stat().st_size,
                                sha256=hashlib.file_digest(f, "sha256").hexdigest(),
                            )
                        )
                proof = json.loads(path.read_bytes())
                if not valid_motion(proof, stroke):
                    raise ValueError("Invalid dynamics")
                result.update(status="succeeded", verified_motion=proof, artifacts=artifacts)
                json_text(result)
        except Exception:
            result = dict(
                exit_code=1,
                status="failed",
                artifacts=[],
                diagnostics=repair_feedback("infrastructure", ["Worker error or invalid evidence"]),
            )
        with self.lock:
            self.jobs[key].update(result)
            return dict(self.jobs[key])


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, *_):
        pass

    def reply(self, code, body):
        data = json_text(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        key = self.server.token
        if key and not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), ("Bearer " + key).encode()
        ):
            self.reply(401, {"error": "Unauthorized"})
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        path = urlsplit(self.path).path
        if path == "/health":
            return self.reply(200, health())
        parts = path.split("/")
        if len(parts) not in (3, 5) or parts[:2] != ["", "jobs"] or not usable_id(parts[2]):
            return self.reply(404, {"error": "Unknown resource"})
        server = self.server
        key = parts[2]
        with server.lock:
            job = dict(server.jobs.get(key, {}))
        if not job:
            return self.reply(404, {"error": "Unknown job"})
        if len(parts) == 3:
            return self.reply(200, job)
        if parts[3] == "artifacts" and job["status"] == "succeeded":
            item = allowed_file(server.root, key, parts[4])
            if item:
                with item.open("rb") as f:
                    self.send_response(200)
                    self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
                    self.send_header(
                        "Content-Type", "application/json" if item.suffix == ".json" else "model/step"
                    )
                    self.end_headers()
                    shutil.copyfileobj(f, self.wfile, 65536)
                return
        return self.reply(404, {"error": "Artifact unavailable"})

    def do_POST(self):
        if not self.authorized():
            return
        target = urlsplit(self.path)
        if target.path != "/jobs/planar":
            return self.reply(404, {"error": "Unknown endpoint"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 262144 or self.headers.get("Transfer-Encoding"):
                raise ValueError
            obj = json.loads(self.rfile.read(size))
            key = obj.get("job_id", uuid.uuid4().hex)
            stroke = obj.get("stroke")
            if not usable_id(key) or not valid_stroke(stroke):
                raise ValueError
            ok, errors = validate_design_payload(obj["design"])
            if not ok:
                return self.reply(400, {"errors": errors})
            design = normalized(obj["design"])
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            return self.reply(400, {"error": "Invalid job"})
        server = self.server
        folder = server.root / key
        try:
            folder.mkdir(exist_ok=False)
            (folder / "design.json").write_text(json_text(design), encoding="utf8")
        except FileExistsError:
            return self.reply(409, {"error": "Job already exists"})
        except OSError:
            return self.reply(500, {"error": "Workspace unavailable"})
        with server.lock:
            server.jobs[key] = dict(
                job_id=key, status="queued", exit_code=None, diagnostics={}, artifacts=[]
            )
        future = server.pool.submit(server.execute, key, design, stroke)
        if parse_qs(target.query).get("sync") == ["true"]:
            return self.reply(200, future.result())
        self.reply(202, dict(job_id=key, status="running"))


if __name__ == "__main__":
    with WorkerServer() as service:
        try:
            service.serve_forever()
        except KeyboardInterrupt:
            pass
