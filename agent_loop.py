"""Local structured inference, in-process mechanical screen and isolated verification."""

import argparse
import hashlib
import ipaddress
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from feedback import repair_feedback, worker_feedback
from fit_limits import check_fits, windows
from planar_tool import description, screen_candidate
from schemas import design_schema, normalized

SYSTEM = (
    "Plan a planar mechanical assembly in millimetres, angles in degrees, right-handed "
    "coordinates with positive rotation about +Z. Reply with one complete JSON object. "
    "Use unique IDs, one connected input, and a guided output. A pin owner must be one "
    "of its endpoints. The first joint is the base pin. Only the base has level zero. "
    "Use full_turns for zero-based indices of additional grounded rotary pins. "
    "The requested stroke is high minus low and must include zero. " + description
)


def prompt_messages(brief, stroke=None, *, topology=False):
    system = SYSTEM
    if topology:
        from linkage_solver import TOPOLOGY_PROMPT

        system = TOPOLOGY_PROMPT
    spec = {"brief": brief}
    if stroke is not None:
        spec["required_stroke_mm"] = stroke
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(spec, ensure_ascii=False, separators=(",", ":"))},
    ]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _reject_constant(value):
    raise ValueError("Non-finite number")


def json_text(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def valid_stroke(stroke):
    return stroke is None or (type(stroke) in (int, float) and 0 < stroke <= 10000)


def valid_motion(proof, stroke=None):
    """Check both pre-existing planar_run resolutions, not just a zero exit status."""
    try:
        if "interpose" in proof and proof["interpose"].get("clear") is not True:
            return False
        trials = proof["dynamics"]
        if (
            proof["pose_checks"] != 61
            or proof["sweep_samples"] != 181
            or [t["steps_per_turn"] for t in trials] != [1440, 2880]
        ):
            return False
        outputs = set(trials[0]["output"])
        if not outputs or (stroke is not None and len(outputs) != 1):
            return False
        for t in trials:
            if t["passed"] is not True or set(t["output"]) != outputs:
                return False
        for k in outputs:
            a, b = [t["output"][k]["stroke"] for t in trials]
            if not (0 < a < math.inf and 0 < b < math.inf and abs(a - b) < 0.005):
                return False
            if stroke is not None and max(abs(a - stroke), abs(b - stroke)) >= 0.05:
                return False
        return True
    except (KeyError, ValueError, IndexError, TypeError, AttributeError):
        return False


def run_local(design, folder, stroke=None):
    """folder already exists. planar_run itself owns creation of the native subdirectory."""
    path = folder / "design.json"
    dest = folder / "native"
    if not path.exists():
        path.write_text(json_text(design), encoding="utf8")
    if json.loads(path.read_bytes()) != design or dest.exists():
        raise ValueError("Fresh job directory required")
    args = [
        os.getenv("LOCALCAD_CHECK_PYTHON", sys.executable),
        "-X",
        "utf8",
        str(Path(__file__).with_name("planar_run.py")),
        str(path),
        str(dest),
    ]
    if stroke is not None:
        args.extend(["--stroke", str(stroke)])
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=480,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return 1, repair_feedback("infrastructure", ["CAD worker unavailable or timed out"])
    message = result.stderr.decode("utf8", errors="replace")
    if result.returncode:
        if any(e in message for e in ("ModuleNotFoundError:", "FileNotFoundError:", "TimeoutExpired:")):
            return result.returncode, repair_feedback(
                "infrastructure", ["Check CAD and physics dependencies"]
            )
        return result.returncode, worker_feedback(dest, message)
    receipt = dest / "verified-motion.json"
    if not (
        receipt.is_file()
        and (dest / "result.step").is_file()
        and valid_motion(json.loads(receipt.read_bytes()), stroke)
    ):
        return 1, repair_feedback("infrastructure", ["Missing or invalid native evidence"])
    return 0, {}


class LocalCADOrchestrator:
    def __init__(self, base_url=None, model=None, api_key=None, worker_url=None, *, topology=False):
        self.topology = topology
        url = (base_url or os.getenv("LOCALCAD_LLM_BASE_URL", "http://127.0.0")).rstrip("/")
        if url == "http://127.0.0":
            url = "http://127.0.0.1:8080/v1"
        parts = urllib.parse.urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or parts.username
            or parts.query
            or parts.fragment
            or not parts.hostname
            or (parts.hostname != "localhost" and not ipaddress.ip_address(parts.hostname).is_loopback)
        ):
            raise ValueError("Use a local loopback inference endpoint")
        self.url = url + ("" if parts.path.endswith("/v1") else "/v1") + "/chat/completions"
        self.model = model or os.getenv("LOCALCAD_LLM_MODEL", "qwen-cad-lora")
        self.key = api_key or os.getenv("LOCALCAD_LLM_API_KEY", "local")
        self.worker_url = os.getenv("LOCALCAD_WORKER_URL") if worker_url is None else worker_url

    def generate(self, messages, *, schema=None, temperature=0):
        if schema is None:
            schema = design_schema()
        if self.topology:
            from linkage_solver import TOPOLOGY_SCHEMA

            schema = TOPOLOGY_SCHEMA
        body = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=2048,
            chat_template_kwargs={"enable_thinking": False},
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "design", "strict": True, "schema": schema},
            },
        )
        req = urllib.request.Request(
            self.url,
            json_text(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(req, timeout=180) as response:
            choice = json.loads(response.read(2_000_000))["choices"][0]
        return choice["message"]["content"], choice.get("finish_reason", "stop")

    def verify(self, design, folder, stroke):
        if self.worker_url:
            from cad_worker_client import SolidCraftWorkerClient

            job = SolidCraftWorkerClient(self.worker_url).submit_and_wait(
                design, stroke, timeout=540, download_dir=folder / "native"
            )
            return job.status == "succeeded", job.diagnostics
        code, info = run_local(design, folder, stroke)
        return code == 0, info

    def run_brief(
        self,
        brief: str,
        out_dir: Path,
        stroke: float | None = None,
        max_retries: int = 4,
        skip_solidcraft: bool = False,
        fit_profile: dict | None = None,
    ):
        if (
            not isinstance(brief, str)
            or not brief.strip()
            or not valid_stroke(stroke)
            or type(max_retries) is not int
            or max_retries < 0
        ):
            raise ValueError("Check brief, requested stroke and retry limit")
        if fit_profile is not None:
            bounds = windows(fit_profile)
        root = Path(out_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        messages = prompt_messages(brief, stroke, topology=self.topology)
        if self.topology:
            from linkage_solver import dimension_linkage

            if stroke is None:
                raise ValueError("Topology mode requires a stroke")
        if fit_profile is not None and not self.topology:
            for k, (lo, hi, _) in bounds.items():
                label = "pin radial" if k == "pin" else "slider per-side"
                messages[0]["content"] += f" Choose {label} gap from {lo} to {hi} mm."
        with (root / "trajectory.jsonl").open("x", encoding="utf8") as log:
            for idx in range(max_retries + 1):
                folder = Path(tempfile.mkdtemp(prefix=f"turn-{idx:02}-", dir=root))
                raw, finish = self.generate(messages)
                try:
                    candidate = json.loads(raw, parse_constant=_reject_constant)
                    json_text(candidate)
                except (ValueError, TypeError, RecursionError):
                    candidate = None
                proposal = candidate
                fit_error = None
                if self.topology and candidate is not None and finish == "stop":
                    try:
                        candidate = dimension_linkage(candidate, stroke, fit_profile=fit_profile)
                    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
                        fit_error = str(exc)
                        candidate = None
                if fit_error:
                    stage, diag = "invalid", repair_feedback("synthesis", [fit_error])
                elif finish != "stop":
                    stage, diag = "invalid", repair_feedback("schema", ["Incomplete generation"])
                else:
                    stage, diag = screen_candidate(candidate, stroke, brief)
                passed = stage == "funcad_evidence"
                fit = None
                if passed and fit_profile is not None:
                    fit = check_fits(candidate, fit_profile)
                    if not fit["passed"]:
                        passed = False
                        diag = repair_feedback("tolerance", fit["errors"], **diag["measurements"])
                row = dict(
                    attempt_idx=idx,
                    prompt=brief,
                    stroke=stroke,
                    raw_json=raw,
                    proposal_mode="topology" if self.topology else "plates",
                    proposal=proposal,
                    initial_messages=messages[:2],
                    candidate=candidate,
                    stage=stage,
                    tier1_passed=passed,
                    tier1_errors=diag["errors"],
                    tier2_passed=None,
                    verified_motion_path=None,
                    status="rejected",
                )
                if fit_profile is not None:
                    row.update(fit_profile=fit_profile, fit_report=fit)
                if passed:
                    design = normalized(candidate)
                    (folder / "design.json").write_text(json_text(design), encoding="utf8")
                    if skip_solidcraft:
                        row["status"] = "screened"
                    else:
                        try:
                            verified, diag = self.verify(design, folder, stroke)
                        except (OSError, ValueError, TimeoutError, RuntimeError):
                            verified, diag = (
                                False,
                                repair_feedback(
                                    "infrastructure", ["Worker unavailable or invalid response"]
                                ),
                            )
                        row["tier2_passed"] = verified
                        if verified:
                            proof = folder / "native" / "verified-motion.json"
                            row.update(
                                status="verified",
                                stage="tier2_verified_motion",
                                verified_motion_path=proof.relative_to(root).as_posix(),
                                receipt_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),
                            )
                if diag.get("stage") == "infrastructure":
                    row["status"] = "worker_error"
                row["diagnostics"] = diag
                log.write(json_text(row) + "\n")
                log.flush()
                if row["status"] != "rejected":
                    break
                messages.extend(
                    [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": json_text(diag)},
                    ]
                )
        return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("brief")
    cli.add_argument("out_dir", type=Path)
    cli.add_argument("--stroke", type=float)
    cli.add_argument("--max-retries", type=int, default=4)
    cli.add_argument("--skip-solidcraft", action="store_true")
    cli.add_argument("--topology", action="store_true", help="Free pivot layout, only stroke locked")
    cli.add_argument("--fit-profile", type=Path, help="Bilateral tolerance limits in mm (JSON)")
    args = vars(cli.parse_args())
    path = args["fit_profile"]
    if path is not None:
        args["fit_profile"] = json.loads(path.read_bytes())
        windows(args["fit_profile"])
    row = LocalCADOrchestrator(topology=args.pop("topology")).run_brief(**args)
    print(json_text({k: row[k] for k in ("attempt_idx", "status", "stage", "diagnostics")}))
    return 0 if row["status"] in ("verified", "screened") else 1


if __name__ == "__main__":
    sys.exit(main())
