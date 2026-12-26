"""Sequential Thinh queue (Role F - lighter): F04_MK_UNet, F05_UGA_UNet, F06_Hyperbolic_UNet."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from .team_toan_queue import queue_lock

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("F04_MK_UNet", "F05_UGA_UNet", "F06_Hyperbolic_UNet")


def run_queue(root=ROOT, execute=subprocess.run):
    folder = root / "runs/g18_team/F/thinh_queue"
    folder.mkdir(parents=True, exist_ok=True)
    status = {
        "pid": os.getpid(),
        "role": "F",
        "suite": "fair-sota-2025-2026",
        "state": "RUNNING",
        "test_locked": True,
        "tasks": {code: {"state": "WAITING"} for code in TASKS},
    }

    def save():
        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
        tmp = folder / "status.tmp"
        tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
        tmp.replace(folder / "status.json")

    def invoke(*args):
        execute([sys.executable, "-X", "utf8", "-B", "-u", *args], cwd=root, check=True)

    def envelope(code):
        upload = root / "runs/team_platform/upload/F"
        return any(
            z.with_suffix(".zip.sha256").is_file()
            for z in upload.glob(f"{code}_*_RESULT.zip")
        )

    with queue_lock(folder / "queue.lock"):
        save()
        for code in TASKS:
            item = status["tasks"][code]
            item["state"] = "RUNNING"
            save()
            print(f"=== Thinh (F): {code} ===", flush=True)
            try:
                receipt = root / f"runs/team_platform/comparators/{code}/{code}/handoff.json"
                if code == "F06_Hyperbolic_UNet" and not receipt.is_file():
                    if (importlib.util.find_spec("hypll") is None
                            or importlib.util.find_spec("kornia") is None):
                        invoke("-m", "pip", "install", "-r", "team-hyperbolic-requirements.txt")
                invoke("-m", "src.plantseg.team_fair_sota", code, "--role", "F")
                if not envelope(code):
                    raise RuntimeError(f"Missing {code} result package")
                item["state"] = "COMPLETED"
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                item.update(state="BLOCKED", reason=str(exc))
                print(f"BLOCKED {code}: {exc}", flush=True)
            save()
        status["state"] = (
            "COMPLETED"
            if all(t["state"] == "COMPLETED" for t in status["tasks"].values())
            else "BLOCKED"
        )
        save()
        return 0 if status["state"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(run_queue())
