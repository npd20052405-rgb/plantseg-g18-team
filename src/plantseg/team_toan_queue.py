"""Sequential Toan queue: run only the three pending published comparators (S06, S04, S03)."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("S06", "S04", "S03")


@contextmanager
def queue_lock(path):
    # OS lock is released if the process exits/crashes; no stale PID deletion.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_queue(root=ROOT, execute=subprocess.run):
    folder = root / "runs/g18_team/P/toan_queue"
    folder.mkdir(parents=True, exist_ok=True)
    status = {"pid": os.getpid(), "state": "RUNNING", "test_locked": True,
              "tasks": {code: {"state": "WAITING"} for code in TASKS}}

    def save():
        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
        tmp = folder / "status.tmp"
        tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
        tmp.replace(folder / "status.json")

    def invoke(*args):
        execute([sys.executable, "-X", "utf8", "-B", "-u", *args], cwd=root, check=True)

    def envelope(code):
        upload = root / "runs/team_platform/upload/P"
        return any(z.with_suffix(".zip.sha256").is_file()
                   for z in upload.glob(f"{code}_*_RESULT.zip"))

    with queue_lock(folder / "queue.lock"):
        save()
        for code in TASKS:
            item = status["tasks"][code]
            item["state"] = "RUNNING"
            save()
            print(f"=== Toan: {code} ===", flush=True)
            try:
                receipt = root / f"runs/team_platform/comparators/{code}/{code}/handoff.json"
                if code == "S06" and not receipt.is_file():
                    from .team_published import resolve_focal_origin
                    try:
                        resolve_focal_origin(root)
                    except ValueError as exc:
                        raise RuntimeError(
                            "Missing FocalTransNet_RESUME from Duy "
                            "(epoch 13; place FocalTransNet_RESUME.zip or extracted folder in incoming/; "
                            f"do not restart): {exc}"
                        ) from exc
                if code == "S04" and not receipt.is_file():
                    if (importlib.util.find_spec("hypll") is None
                            or importlib.util.find_spec("kornia") is None):
                        invoke("-m", "pip", "install", "-r", "team-hyperbolic-requirements.txt")
                invoke("-m", "src.plantseg.team_published", code, "--role", "P")
                if not envelope(code):
                    raise RuntimeError(f"Missing {code} result package")
                item["state"] = "COMPLETED"
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                # Independent jobs can proceed; the locked worker decides whether resume is safe.
                item.update(state="BLOCKED", reason=str(exc))
                print(f"BLOCKED {code}: {exc}", flush=True)
            save()
        status["state"] = ("COMPLETED" if all(t["state"] == "COMPLETED"
                           for t in status["tasks"].values()) else "BLOCKED")
        save()
        return 0 if status["state"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(run_queue())
