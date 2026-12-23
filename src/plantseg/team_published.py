"""Member-only runner for the three pending published models."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

from . import g17_missing as deferred, g17_supplement as published, g17_training as fit
from . import g18_team as team
from . import team_platform as platform
from . import team_packages as packages
from .g17_protocol import G4, ROOT, immutable_json
from .g7_crps import require

VENDORS = {
    "S06": "https://github.com/nemanjajoe/FocalTransNet.git",
    "S04": "https://github.com/swastishreya/Hyperbolic-U-Net.git",
    "S03": "https://github.com/XuTeng-Stone/UGA-UNet.git",
}
MEDSAM = G4.saved_json(ROOT / "team/medsam.json")
FOCAL_RESUME_ZIP_SHA = "d7154249fa4d51634ff1a7a0d05f5e513180ba313288a5ffcc36c6939a4cf1d4"
FOCAL_RESUME_FILES = {
    "last.pt",
    "best_val_dice.pt",
    "best_gap_constrained.pt",
    "config.json",
    "training.csv",
    "resume_manifest.json",
}


def resolve_focal_origin(root=ROOT):
    incoming = root / "incoming"
    direct = incoming / "FocalTransNet_RESUME"
    if (direct / "resume_manifest.json").is_file():
        return direct
    nested = direct / "FocalTransNet_RESUME"
    if (nested / "resume_manifest.json").is_file():
        return nested
    archive = incoming / "FocalTransNet_RESUME.zip"
    if archive.is_file():
        sidecar = archive.with_suffix(".zip.sha256")
        if sidecar.is_file():
            require(
                sidecar.read_text(encoding="ascii").split() == [FOCAL_RESUME_ZIP_SHA, archive.name],
                "FocalTransNet_RESUME.zip.sha256 mismatch",
            )
        require(G4.digest(archive) == FOCAL_RESUME_ZIP_SHA, "FocalTransNet_RESUME.zip SHA-256 mismatch")
        with ZipFile(archive) as zf:
            names = zf.namelist()
            require(names and len(names) == len(set(names)), "Empty or duplicate entries in FocalTransNet_RESUME.zip")
            expected_prefix = "FocalTransNet_RESUME/"
            for entry in names:
                require(
                    entry.startswith(expected_prefix)
                    and entry[len(expected_prefix):] in FOCAL_RESUME_FILES,
                    f"Unsafe or unexpected entry in FocalTransNet_RESUME.zip: {entry}",
                )
            require(expected_prefix + "resume_manifest.json" in names, "Missing resume_manifest.json in zip")
            with tempfile.TemporaryDirectory(dir=incoming) as temp:
                stage = Path(temp) / "FocalTransNet_RESUME"
                stage.mkdir()
                for entry in names:
                    rel = entry[len(expected_prefix):]
                    with zf.open(entry) as src, (stage / rel).open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                if not (direct / "resume_manifest.json").is_file():
                    if not direct.exists():
                        stage.rename(direct)
                    elif not any(direct.iterdir()):
                        direct.rmdir()
                        stage.rename(direct)
                    else:
                        for entry in names:
                            rel = entry[len(expected_prefix):]
                            target = direct / rel
                            if not target.exists():
                                (stage / rel).replace(target)
        return direct
    raise ValueError(
        "Missing verified FocalTransNet_RESUME handoff "
        "(place FocalTransNet_RESUME.zip or extracted folder under incoming/)"
    )


def curl_bin():
    return "curl.exe" if os.name == "nt" else "curl"


def fetch(code):
    cfg = published.config(code)
    path = published.VENDOR / cfg["vendor"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", VENDORS[code], str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", cfg["commit"]], check=True)
    published.audit_repo(cfg)
    if code == "S03":
        folder = published.VENDOR / "MedSAM"
        folder.mkdir(exist_ok=True)
        store = "https://huggingface.co/" + MEDSAM["repo"] + "/resolve/" + MEDSAM["revision"] + "/"
        for name, expected in MEDSAM["files"].items():
            target = folder / name
            if not target.exists():
                part = target.with_suffix(target.suffix + ".part")
                if not part.exists() or G4.digest(part) != expected:
                    subprocess.run([curl_bin(), "--fail", "--location", "--retry", "3", "--continue-at", "-",
                                    "--output", str(part), store + name], check=True)
                require(G4.digest(part) == expected, f"MedSAM hash differs: {name}")
                part.rename(target)
            require(G4.digest(target) == expected, f"MedSAM hash differs: {name}")
        immutable_json(folder / "provenance.json", {k: v for k, v in MEDSAM.items() if k != "files"})


def focal_resume(folder, run, cfg):
    import torch
    proof = G4.saved_json(folder / "resume_manifest.json")
    expected = set(proof["files"])
    require(expected <= {"last.pt", "best_val_dice.pt", "best_gap_constrained.pt", "config.json", "training.csv"}
            and {"last.pt", "best_val_dice.pt", "config.json"} <= expected, "Wrong FocalTransNet resume files")
    for name, digest in proof["files"].items():
        require(G4.digest(folder / name) == digest, f"Resume source SHA differs: {name}")
    run.mkdir(parents=True, exist_ok=True)
    marker = run / "initial_resume.json"
    if not marker.exists():
        for name, digest in proof["files"].items():
            target = run / name
            if not target.exists():
                import shutil
                G4.atomic(target, lambda tmp: shutil.copyfile(folder / name, tmp))
            require(G4.digest(target) == digest, "Partial transfer differs from resume manifest")
        immutable_json(marker, proof)
    require(G4.saved_json(marker) == proof, "Different origin checkpoint was already imported")
    state = torch.load(run / "last.pt", weights_only=True, map_location="cpu", mmap=True)
    require(state["identity"]["config"] == cfg and state["epoch"] == len(state["history"]) >= proof["epoch"],
            "Invalid FocalTransNet resume identity or epoch")
    require(all(state[k] for k in ("model", "optimizer", "scheduler", "scaler")) and state["epoch_seed_rule"],
            "Missing optimizer, scheduler, AMP or epoch RNG policy")
    return state["identity"]


def run(code, role):
    lock, dev, _, monitor, profiles = team.checked_inputs()
    for key, expected in lock["environment"].items():
        require(team.environment()[key] == expected, f"Software mismatch: {key}")
    require(team.torch.cuda.is_available(), "CUDA required")
    job = platform.OUT / "comparators" / code
    report = ROOT / "reports/team_published" / code
    for path in (job, report):
        path.mkdir(parents=True, exist_ok=True)
    team.initialize_runtime()
    with G4.process_lock(job / "worker.lock"), team.g9.baseline.gpu_locks():
        try:
            output = job / code
            if (output / "handoff.json").is_file():
                platform.verify_published(output, code, dev)
                target = packages.pack(output, platform.OUT / "upload" / role)
                print("READY_TO_UPLOAD", target, target.with_suffix(".zip.sha256"), flush=True)
                return
            fetch(code)
            G4.save_json(job / "hardware_and_environment.json", {
                **platform.hardware(gpu=True), "precision": published.config(code)["amp"]})
            with patch.object(G4, "profiles", lambda rows: {r["key"]: profiles[r["key"]] for r in rows}):
                if code == "S06":
                    focal(job, dev, monitor)
                else:
                    smoke_file = report / "smokes.json"
                    existing = G4.saved_json(smoke_file, {})
                    if existing.get(code, {}).get("state") == "BLOCKED":
                        import time
                        stamp = time.time_ns()
                        immutable_json(report / f"blocked_smoke_{stamp}.json", existing)
                        G4.save_json(smoke_file, {k: v for k, v in existing.items() if k != code})
                        queue_file = report / "queue.json"
                        if queue_file.is_file():
                            q = G4.saved_json(queue_file, {})
                            if code not in q.get("selected", []):
                                immutable_json(report / f"blocked_queue_{stamp}.json", q)
                                queue_file.unlink()
                    source_vendor = published.VENDOR / "UGA-UNet"
                    sys.path.insert(0, str(source_vendor))
                    try:
                        with (patch.multiple(deferred, JOB=job, REPORT=report, CACHE=job / "uncertainty"),
                              patch.object(deferred, "WEIGHTS", published.VENDOR / "MedSAM"),
                              patch.object(deferred, "VENDOR", source_vendor),
                              patch.object(deferred, "inventory", lambda **_: (dev, team.RAW))):
                            deferred.run((code,))
                    finally:
                        sys.path.remove(str(source_vendor))
                    require((job / code / "checkpoint_comparison.json").is_file(),
                            "Published model preflight blocked. See reports/team_published.")
            summary = G4.saved_json(output / "checkpoint_comparison.json")
            team.bundle_receipt(job, code, summary)
            # Keep ownership in a sidecar so the original training receipt stays immutable.
            G4.save_json(output / "hardware_and_environment.json", {
                **G4.saved_json(job / "hardware_and_environment.json"), "assigned_role": role})
            target = packages.pack(output, platform.OUT / "upload" / role)
            print("READY_TO_UPLOAD", target, target.with_suffix(".zip.sha256"), flush=True)
            G4.heartbeat(job, "COMPLETED", "verified_validation", model=code, test_locked=True)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            G4.heartbeat(job, "BLOCKED", "member_preflight_or_runtime", model=code,
                         reason=str(exc), test_locked=True)
            raise


def focal(job, dev, monitor):
    cfg = published.config("S06")
    origin = resolve_focal_origin(ROOT)
    previous = focal_resume(origin, job / "S06", cfg)
    check = published.smoke(cfg, dev, team.RAW)
    require(check["state"] == "PASS" and check["parameters"] == previous["initialization"]["parameters"],
            "Receiver smoke or parameter count differs")
    fit.clear_cuda()
    saved_engine = G4.run_training

    def migrate_identity(config, rows, archive, path):
        current = G4.identity(config)
        require({k: v for k, v in current.items() if k != "gpu"} ==
                {k: v for k, v in previous.items() if k != "gpu"}, "FocalTransNet scientific identity differs")
        # Checkpoint keeps its origin identity. Receiver hardware is logged separately.
        with patch.object(G4, "identity", lambda _: previous):
            return saved_engine(config, rows, archive, path)

    contexts = published.g11.gpu_ready()
    source_hashes = {p.name: G4.digest(p) for p in (Path(published.__file__), Path(fit.__file__), Path(G4.__file__))}
    with (patch.multiple(fit, RUN=job, setup_emcad=published.setup),
          patch.object(G4, "run_training", migrate_identity)):
        fit.fit_segmenter(cfg, dev, team.RAW, None, None, monitor, previous["initialization"], source_hashes, contexts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("code", choices=VENDORS)
    parser.add_argument("--role", choices=("P", "F"))
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    if args.fetch_only:
        fetch(args.code)
    elif args.role is None:
        parser.error("--role is required for published training")
    else:
        run(args.code, args.role)
