"""CPU checks, member jobs, verified packaging and centralized results."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from unittest.mock import patch

import psutil
from . import g18_team as team, g18_team_collect as collector
from . import team_packages as packages, team_registry
from .g17_protocol import G4, ROOT, put_csv
from .g7_crps import require

OUT = ROOT / "runs/team_platform"
MEMBERS = {"P": "Nguyễn Viết Trường Toàn", "F": "Võ Bạch Kim Thịnh"}


def hardware(gpu=False):
    result = team.environment()
    result.update(cpu=platform.processor(), logical_cpus=os.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                  free_bytes=shutil.disk_usage(ROOT).free, precision="float16", test_locked=True,
                  lock_sha=G4.digest(team.INPUTS / "study_lock.json"))
    command = ["git", "rev-parse", "HEAD"]
    result["commit"] = subprocess.check_output(command, cwd=ROOT, text=True).strip()
    if gpu:
        torch = team.torch
        props = torch.cuda.get_device_properties(0)
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                         text=True).strip().splitlines()
        result.update(gpu=props.name, vram_bytes=props.total_memory, driver_versions=driver,
                      tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                      tf32_cudnn=torch.backends.cudnn.allow_tf32,
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      cudnn_deterministic=torch.backends.cudnn.deterministic)
    return result


def pack_existing(role):
    for variant in team.VARIANTS:
        folder = team.RUNS / role / (role + "-" + variant)
        if (folder / "handoff.json").exists():
            target = packages.pack(folder, OUT / "upload" / role)
            print("READY_TO_UPLOAD", target, target.with_suffix(".zip.sha256"), flush=True)
    for code in sorted(packages.PUBLISHED):
        folder = OUT / "comparators" / code / code
        if (folder / "handoff.json").is_file():
            meta = G4.saved_json(folder / "hardware_and_environment.json", {})
            if meta.get("assigned_role") == role:
                target = packages.pack(folder, OUT / "upload" / role)
                print("READY_TO_UPLOAD", target, target.with_suffix(".zip.sha256"), flush=True)


def local_worker(role):
    proof = hardware(gpu=True)
    record = team.bundle_receipt
    def receipt(out, code, report):
        record(out, code, report)
        G4.save_json(out / code / "hardware_and_environment.json", proof)
        target = packages.pack(out / code, OUT / "upload" / role)
        print("READY_TO_UPLOAD", target, target.with_suffix(".zip.sha256"), flush=True)
    with patch.object(team, "bundle_receipt", receipt):
        team.run(role, "train")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("dry-run", "check", "worker", "pack", "status", "collect", "assemble", "registry"))
    parser.add_argument("--role", choices=MEMBERS, default="P")
    parser.add_argument("--expert-cache", type=Path, default=ROOT / "incoming/experts")
    args = parser.parse_args()
    if args.action in ("dry-run", "check"):
        for role in (MEMBERS if args.action == "dry-run" else (args.role,)):
            team.run(role, "check", check_assets=args.action == "check")
        print(json.dumps(hardware(), ensure_ascii=False, indent=2))
    elif args.action == "worker":
        local_worker(args.role)
    elif args.action == "pack":
        pack_existing(args.role)
    elif args.action == "status":
        for base in (*[team.RUNS / p for p in MEMBERS], OUT / "comparators", ROOT / "runs/team_cier_90"):
            for path in sorted(base.glob("**/status.json")):
                status = G4.saved_json(path)
                if status.get("state") == "RUNNING" and not psutil.pid_exists(int(status.get("pid", -1))):
                    status = {**status, "state": "INTERRUPTED", "last_saved_state": "RUNNING"}
                print(path.relative_to(ROOT), json.dumps(status, ensure_ascii=False))
        for path in sorted((OUT / "upload").glob("*/*.zip.sha256")):
            print("READY_TO_UPLOAD", path.with_suffix(""), path)
    elif args.action == "registry":
        print(json.dumps(team_registry.registry(), ensure_ascii=False, indent=2))
    else:
        lock, dev, heldout, monitor, _ = team.checked_inputs(check_assets=args.action == "assemble")
        incoming = ROOT / "incoming"
        with G4.process_lock(incoming / "collector.lock") if incoming.is_dir() else nullcontext():
            for package in sorted((incoming / "packages").glob("*_RESULT.zip")):
                packages.receive(package, incoming)
            accepted, missing = collector.receipts(incoming, lock, dev, heldout)
            published = []
            for code in sorted(packages.PUBLISHED):
                folder = incoming / code
                if (folder / "handoff.json").is_file():
                    published.extend(verify_published(folder, code, dev))
            if published:
                output = ROOT / "reports/team_published"
                output.mkdir(parents=True, exist_ok=True)
                put_csv(output / "received_validation.csv", published)
        print("Accepted:", ", ".join(accepted), "Missing:", ", ".join(missing), flush=True)
        if args.action == "assemble":
            require(not missing and team.torch.cuda.is_available(), "Assembly needs six verified handoffs and CUDA")
            team.initialize_runtime()
            job = ROOT / "runs/team_cier_90"
            job.mkdir(parents=True, exist_ok=True)
            with G4.process_lock(job / "assembly.lock"), team.g9.baseline.gpu_locks():
                team_registry.assemble(accepted, dev, heldout, monitor, args.expert_cache)


def verify_published(folder, code, dev):
    from . import g17_supplement as baseline, g17_missing as specialized, team_fair_sota as fair_sota
    receipt = G4.saved_json(folder / "handoff.json")
    require(receipt["model"] == code and receipt["test_locked"] and receipt["study"] == team.LOCK, "Wrong published receipt")
    if code in fair_sota.FAIR_CONFIGS:
        cfg = fair_sota.config_for(code)
    else:
        cfg = baseline.config(code)
        if code == "S03":
            cfg.update(anchor=specialized.ANCHOR, alpha_max=.1, anchor_warmup_fraction=.1, w_ce=1., w_dice=1.,
                       prompts=specialized.uga.PROMPTS, uncertainty_interpolation="bilinear")
    report = G4.saved_json(folder / "checkpoint_comparison.json")
    ident = report["identity"]
    require(ident["config"] == cfg and ident["benchmark"] == G4.EXPECTED_SHA and
            ident["split"] == G4.EXPECTED_SHA and
            ident["monitor"] == G4.digest(team.INPUTS / "train_monitor_ids.csv"), "Published configuration differs")
    names = set(receipt["files"])
    require(names <= packages.ALLOWED and {"history.csv", "config.json", "checkpoint_comparison.json"} <= names,
            "Unexpected published artifacts")
    for name, digest in receipt["files"].items():
        require(G4.digest(folder / name) == digest, f"Published file hash differs: {name}")
    raw = G4.rows(folder / "history.csv")
    require([int(r["epoch"]) for r in raw] == list(range(1, report["epochs"] + 1)), "Epoch coverage differs")
    history = [{k: float(r[k]) for k in ("validation_f1", "f1_gap", "loss_gap")} for r in raw]
    ordinary, eligible = G4.selected_epochs(history)
    expected = {"unrestricted": ordinary, **({"eligible": eligible} if eligible else {})}
    require({k: v["epoch"] for k, v in report["checkpoints"].items()} == expected, "Published checkpoint choice differs")
    ids = {r["key"] for r in dev if r["split"] == "val"}
    results = []
    for policy, checkpoint in report["checkpoints"].items():
        require(receipt["files"].get(checkpoint["file"]) == checkpoint["sha256"], "Published checkpoint hash differs")
        rows = G4.rows(folder / (policy + "_validation.csv"))
        require(len(rows) == 749 and {r["key"] for r in rows} == ids, "Published validation ID mismatch")
        r = checkpoint["history"]
        results.append(dict(model=cfg["name"], policy=policy, epoch=checkpoint["epoch"],
                            **checkpoint["metrics"]["macro"], loss_gap=r["loss_gap"], dice_gap=r["f1_gap"],
                            iou_gap=abs(r["train_monitor_iou"]-r["validation_iou"]),
                            elapsed_s=report["elapsed_training_s"], peak_mib=report["peak_mib"]))
    return results


if __name__ == "__main__":
    main()
