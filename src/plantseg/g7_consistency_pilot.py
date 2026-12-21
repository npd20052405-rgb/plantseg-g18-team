"""G7.2-B sequential Windows pilot using the G4 V3 checkpoint engine."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import random
import shutil
import time
import traceback
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from . import g7_consistency as learning, g7_consistency_report as reporting, g7_crps as reference
from .clean_v1 import load_pair
from .g4_data import MEAN, STD


ROOT, v3 = reference.ROOT, reference.v3
RUN = ROOT/"runs/g7_2_generalization"
REPORT = ROOT/"reports/g7_2_generalization"
SPEC = ROOT/"configs/g7_2b_pilot.json"
ORDER = ("P0", "P1")
CHECKPOINT = v3.checkpoint
RESTORE = v3.restore
EVALUATE = v3.evaluate
DATASET = v3.DevelopmentDataset
require, read, rows, digest = reference.require, reference.read, reference.rows, reference.digest


def configurations(base, batch=2):
    require(batch in (1, 2), "Physical batch must match the CUDA smoke")
    spec = read(SPEC)
    require(spec["order"] == list(ORDER) and spec["baseline"] == "B04"
            and spec["photometric_probability"] == 1., "Unexpected pilot protocol")
    common = {**base, "batch": batch, "accumulation": 8//batch, "pilot": spec,
              "pilot_config_sha256": digest(SPEC), "evaluation_weights": "ema",
              "sampling": "G4 sampler; three per-image SeedSequence streams, 42+epoch",
              "optimizer_attempts_per_full_epoch": math.ceil(4442/8)}
    return {name: {**common, "id": name, "name": "SegFormer-B2 "+name,
                   "consistency_enabled": name == "P1"} for name in ORDER}


def code_fingerprints():
    files = (Path(__file__), Path(learning.__file__), Path(reporting.__file__), SPEC,
             Path(reference.__file__), Path(reporting.groups.__code__.co_filename))
    return {path.name: digest(path) for path in files}


def inputs(check_archive=False):
    dev, archive = reference.inventory(check_archive=check_archive)
    a = read(REPORT/"analysis_status.json")
    monitor = ROOT/"runs/g4_baseline_v3/train_monitor_ids.csv"
    require(a["state"] == "COMPLETE" and a["test_locked"] and a["manifest_sha256"] == v3.EXPECTED_SHA
            and a["monitor_sha256"] == digest(monitor)
            and len(rows(monitor)) == 512 and a["epoch_rows"] == len(rows(REPORT/"epoch_history.csv"))
            and all((REPORT/name).is_file() for name in ("G7_2_GENERALIZATION_DIAGNOSIS.md", "G7_2_PILOT_PLAN.md")),
            "G7.2-A artifacts or frozen Train-Monitor verification failed")
    validation = {row["key"] for row in dev if row["split"] == "val"}
    return dev, archive, validation, a


def trial_model(base, config):
    # Pass id B04 to preserve the baseline's SegFormer architecture assertions and initialization.
    student, optimizer, scheduler, scaler = reference.BASE_SETUP(base)
    require(sum(p.numel() for p in student.parameters()) == 27347393, "B04 parameter count differs")
    return learning.PilotModel(student), optimizer, scheduler, scaler


def gallery(dev, archive):
    from zipfile import ZipFile
    train = {r["key"]: r for r in dev if r["split"] == "train"}
    profiles = sorted((r for r in rows(ROOT/"reports/g2_audit/mask_components_full.csv")
                       if r["key"] in train), key=lambda r: r["key"])
    groups = [[], [], [], []]
    for r in profiles:
        ratio = float(r["lesion_fraction"])
        groups[sum(ratio >= v for v in (.01, .05, .1))].append(r)
    rng = random.Random(42)
    samples = [r for area_bin in groups for r in rng.sample(area_bin, 4)]
    size = 240
    sheet = Image.new("RGB", (8*size, 8*(size+28)), "#ffffff")
    draw = ImageDraw.Draw(sheet)
    spec = read(SPEC)
    evidence = []
    with ZipFile(archive) as source:
        for i, sample in enumerate(samples):
            row = train[sample["key"]]
            reference.member_guard(row)
            rgb, mask = load_pair(source, row)
            strong, target, weak = learning.views(rgb, mask, 512, 43, i, spec, True)
            original = Image.fromarray(rgb)
            target_image = Image.fromarray((target*255).numpy()).convert("RGB")
            def render(view):
                pixels = ((view*STD+MEAN)*255).round().clamp(0,255).byte().permute(1,2,0).numpy()
                return Image.fromarray(pixels)
            tile_group = i // 8
            y = (i % 8)*(size+28)
            sheet_x = 4*size*tile_group
            label = f"{row['key'][6:47]} | area {100*float(sample['lesion_fraction']):.2f}%"
            draw.text((sheet_x+5, y+4), label, fill="black")
            for column, (name, tile) in enumerate(zip(("Original", "Weak", "Strong", "Aligned GT"),
                                                      (original, render(weak), render(strong), target_image))):
                x = sheet_x + column*size
                draw.text((x+5, y+16), name, fill="black")
                resample = Image.Resampling.NEAREST if column == 3 else Image.Resampling.BILINEAR
                sheet.paste(tile.resize((size,size),resample), (x, y+28))
            evidence.append({"id": row["key"], "area": float(sample["lesion_fraction"]),
                             "native_lesion_pixels": int(mask.sum()), "paired_lesion_pixels_512": int(target.sum()),
                             "weak_strong_geometry_verified": True})
    require(len(evidence) == 16 and all(row["paired_lesion_pixels_512"] > 0 for row in evidence),
            "A gallery case lost its lesion")
    path = REPORT/"G7_2B_Train_Views.png"
    v3.atomic(path, lambda p: sheet.save(p, format="PNG"))
    v3.atomic(REPORT/"G7_2B_Train_Views.csv", lambda p: reference.output_csv(p, evidence))
    return path


def smoke(base, config, dev, archive):
    v3.seed_all(42)
    torch.cuda.reset_peak_memory_stats()
    model, optimizer, scheduler, scaler = trial_model(base, config)
    initial = learning.tensor_fingerprint(model.student)
    require(initial == learning.tensor_fingerprint(model.ema), "EMA initialization mismatch")
    data = [r for r in dev if r["split"] == "train"][:8]
    dataset = learning.PilotTrain(archive, data, config["size"], config)
    stream, first = sha256(), []
    started = time.perf_counter()
    try:
        loss, updates = learning.optimize(model, optimizer, scaler, reference.loader(dataset, config["batch"], 43),
                                          config, stream_hash=stream,
                                          on_update=lambda step, seen, *_: first.append((step, seen)))
    finally:
        dataset.close()
    torch.cuda.synchronize()
    require(updates == 1 and first == [(config["accumulation"], 8)]
            and learning.tensor_fingerprint(model.student) != initial
            and learning.tensor_fingerprint(model.ema) != initial and not model.ema.training
            and all(p.grad is None and not p.requires_grad for p in model.ema.parameters()),
            "Smoke did not perform one true accumulated optimizer and EMA update")
    require((loss["consistency"] > 0) == config["consistency_enabled"]
            and abs(loss["loss"]-loss["supervised"]-loss["alpha"]*loss["consistency"]) < 1e-5,
            "Smoke consistency contribution mismatch")
    return dict(state="PASSED", branch=config["id"], gpu=torch.cuda.get_device_name(),
                input_size=config["size"], physical_batch=config["batch"], images=len(data),
                optimizer_updates=updates, microbatches=config["accumulation"],
                initial_student_sha256=initial, student_stream_sha256=stream.hexdigest(),
                peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                seconds=time.perf_counter()-started, loss=loss, test_locked=True)


def prerequisites():
    proof = read(RUN/"unit_tests.json")
    require(proof["state"] == "PASSED" and proof["code"] == code_fingerprints(), "Matching unit tests required")


def smoke_both(base, dev, archive):
    prerequisites()
    require(not any((RUN/name/"last.pt").exists() for name in ORDER), "Existing pilot checkpoints require resume")
    require((REPORT/"G7_2B_Train_Views.png").is_file(), "Train view gallery is required before CUDA smoke")
    try:
        config, results = smoke_pair(base, dev, archive, 2)
        fallback = None
    except torch.cuda.OutOfMemoryError as error:
        fallback = str(error)
    if fallback is not None:
        torch.cuda.empty_cache()
        config, results = smoke_pair(base, dev, archive, 1)
    require(results["P0"]["initial_student_sha256"] == results["P1"]["initial_student_sha256"]
            and results["P0"]["student_stream_sha256"] == results["P1"]["student_stream_sha256"],
            "P0/P1 initialization or sampled Train student inputs differ")
    for name in ORDER:
        folder = RUN/name
        folder.mkdir(exist_ok=True)
        v3.save_json(folder/"smoke.json", results[name])
        v3.save_json(folder/"config.json", config[name])
    proof = {"state": "PASSED", "order": list(ORDER), "config": config, "smokes": results,
             "b04_identity": verify_baseline(base), "code": code_fingerprints(),
             "initial_student_sha256": results["P0"]["initial_student_sha256"],
             "fallback_oom": fallback, "test_locked": True}
    v3.save_json(RUN/"preflight.json", proof)
    return proof


def smoke_pair(base, dev, archive, batch):
    config = configurations(base, batch)
    diff = [k for k in config["P0"] if config["P0"][k] != config["P1"][k]]
    require(set(diff) == {"id", "name", "consistency_enabled"}, "Unexpected P0/P1 config differences")
    v3.log(f"P0/P1 config diff: {', '.join(diff)}; common batch {batch} x {8//batch}")
    results = {}
    for name in ORDER:
        results[name] = smoke(base, config[name], dev, archive)
        torch.cuda.empty_cache()
        v3.log(f"{name} smoke PASS, allocated/reserved "
               f"{results[name]['peak_cuda_mib']:.0f}/{results[name]['peak_cuda_reserved_mib']:.0f} MiB")
    return config, results


def verify_baseline(base):
    identity = reference.BASE_IDENTITY(base)
    require(identity == read(ROOT/"reports/g4v3/B04.json")["identity"], "G4 runtime or B04 provenance changed")
    return identity


def finish(model, val, config, path, identity, state, attrs):
    best, primary = v3.selected_epochs(state["history"])
    results, hashes = {}, {}
    for label, epoch, filename in (("unconstrained", best, "best_val_dice.pt"),
                                   ("constrained", primary, "best_gap_constrained.pt")):
        if not epoch:
            results[label] = hashes[label] = None
            continue
        v3.heartbeat(path, "RUNNING", f"final_{label}_validation", epoch=epoch, test_locked=True)
        with patch.object(v3, "evaluate", reference.final_evaluate):
            report = v3.finish_one(model, val, config, path, identity, state, attrs, filename, label, epoch)
        log = state["history"][epoch-1]
        for actual, stored in ((report["validation"]["macro"]["dice"], log["validation_f1"]),
                               (report["validation"]["loss"], log["validation_loss"])):
            require(abs(actual-stored) < 1e-5, "Saved EMA checkpoint has different Validation metrics")
        metrics = rows(path/f"{label}_validation_metrics.csv")
        require({r["key"] for r in metrics} == {r["key"] for r in val.records}, "Unexpected evaluation IDs")
        report.update(parameters=sum(p.numel() for p in model.ema.parameters()),
                      trainable=sum(p.numel() for p in model.student.parameters() if p.requires_grad),
                      peak_cuda_reserved_mib=max(state["peak_reserved_mib"], torch.cuda.max_memory_reserved()/2**20),
                      evaluation_weights="ema")
        v3.save_json(path/f"{label}_validation_summary.json", report)
        results[label], hashes[label] = report, digest(path/filename)
    if primary:
        v3.save_json(path/"validation_summary.json", results["constrained"])
    selection = "ELIGIBLE_CHECKPOINT" if primary else "NO_ELIGIBLE_CHECKPOINT"
    v3.save_json(path/"checkpoint_comparison.json", {"best_epoch": best, "best_eligible_epoch": primary,
                "checkpoint_sha256": hashes, "selection_status": selection, "test_locked": True})
    v3.heartbeat(path, "COMPLETED", "validation_done", epoch=state["epoch"], best_epoch=best,
                 best_eligible_epoch=primary, selection_status=selection, test_locked=True)


def train_branch(base, config, dev, archive, identity, proof):
    name = config["id"]
    folder = RUN/name
    saved_eval = {}
    last_train_loss = {}
    peak_reserved = 0.
    started = False
    existing = folder/"last.pt"
    v3.save_json(folder/"run_metadata.json", {"identity": identity, "test_locked": True, "config": config,
                 "initial_student_sha256": proof["initial_student_sha256"], "init": "original pretrained B04",
                 "training_ids_sha256": sha256("\n".join(r["key"] for r in dev if r["split"] == "train").encode()).hexdigest(),
                 "g4_epoch_seed": "42 + epoch; restore checkpoint at epoch boundary"})

    def setup(_):
        model, optimizer, scheduler, scaler = trial_model(base, config)
        require(learning.tensor_fingerprint(model.student) == proof["initial_student_sha256"],
                "Full run initialization differs from CUDA smoke")
        return model, optimizer, scheduler, scaler

    def dataset(path, records, size, training=False):
        return learning.PilotTrain(path, records, size, config) if training else DATASET(path, records, size)

    def optimize(model, optimizer, scaler, batches, config, progress):
        epoch = batches.generator.initial_seed()-config["seed"]
        def on_update(step, seen, attempted, updates):
            nonlocal started
            if started:
                return
            started = True
            data = {"active_model": name, "epoch": epoch, "microbatch": step, "images": seen,
                    "attempted_optimizer_steps": attempted, "successful_optimizer_steps": updates}
            v3.heartbeat(RUN, "RUNNING", "optimizer_update_verified", order=list(ORDER), test_locked=True, **data)
            v3.log(f"{name}: optimizer update verified at epoch {epoch}, microbatch {step}, images {seen}")
        result, updates = learning.optimize(model, optimizer, scaler, batches, config, progress, on_update=on_update)
        last_train_loss.update(result)
        return result, updates

    def evaluate(model, batches, config, boundaries=False, callback=None):
        split = batches.dataset.records[0]["split"]
        require(not batches.dataset.training and split in ("train", "val"), "Evaluation split or transform changed")
        result = EVALUATE(model, batches, config, boundaries, callback)
        require(result["images"] == (512 if split == "train" else 749), "Unexpected eval image count")
        saved_eval[split] = result
        return result

    def checkpoint(model, optimizer, scheduler, scaler, identity, history, best, anchor, stale, reason, peak):
        nonlocal peak_reserved
        row = history[-1]
        monitor, val = saved_eval["train"], saved_eval["val"]
        row.update(
            train_monitor_bce=monitor["bce"], validation_bce=val["bce"],
            train_monitor_soft_dice_loss=monitor["dice_loss"], validation_soft_dice_loss=val["dice_loss"],
            signed_loss_difference=monitor["loss"]-val["loss"],
            signed_dice_difference=row["train_monitor_f1"]-row["validation_f1"],
            signed_bce_difference=monitor["bce"]-val["bce"],
            signed_soft_dice_difference=monitor["dice_loss"]-val["dice_loss"],
            iou_gap=abs(row["train_monitor_iou"]-row["validation_iou"]), ema_validation_dice=row["validation_f1"],
            supervised_train_loss=last_train_loss["supervised"], consistency_train_loss=last_train_loss["consistency"],
            alpha=last_train_loss["alpha"], optimizer_attempts=last_train_loss["optimizer_attempts"],
            amp_skipped_steps=last_train_loss["optimizer_attempts"]-row["optimizer_updates"])
        peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved()/2**20)
        row["peak_cuda_reserved_mib"] = peak_reserved
        state = CHECKPOINT(model, optimizer, scheduler, scaler, identity, history, best, anchor, stale, reason, peak)
        return {**state, "peak_reserved_mib": peak_reserved, "evaluation_weights": "ema"}

    def restore(path, model, optimizer, scheduler, scaler, identity):
        nonlocal peak_reserved
        state = RESTORE(path, model, optimizer, scheduler, scaler, identity)
        require(state["evaluation_weights"] == "ema", "Resume checkpoint must carry both model states")
        peak_reserved = state["peak_reserved_mib"]
        return state

    def csv_writer(path, records, fields=None):
        if records and "optimization_loss" in records[0]:
            v3.atomic(folder/"history.csv", lambda f: reference.output_csv(f, records))
        reference.output_csv(path, records, fields)

    v3.heartbeat(folder, "RUNNING", "initializing", resume=existing.is_file(), test_locked=True)
    with patch.multiple(v3, DIRECTORY=RUN, identity=lambda _: identity, setup=setup, DevelopmentDataset=dataset,
                        optimize=optimize, evaluate=evaluate, checkpoint=checkpoint, restore=restore,
                        finish=finish, output_csv=csv_writer):
        v3.run_training(config, dev, archive, folder)


def completed(folder, identity):
    state = v3.saved_json(folder/"status.json", {})
    if state.get("state") != "COMPLETED":
        return False
    require(read(folder/"run_metadata.json")["identity"] == identity and (folder/"last.pt").is_file(),
            "Completed pilot provenance differs")
    comparison = read(folder/"checkpoint_comparison.json")
    history = rows(folder/"history.csv")
    require(len(history) == state["epoch"], "Completed pilot history length differs")
    for policy, file in (("constrained", "best_gap_constrained.pt"), ("unconstrained", "best_val_dice.pt")):
        expected = comparison["checkpoint_sha256"][policy]
        if expected is not None:
            require(digest(folder/file) == expected and (folder/f"{policy}_validation_summary.json").is_file(),
                    "Completed pilot checkpoint hash or summary differs")
        else:
            require(not (folder/file).exists() and state["selection_status"] == "NO_ELIGIBLE_CHECKPOINT",
                    "An unexpected constrained checkpoint exists")
    return True


def tests():
    suite = unittest.TestSuite()
    for pattern in ("test_g7*.py", "test_g4*.py"):
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/"tests"), pattern=pattern))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    v3.save_json(RUN/"unit_tests.json", dict(state="PASSED" if result.wasSuccessful() else "FAILED",
                 tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), code=code_fingerprints()))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("tests", "gallery", "smoke", "run"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    RUN.mkdir(parents=True, exist_ok=True)
    if args.command == "tests":
        tests()
        return
    if args.command == "gallery":
        dev, archive, _, _ = inputs()
        print(gallery(dev, archive))
        return
    with v3.process_lock(RUN/"queue.lock"), reference.gpu.gpu_locks():
        active = None
        try:
            reference.gpu_ready()
            dev, archive, keys, aud = inputs(check_archive=True)
            base, _ = reference.configuration()
            if args.command == "smoke":
                smoke_both(base, dev, archive)
                return
            prerequisites()
            proof = read(RUN/"preflight.json")
            require(proof["state"] == "PASSED" and proof["code"] == code_fingerprints()
                    and proof["b04_identity"] == verify_baseline(base), "Matching P0/P1 CUDA smoke required")
            config = configurations(base, proof["config"]["P0"]["batch"])
            require(config == proof["config"] and proof["order"] == list(ORDER), "Queue configurations changed after smoke")
            for name in ORDER:
                identity = {**proof["b04_identity"], "id": name, "pilot_code": proof["code"],
                            "pilot_spec": config[name], "initial_student_sha256": proof["initial_student_sha256"]}
                folder = RUN/name
                require(read(folder/"config.json") == config[name], f"{name} config changed")
                if completed(folder, identity):
                    v3.log(f"{name} completed; skipped after checkpoint verification")
                    continue
                if (RUN/"STOP").exists():
                    v3.heartbeat(RUN, "INTERRUPTED", "safe_stop", test_locked=True, order=list(ORDER))
                    return
                require(shutil.disk_usage(RUN).free >= 4*2**30, "Insufficient disk for pilot checkpoints")
                active = name
                v3.heartbeat(RUN, "RUNNING", "training_queue", active_model=name, order=list(ORDER), test_locked=True)
                v3.log(f"{name} starting with Test locked. Queue order: {' -> '.join(ORDER)}")
                train_branch(base, config[name], dev, archive, identity, proof)
                if read(folder/"status.json")["state"] == "INTERRUPTED":
                    v3.heartbeat(RUN, "INTERRUPTED", "safe_stop", active_model=name, test_locked=True, order=list(ORDER))
                    return
                require(completed(folder, identity), f"{name} did not complete")
                torch.cuda.empty_cache()
            active = None
            v3.heartbeat(RUN, "RUNNING", "reporting", test_locked=True, order=list(ORDER))
            path, decision = reporting.write(RUN, REPORT, keys, proof)
            v3.heartbeat(RUN, "COMPLETED", "report_saved", report=str(path), decision=decision,
                         test_locked=True, order=list(ORDER), diagnosis_rows=aud["epoch_rows"])
        except Exception as error:
            status = "INTERRUPTED" if "THERMAL_PAUSE_REQUIRED" in str(error) else "FAILED"
            v3.heartbeat(RUN, status, args.command, active_model=active, error=str(error),
                         test_locked=True, order=list(ORDER), resume="scripts/start_g7_2b_pilot.ps1 -Resume")
            if active:
                v3.heartbeat(RUN/active, status, args.command, error=str(error), test_locked=True)
            traceback.print_exc()
            raise SystemExit(1)


if __name__ == "__main__":
    main()
