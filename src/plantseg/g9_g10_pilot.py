"""Preflight and serial G9/G10 training on the locked development split."""
import argparse
from contextlib import ExitStack
import gc
import json
import math
from pathlib import Path
import shutil
import time
import traceback
from unittest.mock import patch

import cv2
import numpy as np
import torch
from zipfile import ZipFile

from . import g4_continuation as baseline, g4v3 as engine
from .clean_v1 import load_pair
from .g4_data import transform_pair
from .g4_train import resized
from .g7_consistency import tensor_fingerprint
from .g7_crps import gpu_ready, inventory, member_guard, require
from .g8_diagnostics import Observer
from .g8_runner import macs
from .g10_residual import MODES, NativeEMA, ResidualFusion, ResidualSAM2UNet

ROOT = engine.ROOT
CONFIG = ROOT / "configs/g9_g10_pilot.json"
G9 = ROOT / "runs/g9_strong_backbone"
G10 = ROOT / "runs/g10_residual_fuzzy"
QUEUE = ROOT / "runs/g9_g10_combined"
REPORT = ROOT / "reports/g9_g10_combined"
MONITOR = ROOT / "runs/g4_baseline_v3/train_monitor_ids.csv"
B06 = baseline.DIRECTORY / "B06_recovery_amp256"
B07 = baseline.DIRECTORY / "B07"
BLOCK_C = "G9-A has weighted BCE plus weighted IoU on all three heads; no Soft Dice training term can be replaced under gamma=1 equivalence."
DATASET, EVALUATE, CHECKPOINT = engine.DevelopmentDataset, engine.evaluate, engine.checkpoint
READ = engine.saved_json


def config_for(name, settings):
    parent = settings["model_parents"].get(name, "B07")
    original = baseline.config_for(parent)
    saved_path = (B06 if parent == "B06" else B07) / "config.json"
    require(READ(saved_path) == original, f"Archived {parent} config differs")
    return {**original, "id": name, "parent": parent, "fusion_mode": MODES.get(name),
            "fusion_spec": settings["fusion"] if name in MODES else None,
            "name": original["name"] + f" + {name}",
            "photometric_bounds": settings["photometric_bounds"], "ema_decay": settings["ema_decay"],
            "init_scale": settings["initial_amp_scale"][parent], "pilot_config_sha256": engine.digest(CONFIG)}


def folder(name):
    return (G9 if name.startswith("G9-") else G10) / name


def inputs():
    settings = READ(CONFIG)
    require(settings["order"] == ["G9-A", "G9-B", "G9-C", *MODES], "Locked queue order changed")
    require(READ(ROOT / settings["photometric_reference"])["strong_brightness_contrast"]
            == settings["photometric_bounds"], "P0 photometric policy differs")
    require(READ(B06 / "recovery.json")["amp_initial_scale"] == settings["initial_amp_scale"]["B06"],
            "Archived B06 GradScaler differs")
    require(all(READ(p / "status.json")["state"] == "COMPLETED" for p in (B06, B07)), "Missing baseline")
    data, archive = inventory(check_archive=True)
    monitor_ids = engine.rows(MONITOR)
    require(len(monitor_ids) == 512 and len({r["key"] for r in monitor_ids}) == 512
            and monitor_ids == engine.rows(ROOT / "runs/g4_baseline_v2/train_monitor_ids.csv"),
            "Frozen monitor mismatch")
    source_names = ("g9_g10_pilot.py", "g9_g10_reporting.py", "g10_residual.py",
                    "g7_crps.py", "g8_diagnostics.py")
    source = {n: engine.digest(Path(__file__).with_name(n)) for n in source_names}
    provenance = {p: baseline.provenance(baseline.config_for(p)) for p in ("B06", "B07")}
    evidence = {"sources": source, "backbones": provenance, "monitor_hash": engine.digest(MONITOR),
                "benchmark_hash": engine.EXPECTED_SHA, "archive": str(archive),
                "config_hash": engine.digest(CONFIG), "test_locked": True}
    if shutil.disk_usage(ROOT).free < 32 * 2**30 and not (QUEUE / "smoke.json").exists():
        raise RuntimeError("Fewer than 32 GiB free for new checkpoint sets")
    return settings, data, archive, evidence


class PhotometricTrain(DATASET):
    def __init__(self, archive, records, config):
        super().__init__(archive, records, config["size"], True)
        self.lo, self.hi = config["photometric_bounds"]
        for record in records:
            member_guard(record)

    def __getitem__(self, index):
        if self.zip is None:
            self.zip = ZipFile(self.path)
        row = self.records[index]
        rgb, mask = load_pair(self.zip, row)
        a, b, c, d, e, f = torch.rand(6).tolist()
        x, y = transform_pair(rgb, mask, self.size, horizontal=a < .5, vertical=b < .15,
                              angle=(d - .5) * 16 if c < .35 else 0.,
                              brightness=self.lo + (self.hi - self.lo) * e,
                              contrast=self.lo + (self.hi - self.lo) * f)
        return x, y, None, row["key"]


def setup(config):
    engine.seed_all(config["seed"])
    student = baseline.build(config, ROOT)
    hashes = {"baseline_student": tensor_fingerprint(student)}
    if config["fusion_mode"]:
        options = config["fusion_spec"]
        require(options["region_pool"] == 4, "Gate pooling policy differs")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config["seed"])
            fusion = ResidualFusion(config["fusion_mode"], options["width"], options["grid"],
                                    options["gate_hidden"])
        hashes.update(projections=tensor_fingerprint(fusion.projections),
                      residual=tensor_fingerprint(fusion.residual))
        if fusion.gate is not None:
            hashes["gate"] = tensor_fingerprint(fusion.gate)
        student.net = ResidualSAM2UNet(student.net, fusion)
    model = NativeEMA(student.cuda())
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],
                                 lr=config["lr"], weight_decay=config["weight_decay"])
    # Same LambdaLR as the completed B06 and B07.
    def factor(epoch):
        warmup = config["warmup"]
        if epoch < warmup:
            return (epoch + 1) / warmup
        fraction = min(1, (epoch - warmup) / max(1, config["epochs"] - warmup - 1))
        floor = config["min_lr"] / config["lr"]
        return floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["init_scale"])
    return model, optimizer, scheduler, scaler, hashes


def fusion_for(model, config):
    return model.student.net.fusion if config["fusion_mode"] else None


def grad_norm(module):
    values = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
    return torch.stack(values).norm().item() if values else 0.


def optimize(model, opt, scaler, batches, config, progress, on_update):
    updates = 0
    fusion = fusion_for(model, config)
    def post_step(*_):
        nonlocal updates
        updates += 1
        model.update(config["ema_decay"])
        if updates <= 2:
            gradients = {f"projection_{i}": grad_norm(part) for i, part in
                         enumerate(fusion.projections)} if fusion is not None else {}
            if fusion is not None and fusion.gate is not None:
                gradients["gate"] = grad_norm(fusion.gate)
            if fusion is not None:
                gradients["residual"] = grad_norm(fusion.residual)
            on_update(updates, gradients)
    handle = opt.register_step_post_hook(post_step)
    try:
        metrics, counted = baseline.optimize_native(model, opt, scaler, batches, config, progress)
    finally:
        handle.remove()
    require(updates == counted > 0, "Optimizer and EMA update counts differ")
    return metrics, updates


def smoke_one(config, data, archive):
    torch.cuda.reset_peak_memory_stats()
    model, opt, _, scaler, hashes = setup(config)
    model.eval()
    selected = [row for row in data if row["split"] == "train"][:16]
    sample = DATASET(archive, selected[:1], config["size"])
    x, _, _, _ = next(iter(engine.loader(sample, 1, 42)))
    x = x.cuda()
    fusion = fusion_for(model, config)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        prediction = model(pixel_values=x).logits
        require(prediction.shape[:2] == (1, 1) and torch.isfinite(prediction).all(), "Bad initial logits")
        if fusion is not None:
            original = model.student.net.original(x)
            adapted = model.student.net(x)
            require(all(torch.equal(a, b) for a, b in zip(original, adapted, strict=True)),
                    "Zero residual changed baseline logits or auxiliary heads")
    evidence = {}
    train = PhotometricTrain(archive, selected, config)
    engine.seed_all(43)
    start = time.perf_counter()
    _, updates = optimize(model, opt, scaler, engine.loader(train, config["batch"], 43),
                          config, None, lambda step, grads: evidence.update({step: grads}))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if fusion is not None:
        require(updates == 2 and all(value > 0 and np.isfinite(value)
                                    for value in evidence[2].values()), "Inactive G10 branch after residual update")
        require(model.student.net.shapes == {"sources": [[1,64,128,128],[1,64,64,64],[1,64,16,16]],
                                             "decoder": [1,64,128,128]}, "Unexpected SAM2 feature shapes")
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        require(torch.isfinite(model(pixel_values=x).logits).all(), "EMA logits are nonfinite after update")
    require(len(opt.state) > 0, "No optimizer state after CUDA updates")
    train.close()
    sample.close()
    info = {"state": "PASS", "init": hashes, "updates": updates,
            "seconds_per_step": seconds / updates, "gradients": evidence,
            "parameters": sum(p.numel() for p in model.student.parameters()),
            "trainable": sum(p.numel() for p in model.student.parameters() if p.requires_grad),
            "gate_parameters": sum(p.numel() for p in fusion.gate.parameters())
            if fusion is not None and fusion.gate is not None else 0,
            "shapes": model.student.net.shapes if fusion is not None else None,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20}
    if fusion is not None:
        del original, adapted
    info["estimate"] = macs(model, x)
    return info


def smoke(settings, data, archive, provenance):
    proof = {"provenance": provenance, "runs": {}}
    records = proof["runs"]
    for name in settings["order"]:
        if name == "G9-C":
            records[name] = {"state": "BLOCKED", "reason": BLOCK_C}
        elif name in MODES and records["G9-A"]["state"] != "PASS":
            records[name] = {"state": "BLOCKED", "reason": "G9-A preflight failed"}
        else:
            try:
                records[name] = smoke_one(config_for(name, settings), data, archive)
            except (torch.cuda.OutOfMemoryError, FloatingPointError) as error:
                records[name] = {"state": "BLOCKED", "reason": str(error)}
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        engine.save_json(QUEUE / "smoke_progress.json", proof)
        engine.log(f"{name} CUDA smoke: {records[name]['state']}")
    passed = [records[name] for name in MODES if records[name]["state"] == "PASS"]
    for result in passed:
        require(result["init"]["baseline_student"] == records["G9-A"]["init"]["baseline_student"]
                and all(result["init"][key] == passed[0]["init"][key] for key in ("projections", "residual")),
                "G10 shared initialization differs")
    w, f = records["G10-W"], records["G10-F"]
    if w["state"] == f["state"] == "PASS":
        require(w["init"]["gate"] == f["init"]["gate"] and w["trainable"] == f["trainable"]
                and w["gate_parameters"] == f["gate_parameters"], "Adaptive control gate differs")
    engine.save_json(QUEUE / "smoke.json", proof)
    return proof


class EvaluationObserver(Observer):
    def __init__(self, fusion, detailed):
        super().__init__(detailed=detailed)
        self.fusion = fusion
        self.mechanism = []
        self.components = {}

    def add(self, target, native, keys):
        if self.fusion is not None:
            self.mechanism.extend(dict(key=k, **row) for k, row in
                                  zip(keys, self.fusion.stats, strict=True))
        if self.detailed:
            super().add(target, native, keys)
            for i, (truth, key) in enumerate(zip(native, keys, strict=True)):
                prediction = self.output.logits[i:i+1]
                pred = (resized(prediction, truth.shape)[0].sigmoid() >= .5).cpu().numpy()
                n, labels = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)
                sizes = np.bincount(labels.ravel(), minlength=n)[1:]
                hits = np.bincount(labels[pred], minlength=n)[1:]
                self.components[key] = dict(components=n-1, missed=int((hits == 0).sum()),
                                            below_half=int((2 * hits < sizes).sum()),
                                            coverage_sum=float((hits / sizes).sum()))

    def wrap(self, model, batches):
        if self.fusion is not None:
            self.fusion.observe = True
        try:
            yield from super().wrap(model, batches)
        finally:
            if self.fusion is not None:
                self.fusion.observe = False
                self.fusion.stats = None


def write_csv(path, records):
    if records:
        engine.atomic(path, lambda temp: engine.output_csv(temp, records))


def finish(model, val, config, path, identity, state, attrs):
    best, eligible = engine.selected_epochs(state["history"])
    results = {}
    for policy, epoch, filename in (("constrained", eligible, "best_gap_constrained.pt"),
                                    ("unconstrained", best, "best_val_dice.pt")):
        results[policy] = None
        if not epoch:
            continue
        observer = EvaluationObserver(fusion_for(model, config), detailed=True)
        def measured(model, batches, config, boundaries=False, callback=None):
            return EVALUATE(model, observer.wrap(model, batches), config, boundaries, callback)
        with patch.object(engine, "evaluate", measured):
            report = engine.finish_one(model, val, config, path, identity, state, attrs, filename, policy, epoch)
        row = state["history"][epoch-1]
        require(abs(report["validation"]["macro"]["dice"] - row["validation_f1"]) < 1e-5
                and abs(report["validation"]["loss"] - row["validation_loss"]) < 1e-5,
                "Frozen evaluation replay mismatch")
        per_image = path / f"{policy}_validation_metrics.csv"
        valid = engine.rows(per_image)
        require(len(valid) == 749 and set(observer.components) == {r["key"] for r in valid}
                and all(r["key"].startswith("val/") for r in valid), "Validation diagnostic IDs differ")
        write_csv(per_image, [{**r, **observer.components[r["key"]]} for r in valid])
        write_csv(path / f"{policy}_error_pixels.csv", observer.errors)
        write_csv(path / f"{policy}_fusion.csv", observer.mechanism)
        report.update(checkpoint=filename, checkpoint_sha256=engine.digest(path / filename),
                      training_peak_reserved_mib=state["peak_reserved_mib"])
        report["parameters"] = sum(p.numel() for p in model.student.parameters())
        results[policy] = report
        engine.save_json(path / f"{policy}_validation_summary.json", report)
    engine.save_json(path / "evaluation_summary.json", {
        "selection_status": "ELIGIBLE" if eligible else "NO_ELIGIBLE_CHECKPOINT",
        "eligible_epochs": [r["epoch"] for r in state["history"] if r["both_gap_pass"]],
        "test_locked": True, **results})
    engine.heartbeat(path, "COMPLETED", "validation_done", epoch=state["epoch"], test_locked=True)


def train_run(config, data, archive, provenance, proof):
    name = config["id"]
    path = folder(name)
    measurements = {}
    peak_reserved = 0.
    boot_evidence = {}
    first_update = True
    identity = {"configuration": config, "provenance": provenance, "initialization": proof["init"]}

    def prepare(_):
        model, opt, sched, scaler, hashes = setup(config)
        require(hashes == proof["init"], "Initialization differs from CUDA preflight")
        engine.save_json(path / "initialization_hashes.json", hashes)
        return model, opt, sched, scaler

    def dataset(archive, records, size, training=False):
        for row in records:
            member_guard(row)
        return PhotometricTrain(archive, records, config) if training else DATASET(archive, records, size)

    def optimize_epoch(model, opt, scaler, batches, config, progress):
        boot_evidence.clear()
        def updated(step, gradients):
            nonlocal first_update
            boot_evidence[step] = gradients
            if first_update:
                first_update = False
                engine.heartbeat(QUEUE, "RUNNING", "optimizer_update_verified", active_model=name,
                                 optimizer_updates=step, test_locked=True)
                engine.log(f"{name}: real optimizer and EMA update verified")
        return optimize(model, opt, scaler, batches, config, progress, updated)

    def evaluate(model, batches, config, boundaries=False, callback=None):
        split = batches.dataset.records[0]["split"]
        require(split in {"train", "val"} and not batches.dataset.training, "TEST_LOCKED")
        fusion = fusion_for(model, config) if split == "val" else None
        observer = EvaluationObserver(fusion, detailed=False) if fusion is not None else None
        result = EVALUATE(model, observer.wrap(model, batches) if observer else batches, config, boundaries, callback)
        require(result["images"] == (512 if split == "train" else 749), "Frozen split count differs")
        diagnostics = {}
        if observer:
            diagnostics = {key: float(np.mean([r[key] for r in observer.mechanism]))
                           for key in observer.mechanism[0] if key != "key"}
        measurements[split] = (result, diagnostics)
        return result

    def checkpoint(model, opt, sched, scaler, identity, history, best, anchor, stale, reason, peak):
        nonlocal peak_reserved
        peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved() / 2**20)
        row = history[-1]
        row.update(iou_gap=abs(row["train_monitor_iou"] - row["validation_iou"]),
                   train_monitor_bce=measurements["train"][0]["bce"],
                   validation_bce=measurements["val"][0]["bce"],
                   train_monitor_soft_dice_loss=measurements["train"][0]["dice_loss"],
                   validation_soft_dice_loss=measurements["val"][0]["dice_loss"],
                   peak_allocated_mib=peak, peak_reserved_mib=peak_reserved,
                   gradient_norms=json.dumps(boot_evidence), fusion_diagnostics=json.dumps(measurements["val"][1]))
        return {**CHECKPOINT(model, opt, sched, scaler, identity, history, best, anchor, stale, reason, peak),
                "peak_reserved_mib": peak_reserved, "evaluation_weights": "ema"}

    def restore(p, model, opt, sched, scaler, identity):
        nonlocal peak_reserved
        state = engine_restore(p, model, opt, sched, scaler, identity)
        require(state["evaluation_weights"] == "ema", "Resume EMA policy mismatch")
        peak_reserved = state["peak_reserved_mib"]
        return state

    engine_restore = engine.restore
    engine.save_json(path / "model_spec.json", {"config": config, "smoke": proof})
    engine.heartbeat(QUEUE, "RUNNING", "initializing", active_model=name, test_locked=True)
    with patch.multiple(engine, DIRECTORY=QUEUE, identity=lambda _: identity, setup=prepare,
                        DevelopmentDataset=dataset, optimize=optimize_epoch, evaluate=evaluate,
                        checkpoint=checkpoint, restore=restore, finish=finish):
        from . import clean_v1
        original_output = engine.output_csv
        def output(pathname, records, fields=None):
            if records and "optimization_loss" in records[0]:
                engine.atomic(path / "history.csv", lambda temp: clean_v1.output_csv(temp, records))
            original_output(pathname, records, fields)
        with patch.object(engine, "output_csv", output):
            engine.run_training(config, data, archive, path)


def queue(settings, data, archive, provenance, proof):
    require(proof["provenance"] == provenance and list(proof["runs"]) == settings["order"],
            "CUDA preflight provenance differs")
    for name in settings["order"]:
        path = folder(name)
        path.mkdir(parents=True, exist_ok=True)
        if not (path / "status.json").exists():
            result = proof["runs"][name]
            engine.heartbeat(path, "ARMED" if result["state"] == "PASS" else "BLOCKED",
                             "pending" if result["state"] == "PASS" else "preflight",
                             reason=result.get("reason"), test_locked=True)
    for name in settings["order"]:
        path = folder(name)
        if (QUEUE / "STOP").exists():
            engine.heartbeat(QUEUE, "INTERRUPTED", "safe_stop", test_locked=True)
            return
        status = READ(path / "status.json")
        if status["state"] == "COMPLETED":
            result = READ(path / "evaluation_summary.json")
            require(result["test_locked"] and READ(path / "config.json") == config_for(name, settings),
                    "Completed configuration differs")
            state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
            require(state["identity"]["provenance"] == provenance
                    and state["identity"]["initialization"] == proof["runs"][name]["init"],
                    "Completed checkpoint provenance differs")
            del state
            for policy in ("constrained", "unconstrained"):
                item = result[policy]
                if item:
                    require(engine.digest(path / item["checkpoint"]) == item["checkpoint_sha256"],
                            "Completed checkpoint fingerprint differs")
            continue
        if status["state"] in {"FAILED", "BLOCKED"}:
            continue
        result = proof["runs"][name]
        if result["state"] != "PASS" or (name in MODES and READ(folder("G9-A") / "status.json")["state"] != "COMPLETED"):
            reason = result.get("reason", "G9-A did not complete technically")
            engine.heartbeat(path, "BLOCKED", "preflight", reason=reason, test_locked=True)
            continue
        try:
            train_run(config_for(name, settings), data, archive, provenance, result)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as error:
            engine.heartbeat(path, "FAILED", "independent_failure", reason=str(error), test_locked=True)
            traceback.print_exc()
        except RuntimeError as error:
            if "THERMAL_PAUSE_REQUIRED" not in str(error):
                engine.heartbeat(path, "FAILED", "unexpected_error", reason=str(error), test_locked=True)
                raise
            engine.heartbeat(path, "INTERRUPTED", "thermal_pause", reason=str(error), test_locked=True)
            engine.heartbeat(QUEUE, "INTERRUPTED", "thermal_pause", active_model=name, test_locked=True)
            return
        except Exception as error:
            engine.heartbeat(path, "FAILED", "integrity_or_runtime", reason=str(error), test_locked=True)
            raise
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        if READ(path / "status.json")["state"] == "INTERRUPTED":
            engine.heartbeat(QUEUE, "INTERRUPTED", "safe_stop", active_model=name, test_locked=True)
            return
    from .g9_g10_reporting import report_results
    report_results(settings, proof)
    engine.heartbeat(QUEUE, "COMPLETED", "report_ready", test_locked=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "run"))
    args = parser.parse_args()
    for output in (QUEUE, REPORT, G9, G10):
        output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for lock in (QUEUE / "queue.lock", G9 / "queue.lock", G10 / "queue.lock",
                     ROOT / "runs/g8_architecture_pilot/queue.lock",
                     ROOT / "runs/g7_2_generalization/queue.lock"):
            locks.enter_context(engine.process_lock(lock))
        locks.enter_context(baseline.gpu_locks())
        try:
            gpu_ready()
            engine.heartbeat(QUEUE, "RUNNING", "preflight", test_locked=True)
            settings, data, archive, evidence = inputs()
            proof = READ(QUEUE / "smoke.json", {})
            if proof.get("provenance") != evidence:
                require(not any((folder(name) / "last.pt").exists() for name in settings["order"]),
                        "Cannot change preflight after training starts")
                proof = smoke(settings, data, archive, evidence)
            from .g9_g10_reporting import report_smoke
            report_smoke(proof)
            if args.phase == "run":
                queue(settings, data, archive, evidence, proof)
            else:
                engine.heartbeat(QUEUE, "READY", "cuda_smoke_done", test_locked=True)
        except Exception as error:
            engine.heartbeat(QUEUE, "FAILED", args.phase, reason=str(error), test_locked=True)
            traceback.print_exc()
            raise SystemExit(1) from error


if __name__ == "__main__":
    main()
