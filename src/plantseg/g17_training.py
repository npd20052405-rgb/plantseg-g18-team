"""Adapt the existing training loop to a physically isolated Inner-Val loader."""

import gc
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import g9_g10_pilot as g9
from .g4_train import resized
from .g7_crps import member_guard, require
from .g17_protocol import G4, OUT, ROOT, RUN, immutable_json, put_csv

SOURCE = ROOT / "third_party/g17_recent/EMCAD"
COMMIT = "26c9c31f731f749b62c5fe83f44376dac75f3aa8"
PVT = ROOT / "third_party/g17_recent/pvt_v2_b2.pth"
PVT_SHA = "80711cd1b37ffba12bec6c7a2a7c54efe2315ed635e6d2055fd51c3e909ede4d"
EXPERTS = {"A": "G9-B", "B": "G9-A"}


def emcad_config():
    common = G4.settings()["common"]
    return {**common, "id": "EMCAD-B2", "name": "Efficient Multi-Scale Convolutional Attention Decoder / PVT-v2 B2",
            "batch": 1, "accumulation": 8, "source": "whai362/PVT official v2 release, ImageNet encoder",
            "weights_sha256": PVT_SHA, "benchmark_sha256": G4.EXPECTED_SHA, "vendor_commit": COMMIT,
            "loss": "EMCAD structure loss on each of four outputs and their summed logits",
            "evaluation_loss": "BCEWithLogits + Soft Dice"}


def structure_loss(logits, target, weight):
    logits = logits.float()
    bce = (weight * F.binary_cross_entropy_with_logits(logits, target, reduction="none")).sum((2, 3))
    probabilities = logits.sigmoid()
    intersection = ((probabilities * target) * weight).sum((2, 3))
    union = ((probabilities + target) * weight).sum((2, 3))
    return (bce / weight.sum((2, 3)) + 1 - (intersection + 1) / (union - intersection + 1)).mean()


class EMCADAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(SOURCE))
        try:
            from lib.networks import EMCADNet
        finally:
            sys.path.remove(str(SOURCE))
        self.net = EMCADNet(num_classes=1, encoder="pvt_v2_b2", pretrain=False)
        require(G4.digest(PVT) == PVT_SHA, "PVT ImageNet weights changed")
        loaded = torch.load(PVT, map_location="cpu", weights_only=True)
        expected = self.net.backbone.state_dict()
        missing = set(expected) - set(loaded)
        extras = set(loaded) - set(expected)
        require(not missing and extras <= {"head.weight", "head.bias"},
                f"PVT encoder does not match official weights: missing {sorted(missing)}, extra {sorted(extras)}")
        self.net.backbone.load_state_dict({key: loaded[key] for key in expected}, strict=True)

    def forward(self, pixel_values, target=None):
        heads = self.net(pixel_values)
        logits = sum(heads)
        objective = None
        if target is not None:
            target = target[:, None].float()
            weight = 1 + 5 * (F.avg_pool2d(target, 31, stride=1, padding=15) - target).abs()
            objective = sum(structure_loss(head, target, weight) for head in (*heads, logits))
        return SimpleNamespace(logits=logits, objective=objective)


def setup_emcad(config):
    with patch.object(g9.baseline, "build", lambda *_: EMCADAdapter()):
        return g9.baseline.setup(config)


def clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def smoke_emcad(data, archive):
    import subprocess
    actual = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain", "--untracked-files=no"],
                                      text=True).strip()
    require(actual == COMMIT and not changes, "Official EMCAD source changed")
    torch.cuda.reset_peak_memory_stats()
    config = emcad_config()
    G4.seed_all(42)
    model, optim, _, scaler = setup_emcad(config)
    sample = g9.DATASET(archive, [row for row in data if row["split"] == "train"][:8], 512, True)
    try:
        _, updates = g9.baseline.optimize_native(model, optim, scaler, G4.loader(sample, 1, 42), config)
        require(updates == 1 and bool(optim.state), "EMCAD did not complete a finite CUDA update")
    finally:
        sample.close()
    return dict(state="PASS", parameters=sum(p.numel() for p in model.parameters()),
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20, updates=updates,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                commit=actual, weights_sha256=PVT_SHA)


def fit_segmenter(config, data, archive, rows, split_audit, monitor, proof, source, contexts):
    expert = rows is not None
    run = RUN / config["id"]
    run.mkdir(exist_ok=True)
    inner = [r for r in rows if r["partition"] == "expert_inner_val"] if expert else [
        r for r in data if r["split"] == "val"]
    optimizing = [r for r in rows if r["partition"] == "expert_train"] if expert else [
        r for r in data if r["split"] == "train"]
    meta_keys = {r["key"] for r in rows if r["partition"] == "meta_train"} if expert else set()
    train_keys = {r["key"] for r in optimizing}
    inner_keys = {r["key"] for r in inner}
    require(not (train_keys & inner_keys or meta_keys & (train_keys | inner_keys)) and monitor <= train_keys,
            "Meta-Train or Inner-Val crossed into optimization")
    ident = dict(config=config, benchmark=G4.EXPECTED_SHA, monitor=G4.digest(g9.MONITOR),
                 split=split_audit["sha256"] if expert else G4.EXPECTED_SHA, sources=source,
                 initialization=proof, cuda=torch.version.cuda, torch=str(torch.__version__),
                 gpu=torch.cuda.get_device_name(), validation_role="Expert-Inner-Val" if expert else "Original Validation")
    summary = run / "checkpoint_comparison.json"
    if g9.READ(run/"status.json", {}).get("state") == "COMPLETED":
        saved = g9.READ(summary)
        require(saved["identity"] == ident and all(G4.digest(run / info["file"]) == info["sha256"]
                for info in saved["checkpoints"].values()), "Completed checkpoint provenance changed")
        return run, saved

    def setup(_):
        if not expert:
            return setup_emcad(config)
        model, opt, schedule, scaler, hashes = g9.setup(config)
        require(hashes == proof["init"], "Expert initialization differs from CUDA smoke")
        return model, opt, schedule, scaler

    def dataset(zip_path, requested, size, training=False):
        split = {r["split"] for r in requested}
        require(split in ({"train"}, {"val"}), "Unexpected loader role")
        if training:
            require(split == {"train"}, "Optimization requires original Train source rows")
            accepted = optimizing
        elif split == {"val"}:
            accepted = inner
        else:
            require({r["key"] for r in requested} == monitor and len(requested) == 512, "Monitor changed")
            accepted = requested
        for row in accepted:
            member_guard(row)
        if training and expert:
            return g9.PhotometricTrain(zip_path, accepted, config)
        return g9.DATASET(zip_path, accepted, size, training)

    def optimize(model, opt, scaler, batches, cfg, progress):
        require({r["key"] for r in batches.dataset.records} == train_keys, "Optimizer loader membership changed")
        def updated(step, _):
            if step == 1:
                G4.heartbeat(RUN, "RUNNING", "optimizer_update_verified", active_model=config["id"])
        if expert:
            return g9.optimize(model, opt, scaler, batches, cfg, progress, updated)
        return g9.baseline.optimize_native(model, opt, scaler, batches, cfg, progress)

    def finish(model, val, cfg, path, identity, state, attrs):
        require({r["key"] for r in val.records} == inner_keys, "Final validation loader membership changed")
        history = state["history"]
        best, eligible = G4.selected_epochs(history)
        reports = {}
        for policy, epoch, filename in (("eligible", eligible, "best_gap_constrained.pt"),
                                        ("unrestricted", best, "best_val_dice.pt")):
            if not epoch:
                continue
            checkpoint = torch.load(path/filename, weights_only=True, mmap=True, map_location="cpu")
            require(checkpoint["identity"] == identity and checkpoint["epoch"] == epoch, "Checkpoint mismatch")
            model.load_state_dict(checkpoint["model"], strict=True)
            per_image = []
            result = G4.evaluate(model, G4.loader(val, cfg["batch"], 42), cfg,
                                 boundaries=True, callback=per_image.extend)
            logged = history[epoch-1]
            require(len(per_image) == len(inner_keys) and {r["key"] for r in per_image} == inner_keys and
                    abs(result["macro"]["dice"] - logged["validation_f1"]) < 1e-5 and
                    abs(result["loss"] - logged["validation_loss"]) < 1e-5, "Validation replay differs")
            put_csv(path/f"{policy}_validation.csv", per_image)
            with patch.object(G4, "DevelopmentDataset", g9.DATASET):
                latency = G4.latency(model, val, cfg)
            reports[policy] = dict(file=filename, sha256=G4.digest(path/filename), epoch=epoch,
                                   metrics=result, history=logged, latency=latency)
        details = dict(identity=identity, checkpoints=reports, epochs=len(history),
                       stop_reason=state["stop_reason"], parameters=proof["parameters"], trainable=proof["trainable"],
                       elapsed_training_s=sum(r["duration_s"] for r in history), peak_mib=state["peak_mib"],
                       selection_status="ELIGIBLE" if eligible else "NO_ELIGIBLE_CHECKPOINT", test_locked=True)
        G4.save_json(summary, details)
        put_csv(path/"history.csv", history)
        G4.heartbeat(path, "COMPLETED", "validation_done", selection_status=details["selection_status"])

    from .g11_complementarity import gpu_ready
    gpu_ready(contexts)
    G4.heartbeat(RUN, "RUNNING", "training", active_model=config["id"])
    with patch.multiple(G4, DIRECTORY=RUN, identity=lambda _: ident, setup=setup,
                        DevelopmentDataset=dataset, optimize=optimize, finish=finish):
        G4.run_training(config, data, archive, run)
    require(summary.exists() and g9.READ(run/"status.json")["state"] == "COMPLETED",
            f"{config['id']} paused or stopped before evaluation")
    return run, g9.READ(summary)


@torch.inference_mode()
def cache_expert(code, config, folder, report, records, archive):
    keys = [r["key"] for r in records]
    chosen = report["checkpoints"].get("eligible") or report["checkpoints"]["unrestricted"]
    proof = dict(checkpoint_sha256=chosen["sha256"], epoch=chosen["epoch"], keys=keys,
                 test_locked=True, validation_role=report["identity"]["validation_role"],
                 policy=report["selection_status"], split=report["identity"]["split"], dtype="float32",
                 shape=[len(keys), 512, 512])
    target = folder / "logits.npy"
    sidecar = folder / "logits.json"
    partial = folder / "logits.partial.npy"
    saved = g9.READ(sidecar, {})
    if saved:
        require(saved["proof"] == proof, "Held-out cache identity differs")
        if saved["completed"] == len(keys) and saved.get("sha256"):
            if not target.exists() and partial.exists():
                require(saved["sha256"] == G4.digest(partial), "Completed partial cache checksum differs")
                partial.replace(target)
            require(target.exists() and saved["sha256"] == G4.digest(target), "Held-out cache checksum differs")
            return target, saved
    start = saved.get("completed", 0)
    if start == len(keys) and target.exists():
        raise ValueError("Held-out cache lacks final checksum")
    array = (np.load(partial, mmap_mode="r+", allow_pickle=False) if start else
             np.lib.format.open_memmap(partial, "w+", dtype=np.float32, shape=tuple(proof["shape"])))
    require(array.shape == tuple(proof["shape"]) and array.dtype == np.float32, "Cache shape/dtype differs")
    model, opt, schedule, scaler, _ = g9.setup(config)
    del opt, schedule, scaler
    state = torch.load(folder/chosen["file"], weights_only=True, mmap=True, map_location="cpu")
    require(state["identity"] == report["identity"] and state["epoch"] == chosen["epoch"], "Cache checkpoint differs")
    model.load_state_dict(state["model"], strict=True)
    model.eval().requires_grad_(False)
    dataset = g9.DATASET(archive, records[start:], 512)
    try:
        for i, (x, _, _, batch_keys) in enumerate(G4.loader(dataset, 1, 42), start):
            require(batch_keys == (keys[i],), "Held-out cache order changed")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixel_values=x.cuda(non_blocking=True)).logits
            value = resized(logits, (512, 512))[0].cpu().numpy()
            require(np.isfinite(value).all(), "Nonfinite held-out logits")
            array[i] = value
            if i % 64 == 0 and i+1 < len(keys):
                array.flush()
                G4.save_json(sidecar, dict(proof=proof, completed=i+1))
                G4.heartbeat(RUN, "RUNNING", "expert_cache", expert=code, processed=i+1, total=len(keys))
    finally:
        dataset.close()
    array.flush()
    del array
    checksum = G4.digest(partial)
    saved = dict(proof=proof, completed=len(keys), sha256=checksum)
    G4.save_json(sidecar, saved)
    partial.replace(target)
    return target, saved
