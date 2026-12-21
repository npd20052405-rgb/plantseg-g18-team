"""Replay frozen EMA checkpoints and measure equal-weight complementarity."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import gc
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import cv2
import numpy as np
import torch

from . import g9_g10_pilot as g9, g4_metrics as metrics
from .g4_train import resized
from .g7_boundary_stats import boundary
from .g7_crps import require

ROOT = g9.ROOT
OUT = ROOT / "reports/g11_complementarity"
MODELS = {"E0-A": "G9-A", "E0-B": "G9-B", "E0-W": "G10-W"}
ENSEMBLES = {"E1": ("E0-B", "E0-A"), "E2": ("E0-B", "E0-W"),
             "E3": ("E0-A", "E0-B", "E0-W")}
GROUPS = {"under1": (0, .01), "1_to_5": (.01, .05), "5_to_10": (.05, .1),
          "atleast10": (.1, 1.01), "under5": (0, .05), "all": (0, 1.01)}
LOCK = {"threshold": .5, "size": 512, "gap_limit": .1, "gain_dice_B": .005,
        "bf1_min": .35, "small_dice_drop_limit": .01, "under5_fpr_increase_limit": .005,
        "target_dice": .76, "target_iou": .65, "paired_bootstrap_replicates": 2000,
        "bootstrap_seed": 42, "weights": "uniform", "test_locked": True}
G4 = g9.engine
FILES = ("best_gap_constrained.pt", "constrained_validation_summary.json")
RADIUS_2 = np.fromfunction(lambda i, j: (i - 2)**2 + (j - 2)**2 <= 4, (5, 5)).astype(np.uint8)


def gpu_ready(known_contexts=None):
    items = g9.baseline.active_cuda_processes()
    streamlit = []
    for item in items:
        command = item.get("command") or [""]
        exe = command[0].lower()
        if exe.startswith("c:\\program files\\windowsapps\\openai.codex_") and Path(exe).name == "chatgpt.exe":
            continue
        # A Streamlit server can retain a CUDA context while idle on this workstation.
        require("streamlit" in command and "run" in command,
                f"Another CUDA workload is active (PID {item['pid']})")
        streamlit.append(item["pid"])
    if known_contexts is None and streamlit:
        probe = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                         "--format=csv,noheader,nounits"], text=True, timeout=10)
        require(int(probe.strip()) <= 10, "The existing Streamlit CUDA context is busy")
    elif known_contexts is not None:
        require(set(streamlit) <= set(known_contexts), "A new CUDA workload appeared")
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 3*2**30,
            "CUDA or sufficient inference VRAM unavailable")
    g9.baseline.temperature_guard()
    return streamlit


def inputs():
    settings, dev, archive, prior = g9.inputs()
    proof = g9.READ(g9.QUEUE / "smoke.json")
    require(proof["provenance"] == prior, "G9/G10 source, data or pretrained provenance changed")
    require(g9.READ(g9.QUEUE / "status.json")["state"] == "COMPLETED", "G9/G10 queue is not complete")
    train = {r["key"]: r for r in dev if r["split"] == "train"}
    monitor = [train[r["key"]] for r in G4.rows(g9.MONITOR)]
    val = [r for r in dev if r["split"] == "val"]
    require(len(monitor) == 512 and len(val) == 749 and all("test/" not in r["key"] for r in monitor+val),
            "Development split mismatch")
    configs = {}
    sources = {}
    for code, name in MODELS.items():
        directory = g9.folder(name)
        config = g9.config_for(name, settings)
        require(g9.READ(directory / "config.json") == config and config["size"] == LOCK["size"]
                and config["threshold"] == LOCK["threshold"] and config["amp"] == "float16"
                and config["batch"] == 1 and config["seed"] == 42, f"{name}: config mismatch")
        require(g9.READ(directory / "status.json")["state"] == "COMPLETED", f"{name}: incomplete run")
        archived = g9.READ(directory / "evaluation_summary.json")
        result = g9.READ(directory / FILES[1])
        checkpoint = directory / FILES[0]
        sha = G4.digest(checkpoint)
        require(archived["test_locked"] and result["test_locked"] and archived["constrained"] == result
                and result["checkpoint"] == FILES[0] and result["checkpoint_sha256"] == sha,
                f"{name}: checkpoint hash or summary mismatch")
        history = G4.rows(directory / "history.csv")
        candidates = [{k: float(row[k]) for k in ("validation_f1", "loss_gap", "f1_gap")} for row in history]
        _, epoch = G4.selected_epochs(candidates)
        require(epoch == result["best_epoch"] and int(history[epoch-1]["epoch"]) == epoch,
                f"{name}: checkpoint policy mismatch")
        expected = {"configuration": config, "provenance": prior,
                    "initialization": proof["runs"][name]["init"], "monitor": prior["monitor_hash"]}
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        require(state["identity"] == expected and state["epoch"] == epoch and
                "student." in "|".join(state["model"]) and "avg_0" in state["model"],
                f"{name}: checkpoint identity or EMA state mismatch")
        del state
        configs[code] = config
        sources[code] = {"run": name, "epoch": epoch, "checkpoint": str(checkpoint.relative_to(ROOT)),
                         "checkpoint_sha256": sha, "config_sha256": G4.digest(directory / "config.json"),
                         "summary_sha256": G4.digest(directory / FILES[1]),
                         "history_sha256": G4.digest(directory / "history.csv"), "weights": "NativeEMA"}
    identity = {"lock": LOCK, "models": sources, "benchmark_sha256": G4.EXPECTED_SHA,
                "monitor_sha256": prior["monitor_hash"], "raw_archive": prior["archive"],
                "implementation_sha256": G4.digest(Path(__file__)),
                "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(), "opencv": cv2.__version__}
    return configs, {"monitor": monitor, "val": val}, archive, identity


def cache_fingerprint(path, index, identity, keys):
    meta = g9.READ(index, {})
    if (not path.is_file() or meta.get("identity") != identity or meta.get("keys") != keys
            or meta.get("sha256") != G4.digest(path)):
        return None
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    require(data.dtype == np.float32 and list(data.shape) == meta["shape"]
            and data.ndim == 3 and len(data) == len(keys), f"Invalid cache {path.name}")
    return meta


@torch.inference_mode()
def predict(code, config, datasets, archive, identity, known_contexts):
    keys = [r["key"] for entries in datasets.values() for r in entries]
    path = OUT / f"{code}_native_logits.npy"
    index = OUT / f"{code}_logits_index.json"
    saved = cache_fingerprint(path, index, identity, keys)
    if saved:
        return {**saved, "reused": True}
    torch.cuda.empty_cache()
    gpu_ready(known_contexts)
    torch.cuda.reset_peak_memory_stats()
    model, optimizer, scheduler, scaler, hashes = g9.setup(config)
    del optimizer, scheduler, scaler
    expected = g9.READ(g9.folder(MODELS[code]) / "initialization_hashes.json")
    require(hashes == expected, f"{code}: initialization differs")
    state = torch.load(ROOT / identity["models"][code]["checkpoint"], map_location="cpu",
                       weights_only=True, mmap=True)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval()
    torch.cuda.synchronize()
    report = g9.READ(g9.folder(MODELS[code]) / FILES[1])
    historical = report["best_monitor"]
    frozen = {r["key"]: tuple(int(r[k]) for k in ("tp","fp","fn","tn"))
              for r in G4.rows(g9.folder(MODELS[code]) / "constrained_validation_metrics.csv")}
    parity = {}
    timings = []
    size = LOCK["size"]
    offset = 0
    partial = path.with_suffix(".partial.npy")
    cache = None
    for split, records in datasets.items():
        data = g9.DATASET(archive, records, size)
        total_loss = torch.zeros((), device="cuda")
        dice, iou = [], []
        try:
            for x, target, (truth,), batch_keys in G4.loader(data, 1, 42):
                require(len(batch_keys) == 1 and batch_keys[0] == keys[offset], "Inference order changed")
                x = x.cuda(non_blocking=True)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                with torch.autocast("cuda", dtype=torch.float16):
                    z = model(pixel_values=x).logits
                end.record()
                output = z.float().cpu().numpy()
                require(output.shape[:2] == (1, 1) and np.isfinite(output).all(), f"{code}: invalid logit")
                if cache is None:
                    cache = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                                      shape=(len(keys), *output.shape[-2:]))
                cache[offset] = output[0, 0]
                timings.append(start.elapsed_time(end))
                total_loss += metrics.loss_parts(resized(z, (size,size)), target.cuda())[0].sum()
                mask = (resized(z, truth.shape)[0].sigmoid() >= config["threshold"]).cpu().numpy()
                p = metrics.counts(mask, truth)
                if split == "val":
                    require(tuple(p[k] for k in ("tp","fp","fn","tn")) == frozen[batch_keys[0]],
                            f"{code}: native prediction replay mismatch on {batch_keys[0]}")
                score = metrics.scores(p)
                dice.append(score["dice"])
                iou.append(score["iou"])
                offset += 1
        finally:
            data.close()
        measured = {"loss": float(total_loss/len(records)), "f1": float(np.mean(dice)), "iou": float(np.mean(iou))}
        prefix = "validation" if split == "val" else "train_monitor"
        parity[split] = {key: abs(value-historical[f"{prefix}_{key}"]) for key,value in measured.items()}
        require(max(parity[split].values()) < 1e-5, f"{code}: {split} replay mismatch {parity[split]}")
        G4.log(f"{code} cached {split}, total {offset}/{len(keys)}")
    require(offset == len(keys), f"{code}: incomplete inference")
    shape = list(cache.shape)
    cache.flush()
    del cache
    partial.replace(path)
    meta = {"identity": identity, "keys": keys, "shape": shape, "path": path.name, "sha256": G4.digest(path),
            "single_replay_gate": parity,
            "parameters": sum(p.numel() for p in model.student.parameters()), "latency_ms": timings,
            "allocated_mib": torch.cuda.max_memory_allocated()/2**20,
            "reserved_mib": torch.cuda.max_memory_reserved()/2**20}
    G4.save_json(index, meta)
    del model
    return {**meta, "reused": False}


def soft_vote(z):
    return z.float().sigmoid().mean(dim=0).clamp(1e-7, 1 - 1e-7).logit()


def boundary_counts(pred, truth, gt_edge, near_gt):
    out = metrics.counts(pred, truth)
    edge = pred & ~metrics._erode(pred, 1)
    near_pred = cv2.dilate(edge.astype(np.uint8), RADIUS_2).astype(bool)
    out.update(bf1_2px_p=int(edge.sum()), bf1_2px_g=int(gt_edge.sum()),
               bf1_2px_mp=int((edge & near_gt).sum()), bf1_2px_mg=int((gt_edge & near_pred).sum()))
    return out


def pixel_overlap(left, right, truth):
    result = {}
    for group, mask in (("fg", truth), ("bg", ~truth)):
        a, b = left[mask] == truth[mask], right[mask] == truth[mask]
        both = int((~a & ~b).sum())
        left_only, right_only = int((a & ~b).sum()), int((~a & b).sum())
        result[group] = {"pixels": len(a), "both_correct": int((a & b).sum()),
                         "left_only_correct": left_only, "right_only_correct": right_only,
                         "both_wrong": both, "disagree": left_only+right_only,
                         "either_wrong": both+left_only+right_only}
    return result


def changed_errors(single, fused, truth):
    fixed, added = (single != truth) & (fused == truth), (single == truth) & (fused != truth)
    return {"fixed_fn": int((fixed & truth).sum()), "fixed_fp": int((fixed & ~truth).sum()),
            "new_fn": int((added & truth).sum()), "new_fp": int((added & ~truth).sum())}


@torch.inference_mode()
def analyze(datasets, archive, caches):
    maps = {code: np.load(OUT / item["path"], mmap_mode="r", allow_pickle=False)
            for code, item in caches.items()}
    calls = [*MODELS, *ENSEMBLES]
    image_rows, overlaps, changes, oracles = [], [], [], []
    batch_timings = defaultdict(list)
    accuracy_totals = {}
    offset = 0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for split, records in datasets.items():
        sums = torch.zeros(len(calls), 3, device="cuda", dtype=torch.float32)
        data = g9.DATASET(archive, records, 512)
        try:
            for x, target, (native,), (key,) in G4.loader(data, 1, 42):
                del x
                truth = native.astype(bool)
                require(np.all((native == 1) | (native == 0)), f"{key}: binary mask required")
                info = {"split": split, "key": key, "lesion_fraction": float(truth.mean())}
                h, w = truth.shape
                raw = {code: torch.from_numpy(np.array(mmap[offset], copy=True))[None,None].cuda()
                       for code, mmap in maps.items()}
                start, canonical_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                grid = {code: resized(z, (512,512))[0] for code, z in raw.items()}
                canonical_end.record()
                stamps = {}
                for code, members in ENSEMBLES.items():
                    voting_start, voting_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    voting_start.record()
                    grid[code] = soft_vote(torch.stack([grid[m] for m in members]))
                    voting_end.record()
                    stamps[code] = voting_start, voting_end
                for code in ENSEMBLES:
                    raw[code] = grid[code][None,None]
                canonical = torch.stack([grid[code] for code in calls])
                y = target.cuda().expand_as(canonical)
                sums += torch.stack(metrics.loss_parts(canonical, y), dim=1)
                nll = torch.nn.functional.binary_cross_entropy_with_logits(canonical, y.float(), reduction="none")
                probabilities = canonical.sigmoid().cpu().numpy()
                losses = nll.cpu().numpy()
                canonical_ms = start.elapsed_time(canonical_end)
                for code, (begin, end) in stamps.items():
                    batch_timings[code].append(canonical_ms + begin.elapsed_time(end))
                target512 = target[0].numpy().astype(bool)
                far = ~boundary(target512, 2)
                labels = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)
                components = np.bincount(labels[1].ravel(), minlength=labels[0])[1:]
                gt_edge = truth & ~metrics._erode(truth, 1)
                near_gt = cv2.dilate(gt_edge.astype(np.uint8), RADIUS_2).astype(bool)
                predictions = {}
                for i, code in enumerate(calls):
                    pred = (resized(raw[code], (h,w))[0].sigmoid() >= LOCK["threshold"]).cpu().numpy()
                    predictions[code] = pred
                    counts = boundary_counts(pred, truth, gt_edge, near_gt)
                    scores = metrics.scores(counts)
                    found = np.bincount(labels[1][pred], minlength=labels[0])[1:]
                    p, loss = probabilities[i], losses[i]
                    error_row = {}
                    for kind, error, conf in (("fp", (p >= .5) & ~target512, p),
                                               ("fn", (p < .5) & target512, 1-p)):
                        error_row[f"{kind}_bce"] = float(loss[error].sum()/loss.size)
                        error_row[f"{kind}_far_bce"] = float(loss[error & far].sum()/loss.size)
                        error_row[f"{kind}_high_far"] = int((error & far & (conf >= .9)).sum())
                    image_rows.append(dict(model=code, **info, **counts, **scores,
                                           components=len(components), missed=int((found == 0).sum()), **error_row))
                for a, b in (("E0-B","E0-A"), ("E0-B","E0-W"), ("E0-A","E0-W")):
                    for cls, result in pixel_overlap(predictions[a], predictions[b], truth).items():
                        overlaps.append(dict(pair=f"{a} / {b}", label=cls, **info, **result))
                    choice = np.where(predictions[a] == truth, predictions[a], predictions[b])
                    oracles.append(dict(pair=f"{a} / {b}", **info,
                                        **metrics.scores(metrics.counts(choice, truth))))
                for code, members in ENSEMBLES.items():
                    for member in members:
                        changes.append(dict(model=code, reference=member, **info,
                                            **changed_errors(predictions[member], predictions[code], truth)))
                offset += 1
        finally:
            data.close()
        sums = (sums/len(records)).cpu().tolist()
        accuracy_totals[split] = {code: dict(zip(("loss","bce","dice_loss"), sums[i], strict=True))
                                  for i, code in enumerate(calls)}
        G4.log(f"Replayed {split}: {len(records)} locked rows")
    cost = {"fusion_ms": {code: times for code, times in batch_timings.items()},
            "replay_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20}
    return image_rows, overlaps, changes, oracles, accuracy_totals, cost


def replay_check(comparison, images):
    evidence = {}
    for code, name in MODELS.items():
        historic = g9.READ(g9.folder(name) / FILES[1])
        row = next(r for r in comparison if r["model"] == code)
        previous = historic["best_monitor"]
        keys = {"monitor_loss": "train_monitor_loss", "val_loss": "validation_loss",
                "monitor_dice": "train_monitor_f1", "val_dice": "validation_f1",
                "monitor_iou": "train_monitor_iou", "val_iou": "validation_iou"}
        delta = {metric: abs(row[metric] - previous[original]) for metric, original in keys.items()}
        delta["val_bf1_2px"] = abs(row["val_bf1_2px"] - historic["validation"]["macro"]["bf1_2px"])
        frozen = G4.rows(g9.folder(name) / "constrained_validation_metrics.csv")
        ref = {r["key"]: tuple(int(r[k]) for k in ("tp","fp","fn","tn")) for r in frozen}
        replays = [r for r in images if r["model"] == code and r["split"] == "val"]
        require(len(replays) == len(ref) == 749 and {r["key"] for r in replays} == ref.keys(),
                f"{code}: original replay IDs differ")
        mismatches = sum(ref[r["key"]] != tuple(r[k] for k in ("tp","fp","fn","tn")) for r in replays)
        require(max(delta.values()) < 1e-5 and mismatches == 0,
                f"{code}: G4 replay differs; deltas={delta}; native count mismatches={mismatches}")
        evidence[code] = {"run": name, "absolute_delta": delta, "native_confusion_rows_exact": 749}
    return evidence


def execute():
    from .g11_reporting import export, summarize
    contexts = gpu_ready()
    cv2.setNumThreads(2)
    configs, datasets, archive, identity = inputs()
    if shutil.disk_usage(ROOT).free < 4 * 2**30:
        raise RuntimeError("Need 4 GiB for frozen logit caches")
    G4.save_json(OUT / "locked_protocol.json", {**LOCK, "single_models": MODELS, "ensembles": ENSEMBLES,
        "native_replay": "single logits direct to native GT; voting on common 512 grid, ensemble logit to native",
        "guard_reference": "E0-W", "overall_reference": "E0-B"})
    caches = {}
    for code, config in configs.items():
        G4.heartbeat(OUT, "RUNNING", "prediction_cache", model=code)
        caches[code] = predict(code, config, datasets, archive, identity, contexts)
        gc.collect()
        torch.cuda.empty_cache()
    G4.heartbeat(OUT, "RUNNING", "replay_and_complementarity")
    images, overlaps, changes, oracles, losses, cost = analyze(datasets, archive, caches)
    comparison, subgroups = summarize(images, losses, cost, caches)
    evidence = replay_check(comparison, images)
    G4.save_json(OUT / "prediction_provenance.json", {**identity, "cache": caches,
                                                     "replay_verification": evidence,
                                                     "initial_idle_streamlit_pids": contexts,
                                                     "postprocessing_cost": cost})
    export(comparison, subgroups, images, overlaps, changes, oracles, evidence, cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for lock in (OUT / "run.lock", g9.QUEUE / "queue.lock", ROOT/"runs/g8_architecture_pilot/queue.lock"):
            locks.enter_context(G4.process_lock(lock))
        locks.enter_context(g9.baseline.gpu_locks())
        try:
            G4.heartbeat(OUT, "RUNNING", "provenance")
            execute()
            G4.heartbeat(OUT, "COMPLETED", "report_ready", test_locked=True)
        except Exception as error:
            G4.heartbeat(OUT, "FAILED", "error", reason=str(error))
            traceback.print_exc()
            raise SystemExit(1) from error


if __name__ == "__main__":
    main()
