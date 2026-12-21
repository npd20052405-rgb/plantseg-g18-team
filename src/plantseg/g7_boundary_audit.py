"""Replay only P0 EMA epochs 3 and 28 on frozen Monitor and Validation."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from . import g7_boundary_stats as stats
from . import g7_consistency_pilot as pilot
from .g4_data import MEAN, STD
from .g4_metrics import counts, loss_parts, scores
from .g4_train import resized

v3 = pilot.v3
ROOT = pilot.ROOT
P0 = pilot.RUN/"P0"
OUT = ROOT/"reports/g7_3_boundary_diagnosis"
MONITOR = pilot.RUN/"train_monitor_ids.csv"
CHECKPOINTS = {3: ("constrained", "best_gap_constrained.pt"),
               28: ("unconstrained", "best_val_dice.pt")}
TOL = 1e-5
require, rows, read, digest = pilot.require, pilot.rows, pilot.read, pilot.digest


def verify():
    dev, archive, validation, analysis = pilot.inputs(check_archive=True)
    config = read(P0/"config.json")
    meta = read(P0/"run_metadata.json")
    identity = meta["identity"]
    comparison = read(P0/"checkpoint_comparison.json")
    proof = read(pilot.RUN/"preflight.json")
    require(proof["state"] == "PASSED" and config == meta["config"] == identity["pilot_spec"] == proof["config"]["P0"]
            and comparison["test_locked"] and meta["test_locked"] and identity["id"] == "P0"
            and identity["benchmark"] == v3.EXPECTED_SHA
            and config["size"] == 512 and config["threshold"] == .5 and config["seed"] == 42
            and config["evaluation_weights"] == "ema" and config["batch"] == 2
            and config["amp"] == "float16", "Frozen P0 configuration differs")
    require(identity["pilot_code"] == pilot.code_fingerprints()
            and all(digest(ROOT/"src/plantseg"/name) == hash_ for name, hash_ in identity["code"].items())
            and identity["architecture_config"] == digest((ROOT/config["weights"]).parent/"config.json"),
            "Source or architecture provenance differs")
    baseline = read(ROOT/"reports/g4v3/B04.json")["identity"]
    require(proof["b04_identity"] == baseline and all(identity[k] == v for k,v in baseline.items() if k != "id")
            and identity["initial_student_sha256"] == proof["initial_student_sha256"], "Pretrained provenance differs")
    require(digest(MONITOR) == analysis["monitor_sha256"], "Monitor ID order differs")
    index = {r["key"]: r for r in dev}
    monitor = [index[r["key"]] for r in rows(MONITOR)]
    val = [r for r in dev if r["split"] == "val"]
    require(len({r["key"] for r in monitor}) == 512 and all(r["split"] == "train" for r in monitor)
            and len(val) == len(validation) == 749, "Replay split counts differ")
    for epoch, (policy, name) in CHECKPOINTS.items():
        selected = comparison["best_eligible_epoch" if epoch == 3 else "best_epoch"]
        require(epoch == selected and digest(P0/name) == comparison["checkpoint_sha256"][policy],
                f"P0 checkpoint hash or epoch differs for {epoch}")
        saved = rows(P0/f"{policy}_validation_metrics.csv")
        require([r["key"] for r in saved] == [r["key"] for r in val], "Historical Validation ID order differs")
    return config, identity, comparison, archive, {"monitor": monitor, "val": val}


def load_ema(epoch, config, identity, expected):
    policy, name = CHECKPOINTS[epoch]
    ckpt = torch.load(P0/name, map_location="cpu", weights_only=True, mmap=True)
    evaluation = read(P0/f"{policy}_validation_summary.json")
    require(ckpt["epoch"] == evaluation["best_epoch"] == epoch
            and ckpt["identity"] == {**identity,"monitor":digest(MONITOR)}
            and evaluation["evaluation_weights"] == "ema" and evaluation["id"] == "P0",
            f"Checkpoint metadata mismatch at epoch {epoch}")
    require(abs(float(expected["validation_loss"])-evaluation["validation"]["loss"]) < TOL,
            f"Historical Validation replay mismatch at epoch {epoch}")
    architecture = SegformerConfig.from_json_file((ROOT/config["weights"]).parent/"config.json")
    architecture.num_labels = 1
    model = SegformerForSemanticSegmentation(architecture)
    model.load_state_dict({k.removeprefix("ema."): v for k,v in ckpt["model"].items() if k.startswith("ema.")},
                          strict=True)
    require(sum(p.numel() for p in model.parameters()) == 27347393, "Unexpected EMA model size")
    return model.eval()


def thumbnail(x, p, y, key):
    rgb = np.clip((x.numpy()*np.asarray(STD) + np.asarray(MEAN))*255,0,255).astype(np.uint8).transpose(1,2,0)
    pred = p >= .5
    error = rgb.copy()
    error[pred & ~y] = (250,80,65)
    error[y & ~pred] = (75,150,255)
    near = rgb.copy()
    near[stats.boundary(pred,2)] = (255,220,50)
    panels = [rgb, y.astype(np.uint8)*255, np.uint8(p*255), near, error]
    image = Image.new("RGB",(5*160,194),"white")
    draw = ImageDraw.Draw(image)
    draw.text((3,2),key,fill="black")
    for i,(panel,label) in enumerate(zip(panels,("RGB","GT","Sigmoid","Pred boundary","FP red / FN blue"))):
        image.paste(Image.fromarray(panel).resize((160,160),Image.Resampling.NEAREST),(i*160,17))
        draw.text((i*160+2,179),label,fill="black")
    return image


@torch.inference_mode()
def replay(model, archive, records, config, epoch, split, bce_before):
    dataset = v3.DevelopmentDataset(archive, records, 512)
    data, region, cal, residual, match = [], [], [], [], []
    keys = []
    gallery = {}
    sums = torch.zeros(3, device="cuda")
    try:
        for x,y,native,batch_keys in v3.loader(dataset, config["batch"],42):
            target = y.cuda(non_blocking=True)
            with torch.autocast("cuda",dtype=torch.float16):
                logits = model(pixel_values=x.cuda(non_blocking=True)).logits
            grid = resized(logits,(512,512))
            losses = loss_parts(grid,target)
            sums += torch.stack([p.sum() for p in losses])
            parts = torch.stack(losses, dim=1).cpu().numpy()
            probs = grid.sigmoid().cpu().numpy()
            nll = F.binary_cross_entropy_with_logits(grid, target.float(), reduction="none").cpu().numpy()
            for i,key in enumerate(batch_keys):
                require(key == records[len(keys)]["key"], "Replay image order differs")
                mask = y[i].numpy().astype(bool)
                truth = native[i]
                native_pred = (resized(logits[i:i+1],truth.shape)[0].sigmoid()>=.5).cpu().numpy()
                native_scores = scores(counts(native_pred,truth))
                fraction = float(np.mean(truth))
                components = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)[0]-1
                a,b,c,d = stats.summarize(probs[i],mask,nll[i])
                require(np.isfinite(a).all() and abs(a[:4,:,1].sum()/mask.size-parts[i,1]) < 1e-5,
                        f"BCE pixels do not reconcile for {key}")
                keys.append(key)
                data.append([*parts[i], native_scores["dice"], native_scores["iou"],fraction, components])
                region.append(a)
                cal.append(b)
                residual.append(c)
                match.append(d)
                if epoch == 28 and split == "val":
                    group = int(np.searchsorted([.01,.05,.10],fraction,side="right"))
                    growth = parts[i,1]-bce_before[key]
                    if group not in gallery or growth > gallery[group][0]:
                        gallery[group] = growth, thumbnail(x[i],probs[i],mask,key)
            if len(keys) <= 2 or len(keys) % 128 == 0:
                v3.heartbeat(OUT,"RUNNING","inference",epoch=epoch,split=split,seen=len(keys),
                             total=len(records),test_locked=True)
        require(len(keys)==len(records), "Replay image count differs")
    finally:
        dataset.close()
    for group, (_,image) in gallery.items():
        image.save(OUT/f"validation_S{group+1}_largest_BCE_increase.png")
    return dict(keys=keys, images=data, region=region, calibration=cal, r=residual, match=match,
                loss_mean=(sums/len(keys)).cpu().numpy())


def validation_check(result, history, split):
    prefix = "train_monitor" if split == "monitor" else "validation"
    expected = np.array([float(history[prefix + suffix]) for suffix in ("_loss","_bce","_soft_dice_loss",
                                                                       "_f1","_iou")])
    replayed = np.r_[result["loss_mean"], np.asarray(result["images"])[:,3:5].mean(0)]
    delta = replayed-expected
    return {"pass": bool(np.isfinite(delta).all() and np.max(np.abs(delta)) < TOL),
            "history":expected.tolist(),"replay":replayed.tolist(),"delta":delta.tolist()}


def run():
    stats.self_check()
    config, identity, comparison, archive, splits = verify()
    require(torch.cuda.is_available() and torch.__version__ == identity["torch"]
            and torch.cuda.get_device_name() == identity["gpu"], "CUDA replay environment differs")
    require(v3.transformers.__version__ == identity["transformers"] and torch.version.cuda == identity["cuda"],
            "Model runtime version differs")
    cv2.setNumThreads(1)
    history = {int(r["epoch"]): r for r in rows(P0/"history.csv")}
    report = {}
    checks = {}
    signature = sha256((digest(Path(__file__)) + digest(Path(stats.__file__)) +
                        digest(P0/"checkpoint_comparison.json") + digest(P0/"history.csv") +
                        digest(MONITOR) + identity["benchmark"]).encode()).hexdigest()
    for epoch in CHECKPOINTS:
        model = None
        for split,records in splits.items():
            cache = OUT/f"epoch{epoch}_{split}.npz"
            if cache.exists():
                with np.load(cache,allow_pickle=False) as stored:
                    result = dict(stored)
                if result["signature"].item() != signature:
                    result = None
            else:
                result = None
            if result is None:
                if model is None:
                    model = load_ema(epoch,config,identity,history[epoch]).cuda()
                bce_before = {}
                if epoch == 28 and split == "val":
                    first = report[(3,"val")]
                    bce_before = dict(zip(first["keys"],first["images"][:,1]))
                result = {k:np.asarray(v) for k,v in replay(model,archive,records,config,epoch,split,bce_before).items()}
                result["signature"] = np.asarray(signature)
                def save_npz(temp):
                    with temp.open("wb") as stream:
                        np.savez_compressed(stream, **result)
                v3.atomic(cache,save_npz)
            require(result["keys"].tolist() == [r["key"] for r in records], "Cached image IDs differ")
            if split == "val":
                area = result["images"][:,5]
                strata = np.bincount(np.searchsorted([.01,.05,.10],area,side="right"), minlength=4)
                require(strata.tolist() == [28,145,127,449], "Validation area groups differ from G5")
            check = validation_check(result, history[epoch], split)
            checks[f"{epoch}_{split}"] = check
            v3.save_json(OUT/"replay_verification.json", checks)
            require(check["pass"], f"Historical loss or Dice/IoU replay differs at {epoch} {split}: {check['delta']}")
            report[epoch,split] = result
            v3.log(f"PASS epoch {epoch}, {split}, {len(records)} images; max replay difference "
                   f"{max(abs(d) for d in check['delta']):.3g}")
        del model
    from .g7_boundary_report import export
    export(OUT, report, checks, comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--preflight",action="store_true", help="Verify both EMA files on CPU without inference")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.smoke:
        stats.self_check()
        print("Statistics self-check PASS")
        return
    if args.preflight:
        stats.self_check()
        config, identity, _, _, _ = verify()
        history = {int(r["epoch"]): r for r in rows(P0/"history.csv")}
        for epoch in CHECKPOINTS:
            load_ema(epoch,config,identity,history[epoch])
            v3.log(f"Epoch {epoch}: EMA weights and provenance PASS")
        return
    with v3.process_lock(OUT/"diagnosis.lock"), v3.process_lock(pilot.RUN/"queue.lock"), pilot.reference.gpu.gpu_locks():
        v3.heartbeat(OUT,"RUNNING","verify_provenance",test_locked=True)
        try:
            run()
        except Exception as error:
            v3.heartbeat(OUT,"FAILED","diagnosis",error=str(error),test_locked=True)
            raise
        v3.heartbeat(OUT,"COMPLETED","report_ready",test_locked=True)


if __name__ == "__main__":
    main()
