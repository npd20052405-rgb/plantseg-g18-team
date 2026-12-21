"""Single CUDA SegFormer-B0 baseline with resumable training and final Test."""
import argparse
import ctypes
from datetime import datetime
import json
import math
import msvcrt
import os
from pathlib import Path
import platform
import random
import tempfile
import time
import traceback

import cv2
import numpy as np
import torch
import transformers
from torch.nn import functional as F
from transformers import SegformerForSemanticSegmentation

from .clean_v1 import digest, output_csv, rows
from .g4_data import EXPECTED_SHA, QC, PlantDataset, benchmark, loader
from .g4_metrics import aggregate, counts, loss_parts
from .g4_reporting import report, streak

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/"configs/g4_segformer_b0.json"
WEIGHTS = ROOT/"weights/segformer-b0-ade"
RUN = ROOT/"runs/g4_segformer_b0_seed42"


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(message):
    print(f"[{stamp()}] {message}",flush=True)


def atomic(path, write):
    temporary = path.with_suffix(path.suffix+".tmp")
    write(temporary)
    # Transient readers on Windows can hold the destination briefly.
    for attempt in range(6):
        try:
            os.replace(temporary,path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.15)


def save_json(path,value):
    atomic(path,lambda f:f.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8"))


def heartbeat(path,state,phase,**data):
    save_json(path/"status.json",{"state":state,"phase":phase,"pid":os.getpid(),"updated_at":stamp(),**data})


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_config():
    config = json.loads(CONFIG.read_text(encoding="utf8"))
    if (config["seed"] != 42 or config["model"] != "SegFormer-B0 (MiT-B0)"
            or config["threshold"] != .5 or config["gap_target"] != .1):
        raise ValueError("G4 locked settings differ")
    return config


def environment(config):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for G4. No CPU training fallback.")
    if digest(WEIGHTS/"model.safetensors") != config["weights_sha256"]:
        raise ValueError("SegFormer pretrained Safetensors SHA-256 mismatch")
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    return {"python":platform.python_version(),"torch":str(torch.__version__),
            "transformers":transformers.__version__,"cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(0),
            "vram_mib":round(torch.cuda.get_device_properties(0).total_memory/2**20),
            "benchmark_sha256":EXPECTED_SHA,"config_sha256":digest(CONFIG),
            "qc_sha256":digest(ROOT/QC),"model_config_sha256":digest(WEIGHTS/"config.json"),
            "implementation_sha256":{p.name:digest(p) for p in sorted(Path(__file__).parent.glob("g4_*.py"))}}


def setup(config):
    model, info = SegformerForSemanticSegmentation.from_pretrained(
        WEIGHTS, local_files_only=True, use_safetensors=True, num_labels=1,
        classifier_dropout_prob=config["classifier_dropout"], drop_path_rate=config["drop_path"],
        ignore_mismatched_sizes=True,output_loading_info=True)
    mismatch = {r[0] for r in info["mismatched_keys"]}
    expected = {"decode_head.classifier.weight","decode_head.classifier.bias"}
    if (mismatch != expected or info["missing_keys"] or info["unexpected_keys"] or info["error_msgs"]
            or model.config.depths != [2,2,2,2] or model.config.hidden_sizes != [32,64,160,256]
            or model.decode_head.classifier.out_channels != 1):
        raise ValueError(f"Unexpected B0 pretrained architecture/load report: {info}")
    model = model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    def factor(i):
        warmup, total = config["warmup_epochs"], config["epochs"]
        if i < warmup:
            return (i+1)/warmup
        floor = config["minimum_lr"]/config["learning_rate"]
        fraction = min(1,(i-warmup)/max(1,total-warmup-1))
        return floor+(1-floor)*.5*(1+math.cos(math.pi*fraction))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    scaler = torch.amp.GradScaler("cuda",enabled=config["amp"]=="float16")
    return model,optimizer,scheduler,scaler


def resized(logits,size):
    return F.interpolate(logits.float(),size=size,mode="bilinear",align_corners=False)[:,0]


def optimize(model, optimizer, scaler, batches, config, progress=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros(3,device="cuda")
    seen = updates = 0
    window = config["batch"]*config["accumulation"]
    for step,(x,y,_,_) in enumerate(batches,1):
        x,y = x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        if (step-1)%config["accumulation"] == 0:
            denominator = min(window,len(batches.dataset)-seen)
        with torch.autocast("cuda",dtype=torch.float16,enabled=scaler.is_enabled()):
            logits = model(pixel_values=x).logits
        if logits.ndim != 4 or logits.shape[:2] != (len(x),1):
            raise ValueError(f"Bad model logits shape: {logits.shape}")
        loss,bce,dice = loss_parts(resized(logits,y.shape[-2:]),y)
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"Nonfinite optimization loss at batch {step}")
        scaler.scale(loss.sum()/denominator).backward()
        total += torch.stack([loss.detach().sum(),bce.detach().sum(),dice.detach().sum()])
        seen += len(x)
        if step%config["accumulation"] == 0 or step==len(batches):
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),config["clip_grad_norm"],
                                                   error_if_nonfinite=False)
            finite = bool(torch.isfinite(norm))
            if not finite and not scaler.is_enabled():
                raise FloatingPointError(f"Nonfinite unscaled gradient at batch {step}")
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            updates += int(finite)
            if finite and progress and (updates==1 or step%100==0 or step==len(batches)):
                progress(step,len(batches),seen,float((total[0]/seen).item()))
    if not updates:
        raise FloatingPointError("No finite optimizer update this epoch")
    return dict(zip(("loss","bce","dice"),(total/seen).tolist())), updates


@torch.inference_mode()
def evaluate(model,batches,config,boundaries=False,callback=None,details=True):
    model.eval()
    total = torch.zeros(3,device="cuda")
    records = []
    for x,y, native, keys in batches:
        x,y = x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        with torch.autocast("cuda",dtype=torch.float16,enabled=config["amp"]=="float16"):
            logits = model(pixel_values=x).logits
        current = loss_parts(resized(logits,y.shape[-2:]),y)
        if not torch.isfinite(current[0]).all():
            raise FloatingPointError("Nonfinite evaluation loss")
        total += torch.stack([p.sum() for p in current])
        result = []
        for i,(truth,key) in enumerate(zip(native,keys)):
            probability = resized(logits[i:i+1],truth.shape)[0].sigmoid()
            pred = (probability>=config["threshold"]).cpu().numpy()
            result.append({"key":key,**counts(pred,truth,boundaries)})
        records.extend(result)
        if callback:
            callback(result)
    if not details:
        return {}
    result = aggregate([{k:v for k,v in r.items() if k!="key"} for r in records])
    result.update(dict(zip(("loss","bce","dice_loss"),(total/len(records)).tolist())))
    return result


def checkpoint(model,optimizer,scheduler,scaler,identity,history,best,patience_anchor,stale,reason,peak):
    return {"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
            "scaler":scaler.state_dict(),"identity":identity,"epoch":len(history),"history":history,
            "best_epoch":best,"best_validation_dice":history[best-1]["validation_f1"] if best else None,
            "patience_anchor":patience_anchor,"stale":stale,"stop_reason":reason,"peak_mib":peak,
            "epoch_seed_rule":"42 + epoch; reset shuffle, augmentation and model RNG each epoch"}


def restore(path,model,optimizer,scheduler,scaler,identity):
    state = torch.load(path,map_location="cpu",weights_only=True)
    if state["identity"] != identity or state["epoch"] != len(state["history"]):
        raise ValueError("Resume rejected: benchmark, config, model, code or checkpoint state differs")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    return state


def smoke(config, env, data, archive):
    seed_all(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    model, optimizer, scheduler, scaler = setup(config)
    dev = [r for r in data if r["split"]=="train"]
    val = [r for r in data if r["split"]=="val"]
    # Four full microbatches exercise the production accumulation and AMP update.
    training = PlantDataset(archive,dev[:config["batch"]*config["accumulation"]],config["size"],True)
    validation = PlantDataset(archive,val[:2],config["size"])
    loss, updates = optimize(model,optimizer,scaler,loader(training,config["batch"],42),config)
    metrics = evaluate(model,loader(validation,config["batch"],42),config,boundaries=True)
    scheduler.step()
    sample = {"validation_f1":metrics["macro"]["dice"]}
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as temp:
        path = Path(temp)/"smoke.pt"
        torch.save(checkpoint(model,optimizer,scheduler,scaler,env,[sample],1,0.,0,"",0.),path)
        original_lr = optimizer.param_groups[0]["lr"]
        parameter = next(model.parameters())
        expected_parameter = parameter.detach().clone()
        with torch.no_grad():
            parameter.add_(1)
        optimizer.state.clear()
        state = restore(path,model,optimizer,scheduler,scaler,env)
        if not state["optimizer"]["state"] or state["epoch"]!=1 or optimizer.param_groups[0]["lr"]!=original_lr:
            raise ValueError("Checkpoint round-trip did not restore training state")
        torch.testing.assert_close(parameter,expected_parameter,rtol=0,atol=0)
        if not optimizer.state:
            raise ValueError("Optimizer moments missing after restoring")
        if scaler.is_enabled() and state["scaler"] != scaler.state_dict():
            raise ValueError("AMP state was not restored")
    training.close()
    validation.close()
    env["parameters"] = sum(p.numel() for p in model.parameters())
    env["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    env["pretrained_reinitialized"] = ["decode_head.classifier.weight","decode_head.classifier.bias"]
    result = dict(environment=env,optimizer_updates=updates,optimization=loss,validation=metrics,
                  checkpoint_roundtrip=True,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  train_images=len(training), validation_images=len(validation), test_images=0)
    folder = ROOT/"reports/g4"
    folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/"smoke.json",result)
    log(f"SMOKE PASSED | parameters={env['parameters']:,} | peak CUDA={result['peak_mib']:.1f} MiB")


def final_test(model, config, identity, data, archive, flagged, best_epoch):
    if (RUN/"RETIREMENT.json").exists():
        raise RuntimeError("TEST_LOCKED: the exploratory G4 run has been retired")
    frozen = torch.load(RUN/"best.pt",map_location="cpu",weights_only=True)
    if frozen["identity"] != identity or frozen["epoch"] != best_epoch:
        raise ValueError("Best checkpoint does not match final training state")
    model.load_state_dict(frozen["model"])
    path = RUN/"test_journal.json"
    best_sha = digest(RUN/"best.pt")
    journal = (json.loads(path.read_text(encoding="utf8")) if path.exists()
               else {"best_sha":best_sha,"records":[]})
    if journal["best_sha"] != best_sha:
        raise ValueError("Test results belong to a different best checkpoint")
    chosen = [r for r in data if r["split"]=="test"]
    saved = {r["key"] for r in journal["records"]}
    if len(saved)!=len(journal["records"]) or not saved <= {r["key"] for r in chosen}:
        raise ValueError("Invalid Test journal inventory")
    pending = PlantDataset(archive,[r for r in chosen if r["key"] not in saved],config["size"])

    def persist(batch):
        journal["records"].extend(batch)
        save_json(path,journal)
        n = len(journal["records"])
        if n % 100 == 0 or n == 1533:
            heartbeat(RUN,"RUNNING","test",evaluated=n,total=1533,best_epoch=best_epoch)
            log(f"Final Test {n}/1533")

    if len(pending):
        heartbeat(RUN,"RUNNING","test",evaluated=len(saved),total=1533,best_epoch=best_epoch)
        evaluate(model,loader(pending,config["batch"],42),config,boundaries=True,callback=persist,details=False)
        pending.close()
    records = journal["records"]
    if len(records)!=1533 or len({r["key"] for r in records})!=1533:
        raise ValueError("Final Test inventory did not reconcile")
    subsets = {"all":records,"unflagged":[r for r in records if r["key"] not in flagged],
               "flagged":[r for r in records if r["key"] in flagged]}
    result = {name:aggregate([{k:v for k,v in r.items() if k!="key"} for r in subset])
              for name,subset in subsets.items()}
    save_json(RUN/"test_metrics.json",result)
    return result


def train(config,env,data,archive,flagged,resume):
    seed_all(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    selected = [r for r in data if r["split"]=="train"]
    train_set = PlantDataset(archive,selected,config["size"],True)
    monitor_rows = sorted(random.Random(config["seed"]).sample(selected,config["monitor_size"]),
                          key=lambda r:r["key"])
    monitor = PlantDataset(archive,monitor_rows,config["size"])
    val = PlantDataset(archive,[r for r in data if r["split"]=="val"],config["size"])
    saved_config = RUN/"config.json"
    monitor_file = RUN/"train_monitor_ids.csv"
    monitor_ids = [{"key":r["key"]} for r in monitor_rows]
    if saved_config.exists():
        if json.loads(saved_config.read_text(encoding="utf8"))!=config:
            raise ValueError("Run configuration differs from the locked file")
    else:
        save_json(saved_config,config)
    if monitor_file.exists():
        if rows(monitor_file)!=monitor_ids:
            raise ValueError("Train-Monitor IDs differ from the frozen sample")
    else:
        atomic(monitor_file,lambda p:output_csv(p,monitor_ids))
    identity = {**env,"monitor_ids_sha256":digest(monitor_file),"pretrained_sha256":config["weights_sha256"]}
    heartbeat(RUN,"RUNNING","initializing",resuming=resume)
    model,optimizer,scheduler,scaler = setup(config)
    env["parameters"] = sum(p.numel() for p in model.parameters())
    save_json(RUN/"environment.json",env)
    last = RUN/"last.pt"
    pending_best = RUN/"pending_best.pt"
    history = []
    best_epoch = stale = 0
    anchor,peak,reason = -1.,0.,""
    if last.exists():
        if not resume:
            raise RuntimeError("Checkpoint already exists. Use the same run with --resume.")
        v = restore(last,model,optimizer,scheduler,scaler,identity)
        history,best_epoch,anchor,stale,reason,peak = (v[k] for k in
            ("history","best_epoch","patience_anchor","stale","stop_reason","peak_mib"))
        if pending_best.exists():
            pending = torch.load(pending_best,map_location="cpu",weights_only=True)
            if pending["epoch"]==best_epoch and pending["identity"]==identity:
                os.replace(pending_best,RUN/"best.pt")
        if history:
            atomic(RUN/"metrics.csv",lambda p:output_csv(p,history))
        log(f"Restored epoch {len(history)} | best epoch {best_epoch} | terminal phase={bool(reason)}")
    for epoch in range(len(history)+1,config["epochs"]+1) if not reason else ():
        started=time.perf_counter()
        e_seed = config["seed"]+epoch
        seed_all(e_seed)
        lr = optimizer.param_groups[0]["lr"]

        def progress(step, steps, seen, loss):
            heartbeat(RUN,"RUNNING","train",epoch=epoch,batches=step,batches_total=steps,
                      train_samples=seen,optimization_loss=loss,best_epoch=best_epoch)
            log(f"Epoch {epoch} train {step}/{steps} samples={seen} loss={loss:.5f} LR={lr:.8f}")

        opt,updates = optimize(model,optimizer,scaler,loader(train_set,config["batch"],e_seed),config,progress)
        heartbeat(RUN,"RUNNING","train_monitor",epoch=epoch,best_epoch=best_epoch)
        tm = evaluate(model,loader(monitor,config["batch"],e_seed),config)
        heartbeat(RUN,"RUNNING","validation",epoch=epoch,best_epoch=best_epoch)
        vp = evaluate(model,loader(val,config["batch"],e_seed),config)
        v_f1 = vp["macro"]["dice"]
        previous_best = history[best_epoch-1]["validation_f1"] if best_epoch else -1.
        improved = v_f1 > previous_best
        if improved:
            best_epoch=epoch
        if v_f1>anchor+config["min_delta"]:
            anchor,stale = v_f1,0
        else:
            stale += 1
        lg,fg = abs(tm["loss"]-vp["loss"]),abs(tm["macro"]["dice"]-v_f1)
        lp,fp = lg<config["gap_target"],fg<config["gap_target"]
        warn = []
        if len(history)>=3:
            old=history[-3]
            if tm["loss"]<old["train_monitor_loss"] and vp["loss"]>old["validation_loss"]:
                warn.append("train_loss_down_val_loss_up")
            if tm["macro"]["dice"]>old["train_monitor_f1"] and v_f1<=old["validation_f1"]:
                warn.append("train_f1_up_val_f1_stalled")
            if lg>old["loss_gap"]+.02 or fg>old["f1_gap"]+.02:
                warn.append("gap_increasing")
            if v_f1<history[-1]["validation_f1"]<history[-2]["validation_f1"]<old["validation_f1"]:
                warn.append("validation_f1_down_three_epochs")
        row = {"epoch":epoch,"optimization_loss":opt["loss"],"optimization_bce":opt["bce"],
               "optimization_dice":opt["dice"],"train_monitor_loss":tm["loss"],
               "train_monitor_bce":tm["bce"],"train_monitor_dice":tm["dice_loss"],
               "validation_loss":vp["loss"],"validation_bce":vp["bce"],"validation_dice":vp["dice_loss"],
               "train_monitor_f1":tm["macro"]["dice"],"validation_f1":v_f1,
               "train_monitor_iou":tm["macro"]["iou"],"validation_iou":vp["macro"]["iou"],
               "loss_gap":lg,"f1_gap":fg,"loss_gap_pass":lp,"f1_gap_pass":fp,"both_gap_pass":lp and fp,
               "lr":lr,"duration_s":time.perf_counter()-started,"best_validation_f1":max(previous_best,v_f1),
               "optimizer_updates":updates,"overfit_warning":"|".join(warn)}
        history.append(row)
        scheduler.step()
        peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
        reason = "early_stopping" if stale>=config["patience"] else "max_epochs" if epoch==config["epochs"] else ""
        state = checkpoint(model,optimizer,scheduler,scaler,identity,history,best_epoch,anchor,stale,reason,peak)
        if improved:
            atomic(pending_best,lambda p:torch.save(
                {"identity":identity,"epoch":epoch,"model":model.state_dict(),"validation_dice":v_f1},p))
        atomic(last,lambda p:torch.save(state,p))
        if improved:
            os.replace(pending_best,RUN/"best.pt")
        del state
        atomic(RUN/"metrics.csv",lambda p:output_csv(p,history))
        log(f"Epoch {epoch} | val Dice={v_f1:.6f} loss={vp['loss']:.6f} gaps={lg:.6f}/{fg:.6f} "
            f"best={best_epoch} streak={streak(history)} warnings={warn}")
        if reason:
            break
    for dataset in (train_set,monitor,val):
        dataset.close()
    best = history[best_epoch-1]
    save_json(RUN/"best_validation.json",best)
    test = final_test(model,config,identity,data,archive,flagged,best_epoch)
    report(RUN,history,best_epoch,config,env,test,reason,max(peak,torch.cuda.max_memory_allocated()/2**20))
    heartbeat(RUN,"COMPLETED","done",last_epoch=len(history),best_epoch=best_epoch,stop_reason=reason,
              gap_status="GAP_TARGET_MET" if best["both_gap_pass"] else "GAP_TARGET_NOT_MET")
    log("G4 completed. See REPORT.md and test_metrics.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--train",action="store_true")
    mode.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if not args.smoke and (RUN/"RETIREMENT.json").exists():
        raise SystemExit("EXPLORATORY_RETIRED: use the Train/Validation-only G4 V2 queue.")
    if args.smoke:
        conf=read_config()
        smoke(conf,environment(conf),*benchmark(ROOT)[:2])
        return
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"process.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise SystemExit("G4 already active. A second process was rejected.") from exc
        status=RUN/"status.json"
        if status.exists():
            if json.loads(status.read_text(encoding="utf8"))["state"]=="COMPLETED":
                raise SystemExit("G4 already completed. No retraining or repeated Test.")
            if not args.resume:
                raise SystemExit("G4 already started. Use --resume on the same run.")
        if args.resume and not status.exists():
            raise SystemExit("No G4 run to resume.")
        power=ctypes.windll.kernel32.SetThreadExecutionState
        previous=power(0x80000001)
        try:
            heartbeat(RUN,"RUNNING","preflight")
            conf=read_config()
            env=environment(conf)
            data,archive,flagged=benchmark(ROOT)
            log(f"Verified benchmark: train=4442 val=749 test=1533 | GPU={env['gpu']} | seed=42")
            train(conf,env,data,archive,flagged,args.resume)
        except (Exception,KeyboardInterrupt):
            log("RUN INTERRUPTED")
            traceback.print_exc()
            heartbeat(RUN,"INTERRUPTED","error")
            raise
        finally:
            if previous:
                power(0x80000000)
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


if __name__=="__main__":
    main()
