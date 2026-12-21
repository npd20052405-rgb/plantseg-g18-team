"""G4 V3 training, smoke testing and serial development queue. No Test evaluation."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import ctypes
import json
import math
import msvcrt
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import cv2
import torch
import transformers
from transformers import SegformerForSemanticSegmentation

from .clean_v1 import AUDIT, OUT, digest, output_csv, rows
from .g4_data import EXPECTED_SHA, PlantDataset, benchmark, loader
from .g4_metrics import scores
from .g4_reporting import streak
from .g4_train import ROOT, atomic, checkpoint, evaluate, heartbeat, log, optimize, restore, save_json, seed_all

DIRECTORY = ROOT/"runs/g4_baseline_v3"
CONFIG = ROOT/"configs/g4_baseline_v3.json"
SMOKES = ROOT/"reports/g4v3"


class DevelopmentDataset(PlantDataset):
    def __init__(self, archive, records, size, training=False):
        if any(r["split"] not in {"train","val"} for r in records):
            raise ValueError("TEST_LOCKED: G4 V3 accepts only Train/Validation")
        super().__init__(archive,records,size,training)


class SMPAdapter(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, pixel_values):
        return SimpleNamespace(logits=self.net(pixel_values))


def settings():
    spec = json.loads(CONFIG.read_text(encoding="utf8"))
    if spec["common"]["seed"] != 42 or spec["common"]["threshold"] != .5:
        raise ValueError("G4 V3 frozen seed/threshold changed")
    return spec


def configuration(spec, model_id):
    return {**spec["common"], **spec["models"][model_id], "id":model_id,
            "config_sha256":digest(CONFIG),"benchmark_sha256":EXPECTED_SHA}


def dev_data(check_raw):
    inventory,archive,_ = benchmark(ROOT,check_raw=check_raw)
    return [r for r in inventory if r["split"] in {"train","val"}],archive


def profiles(data):
    keys = {r["key"] for r in data}
    geometry = {r["key"]: r for r in rows(ROOT/AUDIT/"mask_components_full.csv") if r["key"] in keys}
    metadata = {r["key"]: r for r in rows(ROOT/OUT/"all_images.csv") if r["key"] in keys}
    return {k: {"lesion_fraction":float(geometry[k]["lesion_fraction"]),
                "plant_disease":metadata[k]["plant_disease"], "source":metadata[k]["source_host"]} for k in keys}


def choose_monitor(train, attrs, n, seed):
    if not 0<n<=len(train) or any(r["split"]!="train" for r in train):
        raise ValueError("Train-Monitor must be sampled only from Train")
    top = {host for host,_ in Counter(attrs[r["key"]]["source"] for r in train).most_common(6)}
    strata = defaultdict(list)
    for r in sorted(train,key=lambda row:row["key"]):
        profile = attrs[r["key"]]
        fraction = profile["lesion_fraction"]
        bin_id = sum(fraction>=q for q in (.01,.05,.20,.65))
        host = profile["source"] if profile["source"] in top else "other"
        strata[bin_id,host].append(r)
    rng = random.Random(seed)
    ranked = sorted(strata,key=lambda k:(-(n*len(strata[k])%len(train)),k))
    counts = {k:n*len(v)//len(train) for k,v in strata.items()}
    for key in ranked[:n-sum(counts.values())]:
        counts[key]+=1
    result = [r for key in sorted(strata) for r in rng.sample(strata[key],counts[key])]
    return sorted(result,key=lambda r:r["key"])


def identity(config):
    path = ROOT/config["weights"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. No CPU training.")
    if digest(path) != config["weights_sha256"]:
        raise ValueError(f"Pretrained weight hash mismatch: {path}")
    return {"benchmark":EXPECTED_SHA,"config":config["config_sha256"],"id":config["id"],
            "weights":config["weights_sha256"],"torch":str(torch.__version__),"cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(),"python":sys.version.split()[0],"transformers":transformers.__version__,
            "architecture_config":digest(path.parent/"config.json") if config["family"]=="segformer" else "smp-0.5.0",
            "code":{n:digest(Path(__file__).with_name(n)) for n in (
                "g4v3.py","g4_data.py","g4_metrics.py","g4_train.py","g4_reporting.py")}}


def setup(config):
    path = ROOT/config["weights"]
    if config["family"]=="segformer":
        net, info = SegformerForSemanticSegmentation.from_pretrained(path.parent,
            local_files_only=True,use_safetensors=path.suffix==".safetensors",num_labels=1,
            ignore_mismatched_sizes=True,output_loading_info=True)
        if ({x[0] for x in info["mismatched_keys"]} !=
                {"decode_head.classifier.weight","decode_head.classifier.bias"}
                or info["missing_keys"] or info["unexpected_keys"] or info["error_msgs"]
                or net.config.depths!=config["depths"] or net.config.hidden_sizes!=[32,64,160,256]
                   and config["id"]=="B01"
                or net.config.hidden_sizes!=[64,128,320,512] and config["id"]=="B04"):
            raise ValueError("SegFormer pretrained architecture/head differs from locked config")
    else:
        import segmentation_models_pytorch as smp
        if smp.__version__!="0.5.0":
            raise ValueError("Unexpected SMP version")
        factory = {"unet":smp.Unet,"deeplabv3plus":smp.DeepLabV3Plus}[config["family"]]
        kwargs = {"encoder_output_stride":16} if config["family"]=="deeplabv3plus" else {}
        net = factory(encoder_name="resnet50",encoder_weights=None,classes=1,**kwargs)
        state = torch.load(path,map_location="cpu",weights_only=True)
        state = {k:v for k,v in state.items() if not k.startswith("fc.")}
        net.encoder.load_state_dict(state,strict=True)
        net = SMPAdapter(net)
    net = net.cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
    def schedule(i):
        warm = config["warmup"]
        if i<warm:
            return (i+1)/warm
        phase = min(1,(i-warm)/max(1,config["epochs"]-1-warm))
        floor = config["min_lr"]/config["lr"]
        return floor+(1-floor)*(1+math.cos(math.pi*phase))/2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    scaler = torch.amp.GradScaler("cuda",init_scale=4096)
    return net,optimizer,scheduler,scaler


def smoke(config,data,archive):
    seed_all(42)
    provenance = identity(config)
    attrs = profiles(data)
    monitor_rows = choose_monitor([r for r in data if r["split"]=="train"], attrs,
                                  config["monitor_size"],42)
    if rows(ROOT/"runs/g4_baseline_v2/train_monitor_ids.csv") != [{"key":r["key"]} for r in monitor_rows]:
        raise ValueError("V3 smoke: frozen Train-Monitor IDs differ")
    torch.cuda.reset_peak_memory_stats()
    model,opt,scheduler,scaler = setup(config)
    batch = config["batch"]
    targets = [r for r in data if r["split"]=="train"][:batch*config["accumulation"]]
    training = DevelopmentDataset(archive,targets,config["size"],True)
    validation = DevelopmentDataset(archive,[r for r in data if r["split"]=="val"][:2],config["size"])
    loss,updates = optimize(model,opt,scaler,loader(training,batch,42),config)
    validation_result = evaluate(model,loader(validation,batch,42),config,boundaries=True)
    scheduler.step()
    with tempfile.TemporaryDirectory(dir=DIRECTORY) as directory:
        path=Path(directory)/"smoke.pt"
        state=checkpoint(model,opt,scheduler,scaler,provenance,[{"validation_f1":validation_result["macro"]["dice"]}],
                         1,0.,0,"",0.)
        torch.save(state,path)
        param=next(model.parameters())
        value=param.detach().clone()
        with torch.no_grad():
            param.add_(1)
        opt.state.clear()
        restore(path,model,opt,scheduler,scaler,provenance)
        torch.testing.assert_close(param,value,rtol=0,atol=0)
        if not opt.state or scaler.state_dict()!=state["scaler"] or scheduler.state_dict()!=state["scheduler"]:
            raise ValueError("Smoke optimizer/scaler/scheduler did not round-trip")
    training.close()
    validation.close()
    result={"status":"READY","identity":provenance,"parameters":sum(p.numel() for p in model.parameters()),
            "trainable":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "peak_cuda_mib":torch.cuda.max_memory_allocated()/2**20,
            "updates":updates,"train_samples":len(training),"validation_samples":len(validation),
            "checkpoint_roundtrip":True,"loss":loss,"test_locked":True}
    save_json(SMOKES/(config["id"]+".json"),result)
    log(f"{config['id']} smoke READY | peak {result['peak_cuda_mib']:.0f} MiB")


@contextmanager
def process_lock(path):
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Another G4 V3 queue or worker owns this run") from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def saved_json(path, fallback=None):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else fallback


def region_scores(record):
    pred = scores(record)
    tn,fp,fn = (record[k] for k in ("tn","fp","fn"))
    pred["background_iou"] = tn/(tn+fp+fn) if tn+fp+fn else 1.
    return pred


@torch.inference_mode()
def latency(model, validation, config):
    model.eval()
    samples = DevelopmentDataset(validation.path,validation.records[:25],config["size"])
    timings=[]
    for i,(x,_,_,_) in enumerate(loader(samples,1,42)):
        x=x.cuda()
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        with torch.autocast("cuda",dtype=torch.float16):
            model(pixel_values=x)
        end.record()
        end.synchronize()
        if i>=5:
            timings.append(begin.elapsed_time(end))
    samples.close()
    return {"median_ms":sorted(timings)[len(timings)//2],"mean_ms":sum(timings)/len(timings),
            "samples":len(timings),"unit":"CUDA fp16 forward, batch 1; excludes transfer, preprocessing and metrics"}


def finish_one(model, val, config, path, ident, state, attrs, filename, label, epoch):
    best_epoch = epoch
    best = torch.load(path/filename,map_location="cpu",weights_only=True)
    if best["identity"]!=ident or best["epoch"]!=best_epoch:
        raise ValueError("Best checkpoint does not match final epoch history")
    model.load_state_dict(best["model"])
    records=[]
    result = evaluate(model,loader(val,config["batch"],42),config,boundaries=True,
                      callback=records.extend)
    if len(records)!=749 or len({r["key"] for r in records})!=749:
        raise ValueError("Validation report has missing or duplicate images")
    per_image = [{**r,**attrs[r["key"]],**region_scores({k:v for k,v in r.items() if k!="key"})}
                 for r in records]
    atomic(path/(label+"_validation_metrics.csv"),lambda f:output_csv(f,per_image))
    total=Counter()
    for r in records:
        total.update({k:v for k,v in r.items() if k!="key"})
    result["confusion"]={k:total[k] for k in ("tp","fp","fn","tn")}
    result["macro"]["background_iou"]=sum(r["background_iou"] for r in per_image)/len(per_image)
    result["micro"]["background_iou"]=region_scores(total)["background_iou"]
    best_log=state["history"][best_epoch-1]
    elapsed=sum(r["duration_s"] for r in state["history"])
    report={"id":config["id"],"model":config["name"],"seed":42,"best_epoch":best_epoch,
            "epochs":state["epoch"],"validation":result,"best_monitor":best_log,
            "gap_status":"GAP_TARGET_MET" if best_log["both_gap_pass"] else "GAP_TARGET_NOT_MET",
            "gap_streak":streak(state["history"]),"parameters":sum(p.numel() for p in model.parameters()),
            "trainable":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "peak_cuda_mib":max(state["peak_mib"],torch.cuda.max_memory_allocated()/2**20),
            "training_seconds":elapsed,"latency":latency(model,val,config),
            "flops":None,"test_locked":True,"stop_reason":state["stop_reason"],
            "overfit_warning_epochs":sum(bool(r["overfit_warning"]) for r in state["history"])}
    save_json(path/(label+"_validation_summary.json"),report)
    return report


def finish(model,val,config,path,ident,state,attrs):
    best,eligible=selected_epochs(state["history"])
    ordinary=finish_one(model,val,config,path,ident,state,attrs,
                        "best_val_dice.pt","unconstrained",best)
    primary=None
    if eligible:
        primary=finish_one(model,val,config,path,ident,state,attrs,
                           "best_gap_constrained.pt","constrained",eligible)
    result={"id":config["id"],"name":config["name"],"seed":42,
            "best_unconstrained_epoch":best,"best_eligible_epoch":eligible,
            "unconstrained":ordinary,"constrained":primary,
            "selection_status":"ELIGIBLE_CHECKPOINT" if eligible else "NO_ELIGIBLE_CHECKPOINT",
            "validation_dice_drop":(ordinary["validation"]["macro"]["dice"] -
                                    primary["validation"]["macro"]["dice"]) if primary else None}
    save_json(path/"checkpoint_comparison.json",result)
    if primary:
        save_json(path/"validation_summary.json",primary)
    heartbeat(path,"COMPLETED","validation_done",best_epoch=best,best_eligible_epoch=eligible,
              selection_status=result["selection_status"])


def selected_epochs(history):
    best = eligible = 0
    for i, row in enumerate(history, 1):
        if not best or row["validation_f1"] > history[best-1]["validation_f1"]:
            best = i
        if (row["loss_gap"] < .1 and row["f1_gap"] < .1
                and (not eligible or row["validation_f1"] > history[eligible-1]["validation_f1"])):
            eligible = i
    return best, eligible


def commit_checkpoints(path, state, model, ident, changed):
    for filename in changed:
        atomic(path/("pending_"+filename), lambda f: torch.save(
            {"identity":ident,"epoch":state["epoch"],"model":model.state_dict()},f))
    atomic(path/"last.pt", lambda f: torch.save(state,f))
    recover_pending(path,state)


def recover_pending(path, state):
    best, eligible = selected_epochs(state["history"])
    for filename, epoch in (("best_val_dice.pt",best),("best_gap_constrained.pt",eligible)):
        pending = path/("pending_"+filename)
        if pending.exists():
            candidate=torch.load(pending,map_location="cpu",weights_only=True)
            if candidate["epoch"] == epoch and candidate["identity"] == state["identity"]:
                os.replace(pending,path/filename)
    if not eligible and (path/"best_gap_constrained.pt").exists():
        raise ValueError("Constrained checkpoint exists without any eligible epoch")


def run_training(config, data, archive, path):
    seed_all(42)
    attrs = profiles(data)
    dev=[r for r in data if r["split"]=="train"]
    train=DevelopmentDataset(archive,dev,config["size"],True)
    monitor=DevelopmentDataset(archive,choose_monitor(dev,attrs,config["monitor_size"],42),config["size"])
    val=DevelopmentDataset(archive,[r for r in data if r["split"]=="val"],config["size"])
    shared=DIRECTORY/"train_monitor_ids.csv"
    monitor_ids=[{"key":r["key"]} for r in monitor.records]
    source_monitor=ROOT/"runs/g4_baseline_v2/train_monitor_ids.csv"
    if rows(source_monitor)!=monitor_ids:
        raise ValueError("V3 must use exactly the frozen V2 Train-Monitor IDs")
    if shared.exists() and rows(shared)!=monitor_ids:
        raise ValueError("Shared Train-Monitor IDs changed")
    if not shared.exists():
        atomic(shared,lambda f:output_csv(f,monitor_ids))
    ident={**identity(config),"monitor":digest(shared)}
    if saved_json(path/"config.json",config) != config:
        raise ValueError("Frozen run config changed")
    save_json(path/"config.json",config)
    torch.cuda.reset_peak_memory_stats()
    model,opt,scheduler,scaler=setup(config)
    last,pending=path/"last.pt",path/"pending_best.pt"
    history,best,anchor,stale,reason,peak=[],0,-1.,0,"",0.
    if last.exists():
        state=restore(last,model,opt,scheduler,scaler,ident)
        history,best,anchor,stale,reason,peak=(state[k] for k in (
            "history","best_epoch","patience_anchor","stale","stop_reason","peak_mib"))
        recover_pending(path,state)
        if history:
            atomic(path/"training.csv",lambda f:output_csv(f,history))
        log(f"{config['id']} resumes at epoch {len(history)+1}, terminal phase={bool(reason)}")
    for epoch in range(len(history)+1,config["epochs"]+1) if not reason else ():
        if (DIRECTORY/"STOP").exists():
            heartbeat(path,"INTERRUPTED","safe_stop",epoch=len(history))
            return
        start=time.perf_counter()
        seed=42+epoch
        seed_all(seed)
        lr=opt.param_groups[0]["lr"]
        def progress(step,total,seen,loss):
            heartbeat(path,"RUNNING","training",epoch=epoch,batch=step,total_batches=total,samples=seen)
            log(f"{config['id']} epoch {epoch} batch {step}/{total} loss={loss:.5f}")
        train_loss,updates=optimize(model,opt,scaler,loader(train,config["batch"],seed),config,progress)
        heartbeat(path,"RUNNING","train_monitor",epoch=epoch)
        tm=evaluate(model,loader(monitor,config["batch"],seed),config)
        heartbeat(path,"RUNNING","validation",epoch=epoch)
        vp=evaluate(model,loader(val,config["batch"],seed),config)
        current=vp["macro"]["dice"]
        improve=not best or current>history[best-1]["validation_f1"]
        if improve:
            best=epoch
        if current>anchor+config["min_delta"]:
            anchor,stale=current,0
        else:
            stale+=1
        loss_gap=abs(tm["loss"]-vp["loss"])
        f1_gap=abs(tm["macro"]["dice"]-current)
        loss_ok,f1_ok=loss_gap<.1,f1_gap<.1
        warning=""
        if len(history)>=3:
            ref=history[-3]
            signals=[]
            if tm["loss"]<ref["train_monitor_loss"] and vp["loss"]>ref["validation_loss"]:
                signals.append("train_loss_down_validation_loss_up")
            if tm["macro"]["dice"]>ref["train_monitor_f1"] and current<=ref["validation_f1"]:
                signals.append("train_f1_up_validation_f1_stalled")
            if loss_gap>ref["loss_gap"]+.02 or f1_gap>ref["f1_gap"]+.02:
                signals.append("gap_growing")
            warning="|".join(signals)
        row={"epoch":epoch,"optimization_loss":train_loss["loss"],"optimization_bce":train_loss["bce"],
             "optimization_dice":train_loss["dice"],"train_monitor_loss":tm["loss"],"validation_loss":vp["loss"],
             "train_monitor_f1":tm["macro"]["dice"],"validation_f1":current,
             "train_monitor_iou":tm["macro"]["iou"],"validation_iou":vp["macro"]["iou"],
             "train_monitor_miou":tm["macro"]["miou"],"validation_miou":vp["macro"]["miou"],
             "loss_gap":loss_gap,"f1_gap":f1_gap,"loss_gap_pass":loss_ok,"f1_gap_pass":f1_ok,
             "both_gap_pass":loss_ok and f1_ok,"lr":lr,"duration_s":time.perf_counter()-start,
             "stale":stale,"best_epoch":best,"optimizer_updates":updates,"overfit_warning":warning}
        history.append(row)
        scheduler.step()
        peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
        reason="early_stopping" if stale>=config["patience"] else "max_epochs" if epoch==config["epochs"] else ""
        state=checkpoint(model,opt,scheduler,scaler,ident,history,best,anchor,stale,reason,peak)
        old_best,old_eligible=selected_epochs(history[:-1])
        new_best,new_eligible=selected_epochs(history)
        history[-1]["eligibility_flag"]=loss_ok and f1_ok
        history[-1]["best_unconstrained_epoch"]=new_best
        history[-1]["best_eligible_epoch"]=new_eligible
        state["best_eligible_epoch"]=new_eligible
        changed=[]
        if new_best != old_best:
            changed.append("best_val_dice.pt")
        if new_eligible != old_eligible:
            changed.append("best_gap_constrained.pt")
        commit_checkpoints(path,state,model,ident,changed)
        atomic(path/"training.csv",lambda f:output_csv(f,history))
        log(f"{config['id']} epoch {epoch} Val Dice {current:.5f} gaps {loss_gap:.5f}/{f1_gap:.5f}; {warning}")
        if reason:
            break
    train.close()
    monitor.close()
    if (DIRECTORY/"STOP").exists():
        heartbeat(path,"INTERRUPTED","safe_stop",epoch=len(history))
        return
    finish(model,val,config,path,ident,state,attrs)
    val.close()


def write_queue_summary(spec):
    table=[]
    for model_id,m in spec["models"].items():
        path=DIRECTORY/model_id
        trial=saved_json(SMOKES/(model_id+".json"),{})
        status=saved_json(path/"status.json",{}).get("state",
            "PENDING" if trial.get("status")=="READY" else trial.get("status","BLOCKED"))
        result=saved_json(path/"validation_summary.json",{})
        selection=saved_json(path/"checkpoint_comparison.json",{})
        val=result.get("validation",{}).get("macro",{})
        gap=result.get("best_monitor",{})
        table.append({"id":model_id,"baseline":m["name"],"seed":42,"status":status,
                      "reason":trial.get("reason",m.get("blocked","")),
                      "best_epoch":result.get("best_epoch",""),"val_dice":val.get("dice",""),
                      "val_iou":val.get("iou",""),"val_miou":val.get("miou",""),
                      "val_bf1_2px":val.get("bf1_2px",""),"val_precision":val.get("precision",""),
                      "val_recall":val.get("recall",""),"loss_gap":gap.get("loss_gap",""),
                      "f1_gap":gap.get("f1_gap",""),"params":result.get("parameters",trial.get("parameters","")),
                      "peak_cuda_mib":result.get("peak_cuda_mib",trial.get("peak_cuda_mib","")),
                      "training_seconds":result.get("training_seconds",""),
                      "latency_ms":result.get("latency",{}).get("median_ms",""),
                      "gap_status":result.get("gap_status",""),"gap_streak":result.get("gap_streak",""),
                      "overfit_warning_epochs":result.get("overfit_warning_epochs",""),
                      "eligible_epoch":selection.get("best_eligible_epoch",""),
                      "unconstrained_val_dice":selection.get("unconstrained",{}).get("validation",{}).get("macro",{}).get("dice",""),
                      "selection_status":selection.get("selection_status",""),
                      "val_dice_drop":selection.get("validation_dice_drop","")})
    atomic(DIRECTORY/"comparison.csv",lambda f:output_csv(f,table))
    columns=("id","baseline","seed","best_epoch","val_dice","val_iou","val_miou","val_bf1_2px",
             "loss_gap","f1_gap","params","status")
    lines=["# G4 V3 — Train/Validation","",
           "| "+" | ".join(columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
    lines.extend("| "+" | ".join(str(r[k]) for k in columns)+" |" for r in table)
    atomic(DIRECTORY/"REPORT.md",lambda p:p.write_text(chr(10).join(lines)+chr(10),encoding="utf8"))
    return table


def queue(spec):
    with process_lock(DIRECTORY/"queue.lock"):
        power=ctypes.windll.kernel32.SetThreadExecutionState
        power(0x80000001)
        try:
            with process_lock(DIRECTORY/"gpu.lock"):
                write_queue_summary(spec)
            ready=[k for k in spec["models"] if saved_json(SMOKES/(k+".json"),{}).get("status")=="READY"]
            if not ready:
                raise ValueError("No CUDA smoke-tested baseline available")
            for model_id in ready:
                if (DIRECTORY/"STOP").exists():
                    heartbeat(DIRECTORY,"INTERRUPTED","safe_stop")
                    return
                path=DIRECTORY/model_id
                path.mkdir(exist_ok=True)
                status=saved_json(path/"status.json",{}).get("state","PENDING")
                if status in {"COMPLETED","FAILED","BLOCKED","SKIPPED_RESOURCE"}:
                    continue
                heartbeat(DIRECTORY,"RUNNING","worker",baseline=model_id,ready=ready,test_locked=True)
                with (path/"training.log").open("a",encoding="utf8") as log_out, (
                        path/"errors.log").open("a",encoding="utf8") as errors:
                    worker=subprocess.Popen([sys.executable,"-X","utf8","-B","-u","-m",
                                             "src.plantseg.g4v3","worker",model_id],
                                            cwd=ROOT,stdout=log_out,stderr=errors)
                    heartbeat(DIRECTORY,"RUNNING","worker",baseline=model_id,worker_pid=worker.pid,
                              ready=ready,test_locked=True)
                    log(f"{model_id} worker PID {worker.pid}")
                    result=worker.wait()
                status=saved_json(path/"status.json",{}).get("state")
                if result and status not in {"FAILED","SKIPPED_RESOURCE"}:
                    if status=="RUNNING":
                        heartbeat(DIRECTORY,"INTERRUPTED","worker_exited_without_status",baseline=model_id)
                        return
                    heartbeat(path,"FAILED","worker_exit",return_code=result)
                write_queue_summary(spec)
            heartbeat(DIRECTORY,"INTERRUPTED" if (DIRECTORY/"STOP").exists() else "COMPLETED",
                      "queue_drained",ready=ready,test_locked=True)
        finally:
            power(0x80000000)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","worker","queue","summary"))
    parser.add_argument("models",nargs="*")
    args=parser.parse_args()
    spec=settings()
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    SMOKES.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False
    if args.mode=="summary":
        write_queue_summary(spec)
        return
    if args.mode=="queue":
        queue(spec)
        return
    data,archive=dev_data(True)
    if args.mode=="smoke" and not args.models:
        parser.error("smoke requires baseline IDs")
    if args.mode=="smoke":
        for model_id in args.models:
            try:
                cfg=configuration(spec,model_id)
                with process_lock(DIRECTORY/"gpu.lock"):
                    smoke(cfg,data,archive)
            except Exception as exc:
                traceback.print_exc()
                status="SKIPPED_RESOURCE" if isinstance(exc,torch.cuda.OutOfMemoryError) else "BLOCKED"
                save_json(SMOKES/(model_id+".json"),{"status":status,"reason":str(exc)})
            finally:
                torch.cuda.empty_cache()
        write_queue_summary(spec)
        return
    if len(args.models)!=1:
        parser.error("worker requires one baseline ID")
    model_id=args.models[0]
    path=DIRECTORY/model_id
    config=configuration(spec,model_id)
    trial=saved_json(SMOKES/(model_id+".json"),{})
    with process_lock(ROOT/"runs/g4_baseline_v2/gpu.lock"), process_lock(DIRECTORY/"gpu.lock"), process_lock(path/"worker.lock"):
        try:
            if trial.get("status")!="READY" or trial["identity"]!=identity(config):
                raise ValueError("No matching CUDA smoke test for this frozen configuration")
            heartbeat(path,"RUNNING","initializing")
            run_training(config,data,archive,path)
        except Exception as exc:
            status="SKIPPED_RESOURCE" if isinstance(exc,torch.cuda.OutOfMemoryError) else "FAILED"
            heartbeat(path,status,"error",reason=str(exc))
            raise


if __name__=="__main__":
    main()
