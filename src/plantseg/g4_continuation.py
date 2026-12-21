"""Safe, serial B05-B08 continuation after the existing G4 V3 queue finishes."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import psutil
import torch

from . import g4v3 as engine
from .clean_v1 import digest, output_csv, rows
from .g4_metrics import loss_parts
from .g4_train import ROOT, atomic, heartbeat, log, save_json, seed_all
from .g4v2 import process_lock, saved_json
from .g4_continuation_models import build

CONFIG=ROOT/"configs/g4_v3_continuation.json"
DIRECTORY=ROOT/"runs/g4_baseline_v3_continuation"
REPORT=ROOT/"reports/g4v3_continuation"
PARENT=ROOT/"runs/g4_baseline_v3"
ORIGINAL_IDENTITY=engine.identity
MODEL_SOURCES=("g4_continuation.py","g4_continuation_models.py")


def spec():
    value=json.loads(CONFIG.read_text(encoding="utf8"))
    if value["common"]["seed"]!=42 or value["common"]["size"]!=512 or value["common"]["threshold"]!=.5:
        raise ValueError("Locked continuation protocol differs")
    return value


def config_for(model_id):
    settings=spec()
    return {**settings["common"],**settings["models"][model_id],"id":model_id,
            "config_sha256":digest(CONFIG)}


def provenance(config):
    for filename,value in config["file_sha256"].items():
        if digest(ROOT/filename)!=value:
            raise ValueError(f"Source/checkpoint SHA-256 mismatch: {filename}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    return {"config_sha256":digest(CONFIG),"baseline":config["id"],
            "benchmark_sha256":config["benchmark_sha256"],"torch":str(torch.__version__),
            "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(),
            "code":{name:digest(Path(__file__).with_name(name)) for name in (*MODEL_SOURCES,
                   "g4v3.py","g4v2.py","g4_train.py","g4_data.py","g4_metrics.py","g4_reporting.py")},
            "source_files":config["file_sha256"]}


def setup(config):
    model=build(config,ROOT).cuda()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                               lr=config["lr"],weight_decay=config["weight_decay"])
    def factor(epoch):
        warmup=config["warmup"]
        if epoch<warmup:
            return (epoch+1)/warmup
        fraction=min(1,(epoch-warmup)/max(1,config["epochs"]-warmup-1))
        floor=config["min_lr"]/config["lr"]
        return floor+(1-floor)*(1+math.cos(math.pi*fraction))/2
    return model,optimizer,torch.optim.lr_scheduler.LambdaLR(optimizer,factor),torch.amp.GradScaler("cuda",init_scale=4096)


def temperature_guard():
    # nvidia-smi is telemetry only. Never change clock, power or OS settings.
    probe=subprocess.run(["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],
                         capture_output=True,text=True,timeout=10)
    if probe.returncode:
        return
    for text in probe.stdout.splitlines():
        if text.strip().isdigit() and int(text.strip())>=88:
            raise RuntimeError("THERMAL_PAUSE_REQUIRED: GPU temperature >=88 C. Resume after cooling.")


def optimize_native(model,optimizer,scaler,batches,config,progress=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals=torch.zeros(3,device="cuda")
    seen=updates=0
    maximum=config["batch"]*config["accumulation"]
    for step,(x,y,_,_) in enumerate(batches,1):
        x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        if (step-1)%config["accumulation"]==0:
            denominator=min(maximum,len(batches.dataset)-seen)
        with torch.autocast("cuda",dtype=torch.float16):
            output=model(pixel_values=x,target=y)
        objective=output.objective
        if objective is None or not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite or missing native training objective")
        if output.logits.shape[:2]!=(len(x),1):
            raise ValueError("Bad semantic lesion-logit shape")
        metric_logits=torch.nn.functional.interpolate(output.logits.float(),size=y.shape[-2:],mode="bilinear",align_corners=False)[:,0]
        common,bce,dice=loss_parts(metric_logits,y)
        scaler.scale(objective*len(x)/denominator).backward()
        totals+=torch.stack((objective.detach()*len(x),bce.detach().sum(),dice.detach().sum()))
        seen+=len(x)
        if step%config["accumulation"]==0 or step==len(batches):
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config["clip_grad_norm"],error_if_nonfinite=False)
            finite=bool(torch.isfinite(norm))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            updates+=int(finite)
            if step%100==0 or step==len(batches) or updates==1:
                temperature_guard()
                if progress and finite:
                    progress(step,len(batches),seen,float(totals[0]/seen))
    if not updates:
        raise FloatingPointError("No finite optimizer update")
    return dict(zip(("loss","bce","dice"),(totals/seen).tolist())),updates


def augmented_csv(path,records,fields=None):
    if records and "train_monitor_iou" in records[0] and "validation_iou" in records[0]:
        records=[{**row,"iou_gap":abs(row["train_monitor_iou"]-row["validation_iou"])} for row in records]
    output_csv(path,records,fields)


def configure_engine():
    # Only in-process bindings are changed in this separate interpreter.
    engine.DIRECTORY=DIRECTORY
    engine.SMOKES=REPORT/"smoke"
    engine.CONFIG=CONFIG
    engine.identity=provenance
    engine.setup=setup
    engine.optimize=optimize_native
    engine.output_csv=augmented_csv


def process_matches(pid):
    try:
        process=psutil.Process(int(pid))
        if not process.is_running():
            return None
        cmd=process.cmdline()
        if not any("g4v3" in str(part) for part in cmd):
            return None
        return {"pid":process.pid,"created":process.create_time(),"command":cmd}
    except psutil.AccessDenied:
        return {"pid":pid,"identity_unverified":True}
    except (psutil.NoSuchProcess,TypeError,ValueError):
        return None


def active_cuda_processes():
    result=subprocess.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],
                          capture_output=True,text=True,timeout=15)
    if result.returncode:
        raise RuntimeError("Cannot verify active CUDA process inventory")
    active=[]
    for line in result.stdout.splitlines():
        if not line.strip().isdigit():
            continue
        pid=int(line.strip())
        if pid==os.getpid():
            continue
        try:
            process=psutil.Process(pid)
            if process.is_running():
                active.append({"pid":pid,"created":process.create_time(),"command":process.cmdline()})
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            active.append({"pid":pid,"identity_unverified":True})
    return active


def handoff_ready(queue_status,model_status,processes):
    if queue_status.get("state") not in {"COMPLETED","INTERRUPTED"}:
        return False,"parent_queue_not_terminal"
    if model_status.get("state")!="COMPLETED":
        return False,"B04_not_completed"
    if any(item for item in processes):
        return False,"parent_process_still_running"
    return True,"parent_completed_and_processes_exited"


def validate_parent_sources(settings):
    for filename,checksum in settings["parent_source_sha256"].items():
        if digest(ROOT/filename)!=checksum:
            raise ValueError(f"Parent source changed since continuation was configured: {filename}")


def aggregate_report(settings):
    table=[]
    for model_id in ["B01","B02","B03","B04",*settings["models"]]:
        parent=model_id in {"B01","B02","B03","B04"}
        folder=(PARENT if parent else DIRECTORY)/model_id
        result=saved_json(folder/"checkpoint_comparison.json",{})
        state=saved_json(folder/"status.json",{})
        config=saved_json(folder/"config.json",{})
        primary=result.get("constrained") or {}
        val=primary.get("validation",{}).get("macro",{})
        monitor=primary.get("best_monitor",{})
        table.append({"id":model_id,"name":config.get("name",settings["models"].get(model_id,{}).get("name",model_id)),
            "status":state.get("state","PENDING"),"reason":state.get("reason",""),
            "selected_epoch":result.get("best_eligible_epoch",""),
            "val_dice_constrained":val.get("dice",""),
            "val_dice_unconstrained":result.get("unconstrained",{}).get("validation",{}).get("macro",{}).get("dice",""),
            "val_iou":val.get("iou",""),"val_miou":val.get("miou",""),
            "precision":val.get("precision",""),"recall":val.get("recall",""),
            "bf1_2px":val.get("bf1_2px",""),"boundary_iou":val.get("boundary_iou_2pct",""),
            "loss_gap":monitor.get("loss_gap",""),"f1_gap":monitor.get("f1_gap",""),
            "iou_gap":abs(monitor["train_monitor_iou"]-monitor["validation_iou"]) if monitor else "",
            "parameters":primary.get("parameters",""),"peak_vram_mib":primary.get("peak_cuda_mib",""),
            "training_seconds":primary.get("training_seconds",""),
            "latency_ms":primary.get("latency",{}).get("median_ms",""),
            "training_mode":config.get("training_mode",settings["models"].get(model_id,{}).get("training_mode","full_finetuning"))})
    atomic(DIRECTORY/"comparison_B01_B08.csv",lambda path:output_csv(path,table))
    keys=["id","name","status","selected_epoch","val_dice_constrained","val_dice_unconstrained",
          "loss_gap","f1_gap","parameters"]
    lines=["# G4 V3 — Continuation","", "| "+" | ".join(keys)+" |","| "+" | ".join("---" for _ in keys)+" |"]
    lines.extend("| "+" | ".join(str(row[k]) for k in keys)+" |" for row in table)
    atomic(DIRECTORY/"REPORT.md",lambda p:p.write_text(chr(10).join(lines)+"\n",encoding="utf8"))


def checkpoint_notes(folder,config):
    for path in folder.glob("*_validation_summary.json"):
        result=json.loads(path.read_text(encoding="utf8"))
        values=result["best_monitor"]
        result["iou_gap"]=abs(values["train_monitor_iou"]-values["validation_iou"])
        result["training_objective"]=config["training_objective"]
        result["eval_loss"]="per-image BCEWithLogits + soft Dice, same as B01-B04"
        result["pretrained_source"]=config["source"]
        result["training_mode"]=config["training_mode"]
        save_json(path,result)


def gpu_locks():
    stack=ExitStack()
    try:
        for path in (ROOT/"runs/g4_baseline_v2/gpu.lock",PARENT/"gpu.lock",DIRECTORY/"gpu.lock"):
            stack.enter_context(process_lock(path))
        return stack
    except Exception:
        stack.close()
        raise


def worker(model_id,smoke_only):
    config=config_for(model_id)
    configure_engine()
    folder=DIRECTORY/model_id
    folder.mkdir(exist_ok=True)
    with gpu_locks(),process_lock(folder/"worker.lock"):
        if saved_json(folder/"status.json",{}).get("state")=="COMPLETED" and not smoke_only:
            return
        try:
            data,archive=engine.dev_data(True)
            if smoke_only:
                engine.smoke(config,data,archive)
                temperature_guard()
                return
            proof=saved_json(engine.SMOKES/(model_id+".json"),{})
            if proof.get("status")!="READY" or proof["identity"]!=provenance(config):
                raise ValueError("No matching CUDA smoke test")
            heartbeat(folder,"RUNNING","initializing")
            engine.run_training(config,data,archive,folder)
            checkpoint_notes(folder,config)
        except torch.cuda.OutOfMemoryError as error:
            heartbeat(folder,"SKIPPED_RESOURCE","cuda_oom",reason=str(error))
            raise
        except Exception as error:
            state="INTERRUPTED" if "THERMAL_PAUSE_REQUIRED" in str(error) else "FAILED"
            heartbeat(folder,state,"error",reason=str(error))
            raise


def queue():
    settings=spec()
    validate_parent_sources(settings)
    with process_lock(DIRECTORY/"coordinator.lock"):
        while True:
            parent=saved_json(PARENT/"status.json",{})
            b04=saved_json(PARENT/"B04/status.json",{})
            pids={parent.get("pid"),parent.get("worker_pid"),b04.get("pid")}
            processes=[process_matches(pid) for pid in pids if pid]
            ready,why=handoff_ready(parent,b04,processes)
            if (DIRECTORY/"STOP").exists():
                heartbeat(DIRECTORY,"INTERRUPTED","safe_stop_waiting")
                return
            if b04.get("state") in {"FAILED","INTERRUPTED","SKIPPED_RESOURCE"}:
                heartbeat(DIRECTORY,"INTERRUPTED","B04_NOT_COMPLETED",parent_status=b04)
                return
            if ready:
                active=active_cuda_processes()
                if not active:
                    break
                processes.extend(active)
                why="other_cuda_process_still_active"
            heartbeat(DIRECTORY,"RUNNING","WAITING_FOR_B04",reason=why,parent_processes=processes)
            time.sleep(30)
        with process_lock(PARENT/"queue.lock"):
            # Ensure the released GPU locks really are free before starting any child.
            with gpu_locks():
                if active_cuda_processes():
                    raise RuntimeError("Another CUDA process became active during handoff")
            validate_parent_sources(settings)
            shutil.copyfile(PARENT/"train_monitor_ids.csv",DIRECTORY/"train_monitor_ids.csv")
            save_json(DIRECTORY/"handoff.json",{"B04_state":b04["state"],"parent_queue_state":parent["state"],
                      "parent_processes_alive":False,"parent_source_sha256":settings["parent_source_sha256"]})
            for model_id,model in settings["models"].items():
                folder=DIRECTORY/model_id
                folder.mkdir(exist_ok=True)
                current=saved_json(folder/"status.json",{}).get("state")
                if current in {"COMPLETED","BLOCKED_DEPENDENCY","BLOCKED_CHECKPOINT","BLOCKED_ACCESS","SKIPPED_RESOURCE","FAILED"}:
                    continue
                if "blocked_status" in model:
                    heartbeat(folder,model["blocked_status"],"preflight",reason=model["reason"])
                    aggregate_report(settings)
                    continue
                for stage in ("smoke","worker"):
                    if (DIRECTORY/"STOP").exists():
                        heartbeat(DIRECTORY,"INTERRUPTED","safe_stop")
                        aggregate_report(settings)
                        return
                    if stage=="smoke" and saved_json(REPORT/"smoke"/(model_id+".json"),{}).get("status")=="READY":
                        if saved_json(REPORT/"smoke"/(model_id+".json"))["identity"]==provenance(config_for(model_id)):
                            continue
                    with (folder/"training.log").open("a",encoding="utf8") as stdout, (
                            folder/"errors.log").open("a",encoding="utf8") as stderr:
                        child=subprocess.Popen([sys.executable,"-X","utf8","-B","-u","-m",
                                                "src.plantseg.g4_continuation",stage,model_id],
                                               cwd=ROOT,stdout=stdout,stderr=stderr)
                        process=psutil.Process(child.pid)
                        heartbeat(DIRECTORY,"RUNNING",stage,baseline=model_id,child_pid=child.pid,
                                  child_created=process.create_time(),child_command=process.cmdline(),test_locked=True)
                        code=child.wait()
                    if code:
                        status=saved_json(folder/"status.json",{}).get("state")
                        if status not in {"SKIPPED_RESOURCE","FAILED","INTERRUPTED"}:
                            heartbeat(folder,"FAILED",stage,return_code=code)
                        aggregate_report(settings)
                        break
                    if stage=="smoke":
                        heartbeat(folder,"READY","cuda_smoke_passed")
                aggregate_report(settings)
                if saved_json(folder/"status.json",{}).get("state")=="INTERRUPTED":
                    heartbeat(DIRECTORY,"INTERRUPTED","worker_interrupted",baseline=model_id)
                    return
            heartbeat(DIRECTORY,"COMPLETED","continuation_drained",test_locked=True)
            aggregate_report(settings)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("queue","smoke","worker","summary"))
    parser.add_argument("id",nargs="?")
    args=parser.parse_args()
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    (REPORT/"smoke").mkdir(parents=True,exist_ok=True)
    if args.mode=="queue":
        try:
            queue()
        except Exception:
            traceback.print_exc()
            heartbeat(DIRECTORY,"FAILED","coordinator_error")
            raise
    elif args.mode=="summary":
        aggregate_report(spec())
    else:
        worker(args.id,args.mode=="smoke")


if __name__=="__main__":
    main()
