"""G8 preflight and sequential Validation-only queue."""
import argparse
from collections import Counter
from contextlib import contextmanager
import gc
import math
from pathlib import Path
from threading import Event, Thread
import time
import traceback
from unittest.mock import patch

import torch

from . import g7_boundary_audit as frozen, g7_consistency as learning, g7_consistency_pilot as pilot
from . import g8_fusion as fusion, g8_sam as sam
from .g8_diagnostics import Observer
from .g4_metrics import scores
from .g4_train import resized, seed_all

ROOT, v3, ref = pilot.ROOT, pilot.v3, pilot.reference
RUN = ROOT/"runs/g8_architecture_pilot"
REPORT = ROOT/"reports/g8_architecture_pilot"
ORDER = ("F1","F2","F3","F4","S1")
require, read, rows, digest = pilot.require, pilot.read, pilot.rows, pilot.digest
EVALUATE, CHECKPOINT, RESTORE = pilot.EVALUATE, pilot.CHECKPOINT, pilot.RESTORE


def inputs():
    config, identity, comparison, archive, _ = frozen.verify()
    require(read(frozen.P0/"status.json")["state"] == "COMPLETED", "F0 is incomplete")
    dev, _, _ = ref_data()
    require(Counter(r["split"] for r in dev)=={"train":4442,"val":749}, "TEST_LOCKED: unexpected development counts")
    files = sorted(Path(__file__).parent.glob("g8_*.py"))
    provenance = {"f0":comparison["checkpoint_sha256"], "benchmark":v3.EXPECTED_SHA,
                  "monitor":digest(frozen.MONITOR),"source":{p.name:digest(p) for p in files},
                  "p0_config":digest(frozen.P0/"config.json"),"baseline":identity}
    return config, dev, archive, provenance


def ref_data():
    dev, archive = ref.inventory(check_archive=False)
    return dev, archive, {r["key"] for r in dev if r["split"]=="val"}


def branch_config(base, name):
    return {**base,"id":name,"name":f"SegFormer-B2 {name} {fusion.MODES.get(name,'decoder SAM')}",
            "fusion":fusion.MODES.get(name),"consistency_enabled":False,"rho":.05 if name=="S1" else None,
            "diagnostics": {"fusion_grid":128,"branch_width":fusion.WIDTH,"auxiliary_loss":0.0},
            "planned_updates_per_epoch":math.ceil(4442/(base["batch"]*base["accumulation"]))}


def setup(base, config):
    seed_all(42)
    student, optimizer, scheduler, scaler = ref.BASE_SETUP({**base,"id":"B04"})
    if config["fusion"]:
        student = fusion.MultiScale(student.segformer, config["fusion"]).cuda()
        schedule = scheduler.lr_lambdas[0]
        optimizer = torch.optim.AdamW(student.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
        common = torch.nn.ModuleList([student.projections, student.branches])
        hashes = {"encoder":learning.tensor_fingerprint(student.encoder),"branches":learning.tensor_fingerprint(common)}
    else:
        hashes = {"p0_student":learning.tensor_fingerprint(student)}
        expected = read(frozen.P0/"run_metadata.json")["initial_student_sha256"]
        require(hashes["p0_student"]==expected,"S1 pretrained initialization differs from P0")
        schedule = scheduler.lr_lambdas[0]
        scheduler = sam.SuccessfulUpdateSchedule(torch.optim.lr_scheduler.LambdaLR(
            optimizer,lambda step:schedule(step//config["planned_updates_per_epoch"])))
    model = learning.PilotModel(student)
    if config["fusion"] and student.gate is not None:
        hashes["gate"] = learning.tensor_fingerprint(student.gate)
    return model,optimizer,scheduler,scaler,hashes


def optimizer_loop(model,opt,scheduler,scaler,batches,config,progress,on_update):
    if config["id"]=="S1":
        return sam.optimize(model,opt,scaler,batches,config,progress,on_update,scheduler)
    return learning.optimize(model,opt,scaler,batches,config,progress,on_update=on_update)


def gradients(model):
    if not hasattr(model.student,"branches"):
        return {}
    modules = dict(local=[model.student.projections[0],model.student.branches[0]],
                   regional=[model.student.projections[1],model.student.projections[2],model.student.branches[1]],
                   global_=[model.student.projections[3],model.student.branches[2]])
    if model.student.gate is not None:
        modules["gate"] = [model.student.gate]
    result = {}
    for name, parts in modules.items():
        norms = [p.grad.detach().norm() for module in parts for p in module.parameters() if p.grad is not None]
        result[name] = float(torch.linalg.vector_norm(torch.stack(norms))) if norms else None
    if model.student.static is not None:
        result["capacity"] = float(model.student.static.grad.norm()) if model.student.static.grad is not None else None
    return result


def macs(model, x):
    try:
        with torch.inference_mode(), torch.autocast("cuda",dtype=torch.float16), torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as profile:
            model(pixel_values=x)
        torch.cuda.synchronize()
        return {"counted_macs":sum(e.flops for e in profile.key_averages())//2,
                "scope":"torch.profiler CPU op shapes for CUDA FP16 batch 1; conv/matmul coverage, 2 FLOPs/MAC"}
    except (RuntimeError,NotImplementedError) as error:
        return {"counted_macs":None,"scope":str(error)}


def smoke_one(base, config, dev, archive):
    torch.cuda.reset_peak_memory_stats()
    model,opt,scheduler,scaler,hashes = setup(base,config)
    selected = [r for r in dev if r["split"]=="train"][:8]
    train = learning.PilotTrain(archive,selected,512,config)
    sample = v3.DevelopmentDataset(archive,selected[:2],512)
    x,y,_,_ = next(iter(v3.loader(sample,2,43)))
    model.student.eval()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
        output=model.student(pixel_values=x.cuda()).logits
        require(output.shape==(2,1,128,128) and torch.isfinite(output).all(),"Bad output shape or nonfinite logits")
        require(torch.isfinite(resized(output,y.shape[-2:])).all(),"Nonfinite resized logits")
        sample_output=output.cpu().numpy().copy() if config["fusion"] else None
    evidence = {}
    def updated(step,seen,attempts,updates):
        evidence.update(seen=seen,attempts=attempts,updates=updates)
    before = learning.tensor_fingerprint(model.student)
    start = time.perf_counter()
    hook=opt.register_step_pre_hook(lambda *_:evidence.update(gradients=gradients(model)))
    try:
        loss,count = optimizer_loop(model,opt,scheduler,scaler,v3.loader(train,2,43),config,None,updated)
    finally:
        hook.remove()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    require(count==1 and evidence["seen"]==8 and before!=learning.tensor_fingerprint(model.student),
            "Smoke requires a real effective-batch optimizer update")
    require(all(v is not None and math.isfinite(v) and v>0 for v in evidence["gradients"].values()),
            "Smoke found an inactive or nonfinite branch gradient")
    branch = config["id"]
    peak_a, peak_r = torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20
    observer=Observer(detailed=True)
    evaluation=EVALUATE(model,observer.wrap(model,v3.loader(sample,2,43)),config)
    require(evaluation["images"]==len(observer.errors)==2 and
            (not config["fusion"] or observer.summary()["images"]==2),"Invalid G8 diagnostic replay")
    profile=macs(model,x[:1].cuda())
    train.close()
    sample.close()
    return {"state":"PASS","id":branch,"parameters":sum(p.numel() for p in model.student.parameters()),
            "gate_parameters":sum(p.numel() for p in model.student.gate.parameters())
            if config["fusion"] and model.student.gate is not None else (9 if branch=="F3" else 0),
            "peak_allocated_mib":peak_a,"peak_reserved_mib":peak_r,"step_s":elapsed,"loss":loss,
            "init":hashes,"estimate":profile,**evidence},sample_output


def smoke(base,dev,archive,provenance):
    import numpy as np
    records = {}
    first = init = None
    try:
        for name in ORDER:
            try:
                result, output = smoke_one(base,branch_config(base,name),dev,archive)
                if output is not None:
                    if first is None:
                        first, init = output, {k:result["init"][k] for k in ("encoder","branches")}
                    require(all(result["init"][k]==v for k,v in init.items()),"Unequal encoder/branch initialization")
                    require(np.max(np.abs(output-first))<5e-6,"Fusion output differs at uniform initialization")
                    result["initial_equal"] = True
                records[name] = result
            except torch.cuda.OutOfMemoryError as error:
                records[name] = {"state":"BLOCKED","reason":"CUDA OOM at locked batch 2 and 512","detail":str(error)}
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            v3.log(f"{name} smoke {records[name]['state']}")
        if "gate" in records["F2"].get("init",{}) and "gate" in records["F4"].get("init",{}):
            require(records["F2"]["gate_parameters"]==records["F4"]["gate_parameters"] and
                    records["F2"]["init"]["gate"]==records["F4"]["init"]["gate"],"F2/F4 gate capacity differs")
    finally:
        v3.save_json(RUN/"smoke.json",{"provenance":provenance,"runs":records})
        from .g8_reporting import smoke_report
        smoke_report(REPORT,records)


def finish(model,val,config,path,identity,state,attrs):
    comparison = {}
    best,primary = v3.selected_epochs(state["history"])
    for label,epoch,file in (("constrained",primary,"best_gap_constrained.pt"),("unconstrained",best,"best_val_dice.pt")):
        if not epoch:
            comparison[label] = None
            continue
        observer = Observer(detailed=True)
        def evaluate(model,batches,config,boundaries=False,callback=None):
            return ref.final_evaluate(model,observer.wrap(model,batches),config,boundaries,callback)
        with patch.object(v3,"evaluate",evaluate):
            result = v3.finish_one(model,val,config,path,identity,state,attrs,file,label,epoch)
        history = state["history"][epoch-1]
        require(abs(result["validation"]["macro"]["dice"]-history["validation_f1"])<1e-5 and
                abs(result["validation"]["loss"]-history["validation_loss"])<1e-5,
                "Selected checkpoint fails replay of frozen evaluation")
        archived = rows(path/f"{label}_validation_metrics.csv")
        errors = {r["key"]:r for r in observer.errors}
        require(len(errors)==749 and set(errors)=={r["key"] for r in archived},"Checkpoint diagnostics IDs differ")
        v3.atomic(path/f"{label}_error_pixels.csv",lambda dest:ref.output_csv(dest,observer.errors))
        result["training_peak_reserved_mib"] = state["peak_reserved_mib"]
        result["trainable"] = result["parameters"] = sum(p.numel() for p in model.student.parameters())
        result["mechanism"] = observer.summary()
        result["checkpoint_sha256"] = digest(path/file)
        result["checkpoint"] = file
        comparison[label] = result
        v3.save_json(path/f"{label}_validation_summary.json",result)
    v3.save_json(path/"evaluation_summary.json",
                 {"selection_status":"ELIGIBLE" if primary else "NO_ELIGIBLE_CHECKPOINT",
                  "eligible_epochs":sum(bool(r["both_gap_pass"]) for r in state["history"]),"test_locked":True,**comparison})
    v3.heartbeat(path,"COMPLETED","validation_done",epoch=state["epoch"],test_locked=True)


def run_one(base,config,dev,archive,provenance,proof):
    import json
    name = config["id"]
    path = RUN/name
    saved = {}
    train = {}
    active_scheduler = None
    peak_r = 0.
    reported = False
    ident = {"provenance":provenance,"spec":config,"init":proof["init"]}

    def start(_):
        nonlocal active_scheduler
        model,opt,active_scheduler,scaler,hashes = setup(base,config)
        require(hashes==proof["init"],"Training initialization differs from preflight")
        v3.save_json(path/"initialization_hashes.json",hashes)
        return model,opt,active_scheduler,scaler

    def dataset(archive, records,size,training=False):
        require(all(r["split"] in ("train","val") for r in records),"TEST_LOCKED")
        return learning.PilotTrain(archive,records,size,config) if training else pilot.DATASET(archive,records,size)

    def optimize(model,opt,scaler,batches,config,progress):
        train.pop("gradients",None)
        def capture(*_):
            if "gradients" not in train:
                train["gradients"] = gradients(model)
        def update(step,seen,attempted,updates):
            nonlocal reported
            if not reported:
                reported = True
                v3.heartbeat(RUN,"RUNNING","optimizer_update_verified",active_model=name,order=list(ORDER),
                             first_effective_batch_images=seen,optimizer_updates=updates,test_locked=True)
                v3.log(f"{name} optimizer update verified, {seen} images")
        hook=opt.register_step_pre_hook(capture)
        try:
            result,updates=optimizer_loop(model,opt,active_scheduler,scaler,batches,config,progress,update)
        finally:
            hook.remove()
        train["attempts"]=result["optimizer_attempts"]
        return result,updates

    def evaluate(model,batches,config,boundaries=False,callback=None):
        split=batches.dataset.records[0]["split"]
        require(split in ("train","val") and not batches.dataset.training,"TEST_LOCKED: unexpected evaluator split")
        observer=Observer() if split=="val" and config["fusion"] else None
        result=EVALUATE(model,observer.wrap(model,batches) if observer else batches,config,boundaries,callback)
        require(result["images"]==(512 if split=="train" else 749),"Evaluation count differs")
        saved[split]=(result,observer.summary() if observer else {})
        return result

    def checkpoint(model,opt,sched,scaler,identity,history,best,anchor,stale,reason,peak):
        nonlocal peak_r
        peak_r=max(peak_r,torch.cuda.max_memory_reserved()/2**20)
        row=history[-1]
        row.update(train_monitor_bce=saved["train"][0]["bce"],validation_bce=saved["val"][0]["bce"],
                   train_monitor_soft_dice_loss=saved["train"][0]["dice_loss"],validation_soft_dice_loss=saved["val"][0]["dice_loss"],
                   iou_gap=abs(row["train_monitor_iou"]-row["validation_iou"]),optimizer_attempts=train["attempts"],
                   gradient_norms=json.dumps(train.get("gradients",{})),fusion_diagnostics=json.dumps(saved["val"][1]),
                   peak_allocated_mib=peak,peak_reserved_mib=peak_r)
        return {**CHECKPOINT(model,opt,sched,scaler,identity,history,best,anchor,stale,reason,peak),
                "peak_reserved_mib":peak_r,"evaluation_weights":"ema"}

    def restore(path,model,opt,sched,scaler,identity):
        nonlocal peak_r
        state=RESTORE(path,model,opt,sched,scaler,identity)
        require(state["evaluation_weights"]=="ema","EMA resume state differs")
        peak_r=state["peak_reserved_mib"]
        return state

    def output(pathname,records,fields=None):
        if records and "optimization_loss" in records[0]:
            v3.atomic(path/"history.csv",lambda dest:ref.output_csv(dest,records))
        ref.output_csv(pathname,records,fields)

    v3.save_json(path/"model_spec.json",{"fusion":config["fusion"],"seed":42,"rho":config["rho"],
                 "branches":config["diagnostics"],"scheduler":"successful update staircase" if name=="S1" else "P0 epoch staircase",
                 "evaluation_weights":"ema","trainable":proof["parameters"]})
    v3.heartbeat(RUN,"RUNNING","initializing",active_model=name,order=list(ORDER),test_locked=True)
    with patch.multiple(v3,DIRECTORY=RUN,identity=lambda _:ident,setup=start,DevelopmentDataset=dataset,
                        optimize=optimize,evaluate=evaluate,checkpoint=checkpoint,restore=restore,finish=finish,
                        output_csv=output):
        v3.run_training(config,dev,archive,path)


@contextmanager
def two_hour_snapshots():
    stop=Event()
    def collect():
        while not stop.wait(7200):
            snapshot={"time":time.strftime("%Y-%m-%dT%H:%M:%S%z"),"test_locked":True}
            for name in ORDER:
                snapshot[name]=v3.saved_json(RUN/name/"status.json",{"state":"QUEUED"})
            with (RUN/"progress_2h.jsonl").open("a",encoding="utf-8") as handle:
                import json
                handle.write(json.dumps(snapshot,ensure_ascii=False)+"\n")
    thread=Thread(target=collect,daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def queue(base,dev,archive,provenance):
    proof=read(RUN/"smoke.json")
    require(proof["provenance"]==provenance and tuple(proof["runs"])==ORDER,
            "Matching complete G8 smoke is required")
    for name in ORDER:
        path=RUN/name
        path.mkdir(exist_ok=True)
        if not (path/"status.json").exists():
            v3.heartbeat(path,"QUEUED","pending",test_locked=True)
    with two_hour_snapshots():
        for name in ORDER:
            path=RUN/name
            if (RUN/"STOP").exists():
                v3.heartbeat(RUN,"INTERRUPTED","stop_marker",order=list(ORDER),test_locked=True)
                return
            state=read(path/"status.json")
            if state["state"]=="COMPLETED":
                result=read(path/"evaluation_summary.json")
                for policy in ("constrained","unconstrained"):
                    artifact=result[policy]
                    if artifact is not None:
                        require(digest(path/artifact["checkpoint"])==artifact["checkpoint_sha256"],"Completed G8 checkpoint differs")
                continue
            if proof["runs"][name]["state"]=="BLOCKED":
                v3.heartbeat(path,"BLOCKED","smoke",reason=proof["runs"][name]["reason"],test_locked=True)
                continue
            if state["state"] in ("FAILED","BLOCKED"):
                continue
            try:
                run_one(base,branch_config(base,name),dev,archive,provenance,proof["runs"][name])
            except torch.cuda.OutOfMemoryError as error:
                v3.heartbeat(path,"FAILED","cuda_oom",reason=str(error),test_locked=True)
            except Exception as error:
                v3.heartbeat(path,"FAILED","unexpected_error",reason=str(error),test_locked=True)
                raise
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        if (RUN/"STOP").exists():
            v3.heartbeat(RUN,"INTERRUPTED","stop_marker",order=list(ORDER),test_locked=True)
            return
        from .g8_reporting import final_report
        final_report(RUN,REPORT,proof,ORDER)
        v3.heartbeat(RUN,"COMPLETED","report_ready",order=list(ORDER),test_locked=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("smoke","run"))
    phase=parser.parse_args().phase
    RUN.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    with v3.process_lock(RUN/"queue.lock"), v3.process_lock(pilot.RUN/"queue.lock"), ref.gpu.gpu_locks():
        try:
            ref.gpu_ready()
            config,dev,archive,provenance=inputs()
            (smoke if phase=="smoke" else queue)(config,dev,archive,provenance)
        except Exception as error:
            v3.heartbeat(RUN,"FAILED",phase,error=str(error),test_locked=True)
            traceback.print_exc()
            raise


if __name__=="__main__":
    main()
