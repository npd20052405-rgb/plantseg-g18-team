"""Distributed G18 Local Expert worker on the frozen PlantSeg development sets."""

import argparse
import json
from pathlib import Path
import platform
import shutil
import sys
import time
from unittest.mock import patch

import cv2
import torch
import torchvision

from . import g11_complementarity as g11, g17_training as prior
from . import g9_g10_pilot as g9, g18_local as local, g18_training as train
from .g17_protocol import G4, ROOT, immutable_json
from .g7_crps import member_guard, require

TEAM = ROOT / "team"
INPUTS = TEAM / "inputs"
RUNS = ROOT / "runs/g18_team"
RAW = ROOT / "data/raw/plantseg.zip"
PROTOCOLS = ("P", "F")
VARIANTS = ("L0", "L1", "L2")
LOCK = "g18-team-v1"


def checked_inputs(check_assets=True):
    lock = G4.saved_json(INPUTS/"study_lock.json")
    require(lock["study"] == LOCK and lock["official_manifest"] == G4.EXPECTED_SHA, "Incorrect study lock")
    for rel, sha in lock["files"].items():
        target = ROOT/rel
        require(target.is_file() and G4.digest(target) == sha, f"Locked file changed: {rel}")
    dev = G4.rows(INPUTS/"development.csv")
    for row in dev:
        member_guard(row)
    ids = {name:{r["key"] for r in dev if r["split"] == name} for name in ("train", "val")}
    require(len(dev)==5191 and tuple(map(len, ids.values()))==(4442,749),"Development population differs")
    heldout = G4.rows(INPUTS/"held_out_split.csv")
    monitor = G4.rows(INPUTS/"train_monitor_ids.csv")
    monitor_ids = {r["key"] for r in monitor}
    require(len(monitor)==len(monitor_ids)==512 and len(heldout)==4442 and
            {r["key"] for r in heldout}==ids["train"], "Monitor or held-out population differs")
    stages = {name:{r["key"] for r in heldout if r["partition"]==name}
              for name in ("expert_train","expert_inner_val","meta_train")}
    require(tuple(map(len,stages.values()))==(3110,444,888) and monitor_ids<=stages["expert_train"],
            "Held-out or Monitor partition differs")
    index = {}
    for row in heldout:
        require(index.setdefault(row["isolation_group"],row["partition"])==row["partition"],
                "An isolation group crosses held-out partitions")
    meta = G4.saved_json(INPUTS/"meta_partitions.json")
    require(set(meta)=={"meta_fit","meta_cal","meta_policy"} and sum(map(len,meta.values()))==888 and
            set().union(*(set(v) for v in meta.values()))==stages["meta_train"],"Meta partitions differ")
    meta_index = {r["key"]:r["isolation_group"] for r in heldout}
    groups = {}
    for split, keys in meta.items():
        for key in keys:
            group = meta_index[key]
            require(groups.setdefault(group,split)==split, "An isolation group crosses Meta partitions")
    profiles = G4.saved_json(INPUTS/"development_profiles.json")
    require(set(profiles)==ids["train"]|ids["val"],"Development profiles differ")
    # Maintain the exact ordering consumed by the shared evaluator.
    require(G4.choose_monitor([r for r in dev if r["split"]=="train"],profiles,512,42)==
            [{**r} for r in dev if r["key"] in monitor_ids], "Frozen Monitor reconstruction differs")
    require([r["key"] for r in monitor]==[r["key"] for r in dev if r["key"] in monitor_ids],
            "Frozen Monitor ordering differs")
    if check_assets:
        require(RAW.is_file() and G4.digest(RAW)==lock["raw_archive"], "Place verified PlantSeg v7 at data/raw/plantseg.zip")
        require(train.WEIGHTS.is_file() and G4.digest(train.WEIGHTS)==train.WEIGHT_SHA,
                "Place verified official ImageNet ResNet34 weights under weights/g18")
    return lock,dev,heldout,monitor_ids,profiles


def environment():
    return dict(python=platform.python_version(),windows=platform.platform(),torch=str(torch.__version__),
                torchvision=str(torchvision.__version__),cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),opencv=cv2.__version__)


def smoke(protocol,dev,heldout):
    eligible = {r["key"] for r in heldout if r["partition"]=="expert_train"} if protocol=="P" else None
    rows = [r for r in dev if r["split"]=="train" and (eligible is None or r["key"] in eligible)][:8]
    cfg = train.cfg_for(protocol+"-L2",1,train.WEIGHT_SHA)
    model,opt,_,scaler = train.setup(cfg)
    fit = local.LocalDataset(RAW,rows,"L2",True)
    val = local.LocalDataset(RAW,rows[:1],"L2",False)
    torch.cuda.reset_peak_memory_stats()
    try:
        start = time.perf_counter()
        _,updates = train.optimize(model,opt,scaler,G4.loader(fit,1,43),cfg)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        start = time.perf_counter()
        metrics = G4.evaluate(model,G4.loader(val,1,42),cfg,boundaries=True)
        torch.cuda.synchronize()
        evaluation_elapsed = time.perf_counter()-start
        require(updates==1 and bool(opt.state) and metrics["images"]==1,"CUDA smoke failed")
        return dict(batch=1,amp="float16",weights_sha256=train.WEIGHT_SHA,
                    parameters=sum(p.numel() for p in model.parameters()),
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    smoke_step8_s=elapsed,tiled_eval_s=evaluation_elapsed,
                    smoke_peak_mib=torch.cuda.max_memory_allocated()/2**20)
    finally:
        fit.close()
        val.close()


def initialize_runtime():
    input_path=INPUTS/"train_monitor_ids.csv"
    for directory in (ROOT/"runs/g4_baseline_v2", ROOT/"runs/g4_baseline_v3",g9.baseline.DIRECTORY):
        directory.mkdir(parents=True,exist_ok=True)
        if directory==g9.baseline.DIRECTORY:
            continue
        output=directory/"train_monitor_ids.csv"
        if output.exists():
            require(G4.digest(output)==G4.digest(input_path),"Local Monitor file differs")
        else:
            G4.atomic(output,lambda tmp:shutil.copyfile(input_path,tmp))


def bundle_receipt(out, code, report):
    folder = out/code
    files = {path.name:G4.digest(path) for path in sorted(folder.iterdir()) if path.is_file()
             and (path.name in {"config.json","history.csv","checkpoint_comparison.json"}
                  or path.name in {x["file"] for x in report["checkpoints"].values()}
                  or path.name in {"eligible_validation.csv","unrestricted_validation.csv"})}
    immutable_json(folder/"handoff.json",dict(study=LOCK,model=code,files=files,
        split=report["identity"]["split"],monitor=report["identity"]["monitor"],test_locked=True))


def run(protocol,mode,check_assets=True):
    lock,dev,heldout,monitor,profiles = checked_inputs(check_assets)
    env = environment()
    for field,expected in lock["environment"].items():
        require(env[field]==expected,f"Software mismatch for {field}: expected {expected}, got {env[field]}")
    counts = (3110,444) if protocol=="P" else (4442,749)
    G4.log(f"{LOCK} {protocol} Train={counts[0]} Validation={counts[1]} Monitor=512 Test=LOCKED")
    if mode=="check":
        return
    require(check_assets and torch.cuda.is_available(),"Training requires verified assets and CUDA")
    initialize_runtime()
    out = RUNS/protocol
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    with G4.process_lock(out/"worker.lock"),g9.baseline.gpu_locks():
        try:
            contexts = g11.gpu_ready()
            proof_file = out/"preflight.json"
            if not proof_file.exists():
                G4.heartbeat(out,"RUNNING","cuda_smoke",test_locked=True)
                proof = smoke(protocol,dev,heldout)
                G4.save_json(proof_file,{**proof,"environment":env,"device":torch.cuda.get_device_name()})
                prior.clear_cuda()
            verified = G4.saved_json(proof_file)
            require(verified["environment"]==env and verified["device"]==torch.cuda.get_device_name(),
                    "Smoke environment changed")
            if mode=="smoke":
                G4.heartbeat(out,"READY","cuda_smoke_done",test_locked=True)
                return
            sources = {**lock["files"],"team_lock":G4.digest(INPUTS/"study_lock.json"),"study":LOCK}
            with (
                patch.object(G4,"profiles",lambda data:{r["key"]:profiles[r["key"]] for r in data}),
                patch.object(train,"RUN",out),
            ):
                for name in VARIANTS:
                    code = protocol+"-"+name
                    _,summary = train.fit(code,dev,RAW,heldout,{"sha256":lock["held_out_sha"]},
                                          monitor,verified,sources,contexts)
                    bundle_receipt(out,code,summary)
                    prior.clear_cuda()
            G4.save_json(out/"COMPLETED.json",dict(protocol=protocol,study=LOCK,test_locked=True))
            G4.heartbeat(out,"COMPLETED","report_ready",test_locked=True)
        except Exception as exc:
            G4.heartbeat(out,"FAILED","worker_error",reason=str(exc),test_locked=True)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol",choices=PROTOCOLS,required=True)
    parser.add_argument("--mode",choices=("check","smoke","train"),default="check")
    args = parser.parse_args()
    run(args.protocol,args.mode)


if __name__=="__main__":
    main()
