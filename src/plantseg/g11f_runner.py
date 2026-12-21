"""Verify frozen expert caches, replay voting, then train only F6 seed 42."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import gc
import math
from pathlib import Path
import random
import shutil
import time
import traceback
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from . import g11_complementarity as g11, g9_g10_pilot as g9, jrc_choquet as jrc
from .clean_v1 import load_pair
from .g4_data import transform_pair
from .g4_metrics import loss_parts, scores
from .g4_train import resized
from .g7_crps import member_guard, require
from .g10_residual import NativeEMA

G4, ROOT = g9.engine, g9.ROOT
BASE = ROOT/"runs/g11_fuzzy_ensemble"
RUN = BASE/"F6_JRC_CHOQUET_FULL_SEED42"
CACHE = BASE/"cache"
REPORT = ROOT/"reports/g11_fuzzy_ensemble"
CONFIG = ROOT/"configs/g11f_jrc_choquet.json"
EXPERTS = {"A":"E0-B", "B":"E0-A", "C":"E0-W"}
VOTES = {"E1": (0,1), "E2": (0,2), "E3": (0,1,2)}
EVAL, SAVE, RESTORE = G4.evaluate, G4.checkpoint, G4.restore


def inputs():
    expert_configs, g11data, archive, old_identity = g11.inputs()
    provenance = g9.READ(g11.OUT/"prediction_provenance.json")
    require(all(provenance.get(k) == v for k,v in old_identity.items()),
            "G11 prediction provenance differs from the frozen sources")
    require(g9.READ(g11.OUT/"status.json")["state"] == "COMPLETED", "Missing completed G11 report")
    config = g9.READ(CONFIG)
    require(config["seed"] == 42 and config["benchmark_sha256"] == G4.EXPECTED_SHA
            and config["size"] == 512 and config["threshold"] == .5 and config["ema_decay"] == .99
            and config["test_locked"] and config["tile"] == jrc.TILE
            and config["logit_epsilon"] == jrc.EPSILON, "F6 locked configuration mismatch")
    all_rows, _ = g9.inventory(check_archive=False)
    require(len(all_rows)==5191 and sum(r["split"]=="train" for r in all_rows)==4442,
            "F6 development manifest differs")
    old_keys = [r["key"] for rs in g11data.values() for r in rs]
    old_paths = {}
    state = {}
    for code in EXPERTS:
        expert = EXPERTS[code]
        old = provenance["cache"][expert]
        path = g11.OUT/old["path"]
        verified = g11.cache_fingerprint(path, g11.OUT/f"{expert}_logits_index.json", old_identity, old_keys)
        require(verified is not None and old["sha256"] == verified["sha256"],
                f"{code}: G11 source cache invalid")
        old_paths[code] = path
        state[code] = {**old_identity["models"][expert], "g11_native_cache_sha256": old["sha256"]}
    identity = {"benchmark": G4.EXPECTED_SHA, "monitor": old_identity["monitor_sha256"],
                "g11_comparison_sha256": G4.digest(g11.OUT/"comparison.csv"),
                "g11_per_image_sha256": G4.digest(g11.OUT/"replay_per_image.csv"),
                "g11_subgroups_sha256": G4.digest(g11.OUT/"subgroup_comparison.csv"),
                "g11_prediction_provenance_sha256": G4.digest(g11.OUT/"prediction_provenance.json"),
                "expert_order": list(EXPERTS), "experts": state, "config": G4.digest(CONFIG),
                "implementation": {name: G4.digest(Path(__file__).with_name(name)) for name in
                    ("jrc_choquet.py","g11f_runner.py","g11f_report.py")},
                "preprocess": "G4 native; EXIF, RGB ImageNet norm, bilinear RGB, nearest mask; no augmentation",
                "logits": "FP32 G4 bilinear align_corners=False 512x512", "torch": str(torch.__version__),
                "test_locked": True}
    return config, expert_configs, g11data, all_rows, archive, old_keys, old_paths, identity


@torch.inference_mode()
def cache_expert(code, cfg, rows, archive, old_keys, old_path, identity, contexts):
    keys = [r["key"] for r in rows]
    path, index = CACHE/f"{code}_logits.npy", CACHE/f"{code}_logits_index.json"
    cache_identity = {k: identity[k] for k in ("benchmark","experts","preprocess","logits","torch","test_locked")}
    saved = g11.cache_fingerprint(path, index, cache_identity, keys)
    if saved:
        return {**saved, "reused_complete_cache": True}
    G4.heartbeat(RUN, "RUNNING", "building_expert_cache", expert=code, reused=len(old_keys),
                 completed_new=0, required_new=len(keys)-len(old_keys), test_locked=True)
    torch.cuda.empty_cache()
    g11.gpu_ready(contexts)
    pos = {key:i for i,key in enumerate(keys)}
    existing = set(old_keys)
    missing = [r for r in rows if r["key"] not in existing]
    require(len(missing) == 3930 and all(r["split"] == "train" for r in missing),
            "Only missing Train IDs can be inferred")
    temporary = path.with_suffix(".partial.npy")
    progress_path = path.with_suffix(".partial.json")
    progress = g9.READ(progress_path, {})
    shape = (len(keys), 512, 512)
    done = progress.get("completed_new", 0)
    if (temporary.is_file() and progress.get("identity") == cache_identity
            and progress.get("keys") == keys and 0 <= done <= len(missing)):
        output = np.load(temporary, mmap_mode="r+", allow_pickle=False)
        require(output.dtype == np.float32 and output.shape == shape, "Invalid partial cache")
        G4.log(f"F6 cache Expert {code}: resuming {done} completed Train rows")
    else:
        done = 0
        output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
        previous = np.load(old_path, mmap_mode="r", allow_pickle=False)
        for start in range(0,len(old_keys),8):
            raw = torch.from_numpy(np.array(previous[start:start+8], copy=True))[:,None].cuda()
            canonical = resized(raw, (512,512)).cpu().numpy()
            output[[pos[key] for key in old_keys[start:start+8]]] = canonical
        del previous
        output.flush()
        G4.save_json(progress_path, {"identity":cache_identity, "keys":keys, "completed_new":0})
    model, optimizer, schedule, scaler, hashes = g9.setup(cfg)
    del optimizer,schedule,scaler
    source = g9.folder(g11.MODELS[EXPERTS[code]])
    require(hashes == g9.READ(source/"initialization_hashes.json"), f"{code}: expert initialization mismatch")
    weights = torch.load(source/g11.FILES[0], map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(weights["model"], strict=True)
    del weights
    model.requires_grad_(False).eval()
    require(all(not p.requires_grad for p in model.parameters()) and
            all(not mod.training for mod in model.modules()), "Expert freeze failed")
    dataset = g9.DATASET(archive, missing[done:], 512)
    step = done
    try:
        for step,(rgb,_,_,(key,)) in enumerate(G4.loader(dataset,1,42),done+1):
            with torch.autocast("cuda",dtype=torch.float16):
                z = model(pixel_values=rgb.cuda(non_blocking=True)).logits
            v = resized(z, (512,512))[0].cpu().numpy()
            require(np.isfinite(v).all(), f"Nonfinite expert logit for {key}")
            output[pos[key]] = v
            if step == 1 or step%256 == 0 or step == len(missing):
                output.flush()
                G4.save_json(progress_path, {"identity":cache_identity, "keys":keys, "completed_new":step})
                G4.heartbeat(RUN, "RUNNING", "building_expert_cache", expert=code, reused=len(old_keys),
                             completed_new=step, required_new=len(missing), test_locked=True)
                G4.log(f"F6 cache Expert {code}: new Train {step}/{len(missing)}")
                g9.baseline.temperature_guard()
    finally:
        dataset.close()
    require(step == len(missing), "Expert cache did not cover all Train IDs")
    shape = list(output.shape)
    output.flush()
    del output, model
    temporary.replace(path)
    saved = {"path": path.name, "identity": cache_identity, "keys": keys, "shape": shape, "dtype":"float32",
             "sha256": G4.digest(path), "g11_reused":len(old_keys), "inferred_train":len(missing),
             "reused_complete_cache":False}
    G4.save_json(index,saved)
    return saved


class CachedDataset(g9.DATASET):
    def __init__(self, archive, records, size, paths, positions, training=False):
        super().__init__(archive, records, size, training)
        for row in records:
            member_guard(row)
        self.maps = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
        self.positions = positions

    def __getitem__(self, i):
        if self.zip is None:
            self.zip = ZipFile(self.path)
        row = self.records[i]
        rgb, mask = load_pair(self.zip, row)
        x,y = transform_pair(rgb, mask, self.size)
        index = self.positions[row["key"]]
        z = torch.from_numpy(np.stack([value[index] for value in self.maps]))
        return torch.cat((x,z), dim=0), y, None if self.training else mask, row["key"]


def vote(logits, members):
    return g11.soft_vote(logits[:, list(members)].transpose(0,1))


@torch.inference_mode()
def replay(archive, data, paths, positions):
    archived = {r["model"]:r for r in G4.rows(g11.OUT/"comparison.csv")}
    current = {code:{} for code in VOTES}
    for split, records in data.items():
        ds = CachedDataset(archive, records, 512, paths, positions)
        sums = torch.zeros(3,device="cuda")
        images = defaultdict(list)
        try:
            for x,y,(truth,),_ in G4.loader(ds,1,42):
                x,y = x.cuda(non_blocking=True),y.cuda(non_blocking=True)
                gt = truth.astype(bool)
                edge = gt & ~g11.metrics._erode(gt,1)
                near = cv2.dilate(edge.astype(np.uint8),g11.RADIUS_2).astype(bool)
                for i,(code,members) in enumerate(VOTES.items()):
                    z = vote(x[:,3:],members)
                    sums[i] += loss_parts(z,y)[0].sum()
                    pred = (resized(z[:,None], gt.shape)[0].sigmoid() >= .5).cpu().numpy()
                    counts = g11.boundary_counts(pred,gt,edge,near) if split=="val" else g11.metrics.counts(pred,gt)
                    images[code].append(scores(counts))
        finally:
            ds.close()
        prefix = "val" if split=="val" else "monitor"
        for i,code in enumerate(VOTES):
            current[code][f"{prefix}_loss"] = float(sums[i]/len(records))
            for measure in ("dice","iou",*(() if split!="val" else ("bf1_2px",))):
                current[code][f"{prefix}_{measure}"] = float(np.mean([r[measure] for r in images[code]]))
    result = []
    for code, measures in current.items():
        for measure in ("loss","dice","iou"):
            measures[f"{measure}_gap"] = abs(measures[f"monitor_{measure}"]-measures[f"val_{measure}"])
        delta = max(abs(measured - float(archived[code][key])) for key,measured in measures.items())
        require(delta < 1e-5, f"{code}: G11 replay mismatch ({delta})")
        result.append({"model":code, **measures, "max_absolute_replay_delta":delta})
    from .g7_boundary_report import csv_out
    csv_out(REPORT/"g11_equal_vote_replay.csv",result)
    return result


def setup(config):
    student=jrc.JRCChoquet().cuda()
    model=NativeEMA(student)
    opt=torch.optim.AdamW(student.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
    def schedule(epoch):
        if epoch<config["warmup"]:
            return (epoch+1)/config["warmup"]
        progress=(epoch-config["warmup"])/max(1, config["epochs"]-config["warmup"]-1)
        return .5*(1+math.cos(math.pi*min(1,progress)))
    return model,opt,torch.optim.lr_scheduler.LambdaLR(opt,schedule),torch.amp.GradScaler("cuda",init_scale=4096)


def grad_norm(parameters):
    values=[p.grad.detach().float().norm() for p in parameters if p.grad is not None]
    return float(torch.stack(values).norm()) if values else 0.


def optimize(model,opt,scaler,batches,config,progress=None,on_update=None):
    model.train()
    opt.zero_grad(set_to_none=True)
    totals=torch.zeros(5,device="cuda")
    seen,updates,attempts=0,0,0
    norms = {}
    window=config["batch"]*config["accumulation"]
    for step,(x,y,_,_) in enumerate(batches,1):
        if (step-1)%config["accumulation"]==0:
            samples=min(window,len(batches.dataset)-seen)
        x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        with torch.autocast("cuda",dtype=torch.float16):
            out=model(pixel_values=x,target=y)
        total=out.segmentation_loss+config["lambda_risk"]*out.risk_loss
        require(torch.isfinite(total), "Nonfinite F6 loss")
        scaler.scale(total*len(x)/samples).backward()
        _,bce,dice=loss_parts(out.logits.detach()[:,0],y)
        totals+=torch.stack((total.detach()*len(x),bce.sum(),dice.sum(),
                             out.segmentation_loss.detach()*len(x),out.risk_loss.detach()*len(x)))
        seen+=len(x)
        if step%config["accumulation"]==0 or step==len(batches):
            scaler.unscale_(opt)
            attempts+=1
            if attempts<=2:
                norms={"risk_encoder":grad_norm(model.student.encoder.parameters()),
                       "risk_head":grad_norm(model.student.risk_head.parameters()),
                       "capacity":grad_norm(model.student.capacity_head.parameters())}
            old=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()>=old:
                updates+=1
                model.update(config["ema_decay"])
                if on_update:
                    on_update(seen,updates,norms)
            opt.zero_grad(set_to_none=True)
        if step==1 or step%200==0 or step==len(batches):
            if progress:
                progress(step,len(batches),seen,float(totals[0]/seen))
            g9.baseline.temperature_guard()
    require(updates>0,"No optimizer update during F6 training")
    result=dict(zip(("loss","bce","dice","segmentation","risk"),(totals/seen).tolist(),strict=True))
    return {**result,"gradient_norms":norms,"optimizer_attempts":attempts},updates


def smoke(archive, rows, paths, positions, config):
    G4.seed_all(42)
    model,opt,_,scaler=setup(config)
    examples=[r for r in rows if r["split"]=="train"][:8]
    ds=CachedDataset(archive,examples,512,paths,positions,True)
    x,y,_,_=next(iter(G4.loader(ds,1,42)))
    require(x.shape==(1,6,512,512) and y.shape==(1,512,512),"F6 data alignment")
    x=x.cuda()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
        ans=model(pixel_values=x)
        reference=vote(x[:,3:],VOTES["E3"])
        delta=float((ans.logits[:,0].sigmoid()-reference.sigmoid()).abs().max())
        require(delta < 5e-7 and ans.log_risk.shape==(1,16,16,16),"Initialization E3 parity failed")
    before=g9.tensor_fingerprint(model.student)
    result,updates=optimize(model,opt,scaler,G4.loader(ds,1,42),config)
    ds.close()
    require(updates==1 and before!=g9.tensor_fingerprint(model.student)
            and all(math.isfinite(v) and v>0 for v in result["gradient_norms"].values()),
            "F6 CUDA smoke did not update all objectives")
    return {"state":"PASS","e3_initial_probability_max_error":delta,"parameters":sum(p.numel() for p in model.student.parameters()),
            "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
            "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,"optimizer_updates":updates,**result}


def train(config,dev,archive,paths,positions,identity,proof):
    from .g11f_report import finish
    measured, trained = {}, {}
    first=True
    def init(cfg):
        return setup(cfg)
    def dataset(a,rows,size,training=False):
        return CachedDataset(a,rows,size,paths,positions,training)
    def update(seen,count,norms):
        nonlocal first
        if first:
            first=False
            G4.log(f"F6 actual training optimizer and EMA update verified; images={seen}, updates={count}")
    def optimize_epoch(model,opt,scaler,batches,config,progress):
        result,updates=optimize(model,opt,scaler,batches,config,progress,update)
        trained.update(result)
        return result,updates
    def evaluate(model,batch,config,boundaries=False,callback=None):
        split=batch.dataset.records[0]["split"]
        require(split in ("train","val") and not batch.dataset.training,"TEST_LOCKED evaluator")
        result=EVAL(model,batch,config,boundaries,callback)
        require(result["images"]==(512 if split=="train" else 749),"Unexpected evaluation count")
        measured[split]=result
        return result
    def checkpoint(model,opt,sch,scaler,ident,history,best,anchor,stale,reason,peak):
        row=history[-1]
        row.update(training_segmentation=trained["segmentation"],training_risk=trained["risk"],
                   optimizer_attempts=trained["optimizer_attempts"], gradient_norms=trained["gradient_norms"],
                   iou_gap=abs(row["train_monitor_iou"]-row["validation_iou"]),
                   monitor_bce=measured["train"]["bce"], val_bce=measured["val"]["bce"],
                   peak_allocated_mib=peak,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        rng=np.random.get_state()
        return {**SAVE(model,opt,sch,scaler,ident,history,best,anchor,stale,reason,peak),
                "rng":{"python":random.getstate(),"numpy":[rng[0],rng[1].tolist(),*rng[2:]],
                       "torch":torch.random.get_rng_state(),"cuda":torch.cuda.get_rng_state_all()},
                "ema_evaluation":True}
    def restore(path,model,opt,sch,scaler,ident):
        result=RESTORE(path,model,opt,sch,scaler,ident)
        require(result["ema_evaluation"],"Resume EMA mismatch")
        rng=result["rng"]
        random.setstate(rng["python"])
        np.random.set_state((rng["numpy"][0],np.array(rng["numpy"][1],dtype=np.uint32),*rng["numpy"][2:]))
        torch.random.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
        return result
    def csv(path,rows,fields=None):
        from .clean_v1 import output_csv
        if rows and "optimization_loss" in rows[0]:
            for target in (RUN/"metrics_history.csv",REPORT/"metrics_history.csv"):
                G4.atomic(target,lambda dest:output_csv(dest,rows))
        output_csv(path,rows,fields)
    def finalizer(model,val,cfg,path,ident,state,attrs):
        G4.heartbeat(RUN,"RUNNING","final_evaluation",epoch=state["epoch"],test_locked=True)
        finish(model,val,cfg,path,ident,state,attrs,proof)
    with patch.multiple(G4,DIRECTORY=BASE,setup=init,DevelopmentDataset=dataset,
                        identity=lambda _:identity,optimize=optimize_epoch,evaluate=evaluate,
                        checkpoint=checkpoint,restore=restore,finish=finalizer,output_csv=csv):
        G4.run_training(config,dev,archive,RUN)


def run_suite():
    from io import StringIO
    buffer=StringIO()
    suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test_g11f_jrc.py")
    result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite)
    (REPORT/"G11F_UNIT_TEST_REPORT.md").write_text(
        "# Kiểm thử toán học và tính tái lập F6\n\n"+buffer.getvalue(),encoding="utf-8")
    require(result.wasSuccessful() and result.testsRun>=10,"F6 mathematical tests failed")
    return result.testsRun


def run():
    contexts=g11.gpu_ready()
    cv2.setNumThreads(2)
    config,cfgs,data,dev,archive,old_keys,old_paths,identity=inputs()
    expected_bytes=len(dev)*512*512*4
    need=sum(max(0, expected_bytes-max((part.stat().st_size if part.is_file() else 0)
             for part in (CACHE/f"{code}_logits.npy", CACHE/f"{code}_logits.partial.npy"))) for code in EXPERTS)
    require(shutil.disk_usage(ROOT).free > max(8*2**30,need+4*2**30),"Insufficient disk for F6 FP32 cache")
    outputs={}
    for code,expert in EXPERTS.items():
        outputs[code]=cache_expert(code,cfgs[expert],dev,archive,old_keys,old_paths[code],identity,contexts)
        gc.collect()
        torch.cuda.empty_cache()
    paths=[CACHE/outputs[code]["path"] for code in EXPERTS]
    positions={key:i for i,key in enumerate(outputs["A"]["keys"])}
    require(all(item["keys"]==outputs["A"]["keys"] for item in outputs.values()), "Caches are not aligned by ID")
    identity["canonical_cache_hashes"]={code:item["sha256"] for code,item in outputs.items()}
    G4.heartbeat(RUN,"RUNNING","equal_vote_replay",test_locked=True)
    replays=replay(archive,data,paths,positions)
    n_tests=run_suite()
    G4.heartbeat(RUN,"RUNNING","cuda_smoke",test_locked=True)
    proof=smoke(archive,dev,paths,positions,config)
    proof["unit_tests"]=n_tests
    G4.save_json(REPORT/"smoke.json",proof)
    G4.save_json(REPORT/"prediction_provenance.json",{**identity,"cache":outputs,"replay":replays})
    from .g11f_report import preflight
    preflight(proof, outputs, replays)
    gc.collect()
    torch.cuda.empty_cache()
    G4.heartbeat(RUN,"RUNNING","training_preflight_passed",test_locked=True)
    train(config,dev,archive,paths,positions,identity,proof)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for path in (RUN,CACHE,REPORT):
        path.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for name in (BASE/"queue.lock",g9.QUEUE/"queue.lock",g11.OUT/"run.lock",ROOT/"runs/g8_architecture_pilot/queue.lock"):
            locks.enter_context(G4.process_lock(name))
        locks.enter_context(g9.baseline.gpu_locks())
        try:
            if g9.READ(RUN/"status.json",{}).get("state")=="COMPLETED":
                return
            G4.heartbeat(RUN,"RUNNING","verify_provenance",test_locked=True)
            run()
        except Exception as error:
            G4.heartbeat(RUN,"FAILED","error",reason=str(error),test_locked=True)
            traceback.print_exc()
            raise SystemExit(1) from error


if __name__=="__main__":
    main()
