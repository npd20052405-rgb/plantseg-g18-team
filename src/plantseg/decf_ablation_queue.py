"""Verify frozen G11 inputs and run C7 and four JRC ablations sequentially."""
import gc
from contextlib import ExitStack
from io import StringIO
import math
from pathlib import Path
import shutil
import traceback
import unittest
from unittest.mock import patch
from zipfile import BadZipFile

import cv2
import numpy as np
import torch

from . import decf_ablation_models as models, g11f_runner as f6, g11_complementarity as g11
from . import g9_g10_pilot as g9, jrc_choquet as jrc
from .g10_residual import NativeEMA
from .g11f_report import QUALITY
from .g7_crps import require
from .g8_runner import macs

G4, ROOT = f6.G4, f6.ROOT
QUEUE = ROOT/"runs/g13_decf"
DECF = ROOT/"reports/g13_decf"
ABLATION = ROOT/"reports/g11_fuzzy_ablation"
COMBINED = ROOT/"reports/g13_decf_jrc_ablation"
ORDER = {
    "C7": QUEUE/"C7_FULL_SEED42",
    "F6-A1": ROOT/"runs/g11_fuzzy_ablation/F6_A1_NO_JOINT_RISK",
    "F6-A2": ROOT/"runs/g11_fuzzy_ablation/F6_A2_STATIC_CAPACITY",
    "F6-A3": ROOT/"runs/g11_fuzzy_ablation/F6_A3_SECOND_ORDER",
    "F6-A4": ROOT/"runs/g11_fuzzy_ablation/F6_A4_ADDITIVE_ONLY",
}


def shared_inputs(contexts):
    config, expert_configs, splits, dev, archive, native_ids, native, frozen = f6.inputs()
    require(f6.g9.READ(f6.RUN/"status.json")["state"] == "COMPLETED", "F6 Full is incomplete")
    previous = g9.READ(f6.REPORT/"prediction_provenance.json")
    require(all(previous.get(k) == v for k,v in frozen.items()), "F6 Full provenance mismatch")
    summary = g9.READ(f6.REPORT/"evaluation_summary.json")
    require(summary["test_locked"], "F6 Validation report must be test-locked")
    history = G4.rows(f6.RUN/"metrics_history.csv")
    best, primary = G4.selected_epochs([{k:float(row[k]) for k in ("validation_f1","loss_gap","f1_gap")}
                                        for row in history])
    expected = {**frozen, "canonical_cache_hashes":previous["canonical_cache_hashes"]}
    ids = [r["key"] for r in dev]
    val_ids = {r["key"] for r in splits["val"]}
    f6_files = {}
    for policy,epoch,filename in (("constrained",primary,"best_gap_constrained.pt"),
                                  ("unconstrained",best,"best_val_dice.pt")):
        selected = summary["results"][policy]
        path = f6.RUN/filename
        sha = G4.digest(path)
        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        require(checkpoint["identity"] == expected and checkpoint["epoch"] == selected["epoch"] == epoch
                and selected["checkpoint_sha256"] == sha and "avg_0" in checkpoint["model"],
                f"F6 {policy} checkpoint mismatch")
        del checkpoint
        per_image = f6.REPORT/f"{policy}_validation_per_image.csv"
        rows = G4.rows(per_image)
        require(len(rows) == len(val_ids) and {r["key"] for r in rows} == val_ids
                and all(abs(float(np.mean([float(r[k]) for r in rows]))-selected[k]) < 1e-8 for k in QUALITY)
                and abs(float(history[epoch-1]["validation_f1"])-selected["dice"]) < 1e-8,
                f"F6 {policy} replay rows mismatch")
        f6_files[policy] = {"checkpoint_sha256":sha,"per_image_sha256":G4.digest(per_image),"epoch":epoch}
    cache_identity = {k:frozen[k] for k in ("benchmark","experts","preprocess","logits","torch","test_locked")}
    paths, caches = [], {}
    for code,expert in f6.EXPERTS.items():
        path = f6.CACHE/f"{code}_logits.npy"
        found = g11.cache_fingerprint(path,f6.CACHE/f"{code}_logits_index.json",cache_identity,ids)
        source = "G11-F"
        if found is None:
            recovered = QUEUE/"recovered_cache"
            recovered.mkdir(exist_ok=True)
            require(shutil.disk_usage(ROOT).free > 8*2**30, "Insufficient disk for cache repair")
            with patch.multiple(f6,CACHE=recovered,RUN=QUEUE):
                found = f6.cache_expert(code,expert_configs[expert],dev,archive,native_ids,native[code],frozen,contexts)
            path = recovered/found["path"]
            source = "regenerated affected expert cache"
        require(found["sha256"] == previous["canonical_cache_hashes"][code]
                and found["shape"] == [len(ids),512,512] and found["keys"] == ids,
                f"Expert {code} cache differs from historical F6")
        paths.append(path)
        caches[code] = dict(path=str(path),sha256=found["sha256"],source=source,rows=len(ids))
    identity = {"benchmark":frozen["benchmark"],"monitor":frozen["monitor"],"experts":frozen["experts"],
                "caches":{k:r["sha256"] for k,r in caches.items()},"f6_reuse":f6_files,
                "implementation":{name:G4.digest(Path(__file__).with_name(name)) for name in
                    ("decf_ablation_queue.py","decf_ablation_models.py","decf_ablation_reporting.py")},
                "f6_reference_summary_sha256":G4.digest(f6.REPORT/"evaluation_summary.json"),
                "g11_reference_sha256":frozen["g11_comparison_sha256"],"torch":frozen["torch"],
                "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(),"test_locked":True}
    G4.save_json(COMBINED/"prediction_provenance.json",dict(identity,cached=caches))
    return config,splits,dev,archive,paths,{k:i for i,k in enumerate(ids)},native_ids,native,identity


def setup(config):
    model = NativeEMA(models.build(config["variant"]).cuda())
    opt = torch.optim.AdamW(model.student.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
    def factor(epoch):
        if epoch < config["warmup"]:
            return (epoch+1)/config["warmup"]
        step = (epoch-config["warmup"])/max(1,config["epochs"]-config["warmup"]-1)
        return .5*(1+math.cos(math.pi*min(1,step)))
    return model,opt,torch.optim.lr_scheduler.LambdaLR(opt,factor),torch.amp.GradScaler("cuda",init_scale=4096)


def optimize(model,opt,scaler,batches,config,epoch,progress=None,on_update=None):
    model.train()
    opt.zero_grad(set_to_none=True)
    weights = ({k:config[f"lambda_{k}"]*min(epoch/config["penalty_ramp"],1)
                for k in ("recovery","preservation")}
               if config["variant"] == "C7" else {"risk":config["lambda_risk"]})
    totals, norms = {}, {}
    seen = attempts = updates = 0
    window = config["batch"]*config["accumulation"]
    for step,(x,y,_,_) in enumerate(batches,1):
        if (step-1)%config["accumulation"] == 0:
            samples = min(window,len(batches.dataset)-seen)
        x,y = x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        with torch.autocast("cuda",dtype=torch.float16):
            parts = model(pixel_values=x,target=y).parts
        total = parts["segmentation"] + sum(weight*parts[k] for k,weight in weights.items() if k in parts)
        require(bool(total.isfinite()), "Nonfinite training objective")
        scaler.scale(total*len(x)/samples).backward()
        for k,value in {"loss":total,**parts}.items():
            totals[k] = totals.get(k,0)+len(x)*value.detach()
        seen += len(x)
        if step%config["accumulation"] == 0 or step == len(batches):
            scaler.unscale_(opt)
            attempts += 1
            if attempts <= 2:
                norms = {name:f6.grad_norm(module.parameters()) for name,module in model.student.named_children()}
                if config["variant"] == "F6-A2":
                    norms = {"global_capacity":f6.grad_norm((model.student.raw,))}
            previous = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= previous:
                updates += 1
                model.update(config["ema_decay"])
                if on_update:
                    on_update(seen,updates,norms)
            opt.zero_grad(set_to_none=True)
        if step == 1 or step%200 == 0 or step == len(batches):
            if progress:
                progress(step,len(batches),seen,float(totals["loss"]/seen))
            g9.baseline.temperature_guard()
    require(updates > 0,"No finite optimizer update")
    return {"risk":None,**{k:float(value/seen) for k,value in totals.items()},
            "gradient_norms":norms,"optimizer_attempts":attempts,"loss_weights":weights},updates


def smoke(config,dev,archive,paths,positions):
    code = config["variant"]
    G4.seed_all(42)
    torch.cuda.reset_peak_memory_stats()
    model,opt,_,scaler = setup(config)
    train_rows = [r for r in dev if r["split"] == "train"][:16]
    data = f6.CachedDataset(archive,train_rows,512,paths,positions,True)
    try:
        x,y,_,_ = next(iter(G4.loader(data,1,42)))
        require(x.shape == (1,len(paths)+3,512,512) and y.shape == (1,512,512),"Geometry or input channels mismatch")
        x = x.cuda()
        model.eval()
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            result = model(pixel_values=x)
            vote = g11.soft_vote(x[:,3:].transpose(0,1))
            delta = float((result.logits[:,0].sigmoid()-vote.sigmoid()).abs().max())
            require(delta < 5e-7 and result.logits.shape == (1,1,512,512),"Initialization differs from equal voting")
        complexity = macs(model,x)
        before = g9.tensor_fingerprint(model.student)
        parts,updates = optimize(model,opt,scaler,G4.loader(data,1,42),config,epoch=1)
        require(updates == 2 and before != g9.tensor_fingerprint(model.student)
                and all(math.isfinite(v) and v > 0 for v in parts["gradient_norms"].values()),
                f"{code}: smoke did not update all expected branches: {parts['gradient_norms']}")
        return dict(state="PASS",init_probability_max_error=delta,updates=updates,
                    trainable_parameters=sum(p.numel() for p in model.student.parameters()),
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,**complexity,**parts)
    finally:
        data.close()


def tests():
    result = {}
    suites = {"shared":("test_g11f_jrc.py",None),"C7":("test_decf_ablation.py","TestDECF"),
              "ablations":("test_decf_ablation.py","TestAblations")}
    for key,(pattern,tag) in suites.items():
        tests_found = unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=pattern)
        if tag:
            tests_found = unittest.TestSuite(case for module in tests_found for group in module
                                             for case in group if type(case).__name__ == tag)
        output = StringIO()
        run = unittest.TextTestRunner(stream=output,verbosity=2).run(tests_found)
        result[key] = {"passed":run.wasSuccessful() and run.testsRun > 0,"n":run.testsRun}
        path = DECF/"G13_UNIT_TEST_REPORT.md" if key == "C7" else COMBINED/f"tests_{key}.txt"
        path.write_text(output.getvalue(),encoding="utf-8")
    G4.save_json(COMBINED/"unit_tests.json",result)
    require(result["shared"]["passed"],"Shared G11-F mathematical or resume tests failed")
    return result


def train(code,config,dev,archive,paths,positions,identity,proof,references):
    from . import g11f_report
    from .decf_ablation_reporting import finish
    path = ORDER[code]
    report = DECF if code == "C7" else ABLATION/code
    report.mkdir(parents=True,exist_ok=True)
    optimizer_state = {}
    def initialize(cfg):
        result = setup(cfg)
        optimizer_state["scheduler"] = result[2]
        return result
    def step(model,opt,scaler,batches,cfg,progress,on_update):
        epoch = optimizer_state["scheduler"].last_epoch+1
        parts,updates = optimize(model,opt,scaler,batches,cfg,epoch,progress,on_update)
        optimizer_state["objective"] = {f"training_{k}":parts[k] for k in ("recovery","preservation","loss_weights") if k in parts}
        return parts,updates
    def checkpoint(model,opt,sch,scaler,ident,history,best,anchor,stale,reason,peak):
        history[-1].update(optimizer_state["objective"])
        return original_save(model,opt,sch,scaler,ident,history,best,anchor,stale,reason,peak)
    def report_finish(model,val,cfg,path,ident,state,attrs,proof):
        finish(code,model,val,cfg,path,report,ident,state,proof,references)
    original_save = f6.SAVE
    with patch.multiple(f6,RUN=path,BASE=path.parent,REPORT=report,setup=initialize,optimize=step,SAVE=checkpoint), \
            patch.object(g11f_report,"finish",report_finish):
        f6.train(config,dev,archive,paths,positions,identity,proof)


def execute():
    from .decf_ablation_reporting import combined
    contexts = g11.gpu_ready()
    cv2.setNumThreads(2)
    args = shared_inputs(contexts)
    cfg,splits,dev,archive,paths,positions,native_ids,native,identity = args
    G4.heartbeat(QUEUE,"RUNNING","replay",test_locked=True)
    with patch.object(f6,"REPORT",COMBINED):
        replay = f6.replay(archive,splits,paths,positions)
    G4.log(f"E1/E2/E3 replay passed and F6 Full verified: {identity['f6_reuse']}")
    suite = tests()
    configs = {code:{**cfg,"variant":code,"id":path.name,"name":code,
                     "lambda_risk":cfg["lambda_risk"] if code in ("F6-A3","F6-A4") else 0.,**({
                     "lambda_recovery":.1,"lambda_preservation":.1,"penalty_ramp":3} if code == "C7" else {})}
               for code,path in ORDER.items()}
    proofs, failures = {}, {}
    for code,path in ORDER.items():
        proof_path = path/"smoke.json"
        signature = {**identity,"configuration":configs[code]}
        old = g9.READ(proof_path,{})
        if old.get("identity") == signature and old.get("state") == "PASS":
            proofs[code] = old
            continue
        G4.heartbeat(QUEUE,"RUNNING","cuda_smoke",variant=code,test_locked=True)
        if not suite["C7" if code == "C7" else "ablations"]["passed"]:
            failures[code] = "Required unit tests failed"
            continue
        try:
            proofs[code] = dict(smoke(configs[code],dev,archive,paths[:2] if code == "C7" else paths,positions),
                                identity=signature)
            G4.save_json(proof_path,proofs[code])
            G4.log(f"CUDA smoke PASS {code}; trainable {proofs[code]['trainable_parameters']}")
        except Exception as error:
            failures[code] = f"CUDA smoke: {error}"
            traceback.print_exc()
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    G4.save_json(COMBINED/"preflight.json",dict(replay=replay,f6_reuse=identity["f6_reuse"],unit_tests=suite,
                  smoke={k:{field:r[field] for field in ("state","trainable_parameters","init_probability_max_error")}
                         for k,r in proofs.items()},blocked=failures,test_locked=True))
    from .g7_boundary_report import table
    (DECF/"G13_SMOKE_REPORT.md").write_text("# Smoke test CUDA\n\n"+table(["Cấu hình","Kết quả","Tham số học"],
        [(k,proofs[k]["state"],proofs[k]["trainable_parameters"]) if k in proofs else (k,failures[k],None)
         for k in ORDER])+"\n",encoding="utf-8")
    references = (native_ids,native,{r["key"] for r in splits["val"]})
    for code,path in ORDER.items():
        status = g9.READ(path/"status.json",{})
        if status.get("state") == "COMPLETED":
            result = g9.READ(path/"evaluation_summary.json")
            require(result["identity"] == {**identity,"configuration":configs[code]},f"{code} completed run provenance changed")
            for item in result["checkpoints"].values():
                if item.get("epoch"):
                    require(G4.digest(path/item["checkpoint"]) == item["checkpoint_sha256"]
                            and G4.digest(path/item["per_image_path"]) == item["per_image_sha256"],f"{code} completed artifact changed")
            G4.log(f"{code}: reused completed result")
            continue
        if code in failures:
            G4.heartbeat(path,"BLOCKED","preflight",reason=failures[code],test_locked=True)
            continue
        G4.heartbeat(QUEUE,"RUNNING","train_and_evaluate",variant=code,test_locked=True)
        try:
            G4.heartbeat(path,"RUNNING","setup",test_locked=True)
            train(code,configs[code],dev,archive,paths[:2] if code == "C7" else paths,positions,
                  proofs[code]["identity"],proofs[code],references)
            if g9.READ(path/"status.json")["state"] == "INTERRUPTED":
                G4.heartbeat(QUEUE,"INTERRUPTED","safe_stop",variant=code,test_locked=True)
                return
        except Exception as error:
            if isinstance(error, (FileNotFoundError, BadZipFile)) or any(token in str(error).lower() for token in
                    ("test_locked","provenance","evaluation replay","train-monitor","canonical cache")):
                raise
            G4.heartbeat(path,"FAILED","run_error",reason=str(error),test_locked=True)
            traceback.print_exc()
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    G4.heartbeat(QUEUE,"RUNNING","combined_report",test_locked=True)
    outcome = combined(ORDER,DECF,ABLATION,COMBINED)
    complete = all(r == "COMPLETED" for r in outcome.values())
    G4.heartbeat(QUEUE,"COMPLETED" if complete else "COMPLETED_WITH_FAILURES","report_ready",runs=outcome,test_locked=True)


def main():
    for path in (QUEUE,DECF,ABLATION,COMBINED,*ORDER.values()):
        path.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for path in (QUEUE/"queue.lock",f6.BASE/"queue.lock",g9.QUEUE/"queue.lock",
                     g11.OUT/"run.lock",ROOT/"runs/g8_architecture_pilot/queue.lock"):
            locks.enter_context(G4.process_lock(path))
        locks.enter_context(g9.baseline.gpu_locks())
        try:
            if g9.READ(QUEUE/"status.json",{}).get("state") == "COMPLETED":
                return
            G4.heartbeat(QUEUE,"RUNNING","verify_provenance",test_locked=True)
            execute()
        except Exception as error:
            G4.heartbeat(QUEUE,"FAILED","shared_error",reason=str(error),test_locked=True)
            raise


if __name__ == "__main__":
    main()
