"""Run the selected published models against the frozen G17 evaluator."""

import argparse
import importlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import torch
from torch import nn
from torch.nn import functional as F

from . import g9_g10_pilot as g9, g11_complementarity as g11, g17_training as training
from .g7_crps import inventory, require
from .g17_protocol import G4, OUT, ROOT, RUN, immutable_json, put_csv

JOB = RUN / "published_supplement"
REPORT = OUT / "published_supplement"
VENDOR = ROOT / "third_party/g17_recent"
DEPS = ROOT / "third_party/g17_supplement_deps"
MODELS = {
    "S02": ("ALDNet adapted PDFNet standalone", "ALDNet", "176c8ac8ecf38160e413cba69164ca90f3138f09",
            "GPL-3.0", "Two-class cross entropy; standalone PDFNet on full RGB"),
    "S03": ("UGA-UNet with Boundary Anchoring", "UGA-UNet", "a4ed4439abca224325543fef97f64df795886c30",
            "MIT", "Cross-entropy/Dice plus anchor loss from offline MedSAM uncertainty"),
    "S04": ("Hyperbolic U-Net", "Hyperbolic-U-Net", "bec504e2f4d198ee4c438579b86d72f9d8186d78",
            "MIT", "Author Dice + Focal and RiemannianAdam; fixed FP32"),
    "S05": ("MK-UNet", "MK-UNet", "2fa8b230a057602539af7655203ad434bf56a5b6",
            "BSD-3-Clause", "Author structure loss on the single primary head"),
    "S06": ("FocalTransNet ISIC2018 adaptation", "FocalTransNet", "2e576487749b90e871096c15c628a0f3156e3ccb",
            "MIT", "ISIC 0.8 CE + 0.2 squared-denominator Dice; stage-four window 7 to 16"),
}


def config(code):
    name, repo, commit, license_name, objective = MODELS[code]
    batch = 2 if code=="S02" else 1
    return {**G4.settings()["common"], "id": code, "name": name, "batch": batch, "accumulation": 8//batch,
            "benchmark_sha256": G4.EXPECTED_SHA, "vendor": repo, "commit": commit, "license": license_name,
            "loss": objective, "amp": "float32" if code=="S04" else "float16",
            "initialization": "random, seed 42", "evaluation_loss": "BCEWithLogits + Soft Dice",
            "comparison": "complete-method", "test_locked": True}


def audit_repo(cfg):
    source = VENDOR / cfg["vendor"]
    sha = subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"], text=True).strip()
    status = subprocess.check_output(["git","-C",str(source),"status","--porcelain","-uno"], text=True)
    require(sha==cfg["commit"] and not status.strip() and (source/"LICENSE").is_file(), "Vendor source changed")
    return G4.digest(source/"LICENSE")


def load_source(code):
    root = VENDOR / MODELS[code][1]
    path = root/"PDFNet" if code=="S02" else root
    sys.path.insert(0,str(path))
    try:
        if code=="S02":
            return importlib.import_module("nets.model").PDFnet(), None
        if code=="S04":
            core = importlib.import_module("unet.hyperbolic_unet.model")
            losses = importlib.import_module("losses")
            return core.HUNet(n_channels=3,n_classes=2,curvature=.1,trainable=True,
                             init_feats=8,depth=4,bilinear=False), nn.ModuleList([
                                 losses.DiceLoss("multiclass",from_logits=True),
                                 losses.FocalLoss("multiclass",alpha=.3,gamma=1.33)])
        if code=="S05":
            return importlib.import_module("mkunet_network").MK_UNet(), None
        if code=="S06":
            core = importlib.import_module("networks.Net")
            return core.Net(img_size=512,dim_in=3,dim_out=2,split_size=[1,2,2,16]), None
    finally:
        sys.path.remove(str(path))
    raise ValueError(code)


def isic_loss(raw, target):
    truth = F.one_hot(target.long(),2).movedim(-1,1).float()
    prob = raw.softmax(1)
    axes = (0,2,3)
    dice = (2*(prob*truth).sum(axes)+1e-5)/((prob.square()+truth.square()).sum(axes)+1e-5)
    return .8*F.cross_entropy(raw,target.long())+.2*(1-dice.mean())


class Adapter(nn.Module):
    def __init__(self, code):
        super().__init__()
        self.code = code
        self.net,self.criterion = load_source(code)

    def forward(self,pixel_values,target=None):
        if self.code=="S04":
            with torch.autocast("cuda", enabled=False):
                raw = self.net(pixel_values.float())
        else:
            raw = self.net(pixel_values)
        raw = (raw[0] if isinstance(raw,(list,tuple)) else raw).float()
        logits = raw if self.code=="S05" else raw[:,1:2]-raw[:,0:1]
        loss = None
        if target is not None:
            if raw.shape[-2:]!=target.shape[-2:]:
                raw = F.interpolate(raw,size=target.shape[-2:],mode="bilinear",align_corners=False)
            if self.code=="S02":
                loss = F.cross_entropy(raw,target.long())
            elif self.code=="S04":
                loss = sum(fn(raw,target.long()) for fn in self.criterion)
            elif self.code=="S05":
                mask = target[:,None].float()
                weight = 1+5*(F.avg_pool2d(mask,31,stride=1,padding=15)-mask).abs()
                loss = training.structure_loss(raw,mask,weight)
            elif self.code=="S06":
                loss = isic_loss(raw,target)
        return SimpleNamespace(logits=logits,objective=loss)


def setup(cfg):
    G4.seed_all(42)
    if cfg["id"]!="S04":
        with patch.object(g9.baseline,"build",lambda *_:Adapter(cfg["id"])):
            return g9.baseline.setup(cfg)
    from hypll.optim import RiemannianAdam
    import math
    model = Adapter("S04").cuda()
    opt = RiemannianAdam(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    def lr(epoch):
        if epoch<cfg["warmup"]:
            return (epoch+1)/cfg["warmup"]
        fraction = min(1,(epoch-cfg["warmup"])/(cfg["epochs"]-cfg["warmup"]-1))
        floor = cfg["min_lr"]/cfg["lr"]
        return floor+(1-floor)*(1+math.cos(math.pi*fraction))/2
    return model,opt,torch.optim.lr_scheduler.LambdaLR(opt,lr),torch.amp.GradScaler("cuda",enabled=False)


def smoke(cfg,dev,archive):
    torch.cuda.reset_peak_memory_stats()
    model,opt,_,scaler = setup(cfg)
    sample = g9.DATASET(archive,[r for r in dev if r["split"]=="train"][:8],512,True)
    try:
        _,updates = g9.baseline.optimize_native(model,opt,scaler,G4.loader(sample,cfg["batch"],42),cfg)
        require(updates==1 and bool(opt.state),"No finite CUDA optimizer update")
        sample_eval = g9.DATASET(archive,sample.records[:1],512)
        try:
            result = G4.evaluate(model,G4.loader(sample_eval,1,42),cfg,boundaries=True)
        finally:
            sample_eval.close()
    finally:
        sample.close()
    return dict(state="PASS",parameters=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,eval_images=result["images"])


def run(smoke_only):
    require(g9.READ(RUN/"COMPLETED.json")["summary_sha256"]==G4.digest(OUT/"summary.json") and
            g9.READ(RUN/"neural"/"COMPLETED.json")["summary_sha256"]==G4.digest(OUT/"neural"/"summary.json"),
            "G17 completion checksum differs")
    dev,archive = inventory(check_archive=True)
    monitor = {r["key"] for r in G4.rows(g9.MONITOR)}
    require(len(monitor)==512,"Monitor size differs")
    contexts = g11.gpu_ready()
    source = {p.name:G4.digest(p) for p in (Path(__file__),Path(training.__file__),Path(G4.__file__))}
    cfgs = {code:config(code) for code in MODELS}
    immutable_json(REPORT/"configurations_v2.json",cfgs)
    smoke_file = REPORT/"smokes_v2.json"
    preflight = g9.READ(smoke_file,{})
    prior = g9.READ(REPORT/"configurations.json",{})
    for code, result in g9.READ(REPORT/"smokes.json",{}).items():
        if code not in preflight and prior.get(code)==cfgs[code] and result["commit"]==cfgs[code]["commit"]:
            preflight[code] = result
    for code,cfg in cfgs.items():
        license_sha = audit_repo(cfg)
        if code in preflight:
            continue
        G4.heartbeat(JOB,"RUNNING","cuda_smoke",model=code,test_locked=True)
        if code=="S03":
            result = dict(state="BLOCKED",reason="Official anchor requires offline MedSAM uncertainty; verified MedSAM weights and aligned Train-only maps are missing.")
        else:
            g11.gpu_ready(contexts)
            try:
                result = smoke(cfg,dev,archive)
            except (ImportError,RuntimeError,ValueError,AttributeError,AssertionError,TypeError) as error:
                result = dict(state="BLOCKED",reason=f"{type(error).__name__}: {error}")
            training.clear_cuda()
        preflight[code] = {**result,"commit":cfg["commit"],"license_sha256":license_sha}
        G4.save_json(smoke_file,preflight)
    G4.save_json(smoke_file,preflight)
    selected = [code for code in MODELS if preflight[code]["state"]=="PASS"]
    immutable_json(REPORT/"queue_v2.json",dict(selected=selected, sources=source, test_locked=True))
    if smoke_only:
        G4.heartbeat(JOB,"READY","preflight_complete",selected=selected,test_locked=True)
        return
    for code in selected:
        with patch.multiple(training,RUN=JOB,setup_emcad=setup):
            training.fit_segmenter(cfgs[code],dev,archive,None,None,monitor,preflight[code],source,contexts)
        training.clear_cuda()
    output = []
    for code in selected:
        report_file = JOB / code / "checkpoint_comparison.json"
        result = g9.READ(report_file)
        for policy,checkpoint in result["checkpoints"].items():
            row = checkpoint["history"]
            macro = checkpoint["metrics"]["macro"]
            output.append(dict(model=code,name=MODELS[code][0],policy=policy,epoch=checkpoint["epoch"],
                dice=macro["dice"],iou=macro["iou"],bf1_2px=macro["bf1_2px"],loss_gap=row["loss_gap"],
                dice_gap=row["f1_gap"],iou_gap=abs(row["train_monitor_iou"]-row["validation_iou"]),
                fit_s=result["elapsed_training_s"],peak_mib=result["peak_mib"]))
    put_csv(REPORT/"validation.csv",output)
    G4.save_json(JOB/"COMPLETED.json",dict(selected=selected,test_locked=True))
    G4.heartbeat(JOB,"COMPLETED","report_ready",selected=selected,test_locked=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only",action="store_true")
    args = parser.parse_args()
    JOB.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    if DEPS.is_dir():
        sys.path.append(str(DEPS))
    previous = g9.READ(JOB/"status.json",{})
    if not args.smoke_only and previous.get("phase")=="cuda_smoke" and previous.get("state")=="RUNNING":
        try:
            process = psutil.Process(previous["pid"])
            command = process.cmdline()
            if "src.plantseg.g17_supplement" in command and "--smoke-only" in command:
                import os
                G4.save_json(JOB/"handoff.json",dict(state="WAITING",pid=os.getpid(),preflight_pid=process.pid,
                                                    test_locked=True))
                process.wait()
        except psutil.NoSuchProcess:
            pass
    with G4.process_lock(JOB/"run.lock"), g9.baseline.gpu_locks():
        if not (JOB/"COMPLETED.json").exists():
            try:
                run(args.smoke_only)
            except Exception as error:
                G4.heartbeat(JOB,"FAILED","pipeline_error",reason=str(error),test_locked=True)
                raise


if __name__=="__main__":
    main()
