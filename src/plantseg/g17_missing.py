"""Deferred S03/S04 jobs, isolated from the original published queue."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import torch
from torch import nn

from . import g17_supplement as published, g17_training as training, g17_uga_cache as uga
from . import g9_g10_pilot as g9, g11_complementarity as g11
from .g7_crps import inventory, require
from .g17_protocol import G4, OUT, ROOT, RUN, immutable_json, put_csv

JOB = RUN/"published_missing"
REPORT = OUT/"published_missing"
CACHE = JOB/"uncertainty"
PARENT = published.JOB
PARENT_MODULE = "src.plantseg.g17_supplement"
WEIGHTS = published.VENDOR/"MedSAM"
VENDOR = published.VENDOR/"UGA-UNet"
ANCHOR = dict(rin=3,rout=8,q_low=.2,q_high=.8,margin=.3,lam_bg=.25,min_pts=10)
SOURCE_DATASET = g9.DATASET


def raw_tensor(value):
    from hypll.tensors import ManifoldTensor
    return value.tensor if isinstance(value,ManifoldTensor) else value


def counts(model):
    seen = {}
    for param in model.parameters():
        p = raw_tensor(param)
        key = (p.device,p.untyped_storage().data_ptr(),p.storage_offset(),tuple(p.shape),p.stride())
        size,trainable = seen.get(key,(p.numel(),False))
        seen[key] = size, trainable or p.requires_grad
    return dict(parameters=sum(n for n,_ in seen.values()),trainable=sum(n for n,t in seen.values() if t))


def plain_state(_model,state,_prefix,_metadata):
    # HyPLL detaches to a ManifoldTensor. Store numeric values only; the model
    # constructor restores the manifold, and its copy_ loads the saved values.
    for key,value in state.items():
        state[key] = raw_tensor(value)


class AnchorAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        from ugaunet.models.ugaunet import UGAUNet
        from ugaunet.losses import LossCEDice, anchor_loss_from_maps
        self.net = UGAUNet(mode="fusion",in_channels=3,n_classes=2,base_ch=32,num_bottleneck_blocks=2)
        self.segment = LossCEDice(w_ce=1.,w_dice=1.)
        self.anchor = anchor_loss_from_maps
        self.alpha,self.uncertainty = 0.,None

    def forward(self,pixel_values,target=None):
        raw,features = self.net(pixel_values)
        loss = None
        if target is not None:
            truth = target.long()
            loss = self.segment(raw.float(),truth)
            if self.alpha>0:
                require(self.uncertainty is not None,"Missing Train uncertainty map")
                with torch.autocast("cuda",enabled=False):
                    loss = loss+self.alpha*self.anchor(feat=features.float(),gt=truth,
                        u_fg=self.uncertainty,w_fg=None,**ANCHOR)
        return SimpleNamespace(logits=raw.float()[:,1:2]-raw.float()[:,0:1],objective=loss)


class AnchorBatches:
    def __init__(self,batches,model):
        self.batches,self.dataset,self.model = batches,batches.dataset,model

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        for x,y,u,keys in self.batches:
            self.model.uncertainty = torch.stack(u).cuda(non_blocking=True)
            yield x,y,None,keys


NATIVE_OPTIMIZE = g9.baseline.optimize_native


def optimize(model,opt,scaler,batches,config,progress=None):
    if config["id"]=="S03":
        zero_epoch = batches.generator.initial_seed()-43
        warmup = int(.1*config["epochs"])
        model.alpha = .1*max(0,zero_epoch-warmup)/max(1,config["epochs"]-warmup)
        batches = AnchorBatches(batches,model)
    return NATIVE_OPTIMIZE(model,opt,scaler,batches,config,progress)


def dataset(archive,records,size,training=False):
    return uga.AnchorTrain(archive,records,size,CACHE) if training else SOURCE_DATASET(archive,records,size)


def setup(cfg):
    if cfg["id"]=="S04":
        model,opt,sched,scaler = published.setup(cfg)
        model.register_state_dict_post_hook(plain_state)
        return model,opt,sched,scaler
    G4.seed_all(42)
    with patch.object(g9.baseline,"build",lambda *_:AnchorAdapter()):
        return g9.baseline.setup(cfg)


def smoke(cfg, dev, archive):
    """Exercise the actual optimizer and check strict weights-only reload and logits."""
    torch.cuda.reset_peak_memory_stats()
    model,opt,sched,scaler = setup(cfg)
    rows = [r for r in dev if r["split"]=="train"]
    if cfg["id"]=="S03":
        prompted = G4.saved_json(CACHE/"anchor_examples.json")
        selected = set(prompted)
        rows = [r for r in rows if r["key"] in selected]
        require(len(rows)>=8,"Too few nonzero-cache Train samples for anchor smoke")
    source = dataset if cfg["id"]=="S03" else SOURCE_DATASET
    train = source(archive,rows[:8],512,True)
    validation = SOURCE_DATASET(archive,rows[:1],512)
    before = [p.detach().cpu().clone() for p in (raw_tensor(x) for x in model.parameters()) if p.requires_grad]
    try:
        _,updates = optimize(model,opt,scaler,G4.loader(train,1,42+cfg["epochs"]),cfg)
        require(updates==1 and bool(opt.state),"No finite optimizer update")
        after = [raw_tensor(x).detach().cpu() for x in model.parameters() if raw_tensor(x).requires_grad]
        require(any(not torch.equal(a,b) for a,b in zip(before,after,strict=True)),"Parameters did not change")
        model.eval()
        x,_,_,_ = next(iter(G4.loader(validation,1,42)))
        with torch.inference_mode():
            reference = model(pixel_values=x.cuda()).logits.cpu()
        require(torch.isfinite(reference).all() and reference.shape==(1,1,512,512),"Nonfinite or invalid logits")
        peak = torch.cuda.max_memory_allocated()/2**20
        with tempfile.TemporaryDirectory(dir=JOB) as directory:
            file = Path(directory)/"smoke.pt"
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                            scaler=scaler.state_dict()),file)
            del model,opt,sched,scaler
            training.clear_cuda()
            model,opt,sched,scaler = setup(cfg)
            stored = torch.load(file,map_location="cpu",weights_only=True)
            model.load_state_dict(stored["model"],strict=True)
            opt.load_state_dict(stored["opt"])
            sched.load_state_dict(stored["sched"])
            scaler.load_state_dict(stored["scaler"])
            model.eval()
            with torch.inference_mode():
                replay = model(pixel_values=x.cuda()).logits.cpu()
            torch.testing.assert_close(replay,reference,atol=1e-6,rtol=1e-5)
    finally:
        train.close()
        validation.close()
    return dict(state="PASS",**counts(model),optimizer_updates=updates,peak_mib=peak,checkpoint_reload=True)


def wait_parent():
    marker = PARENT/"COMPLETED.json"
    if not marker.is_file():
        parent = G4.saved_json(PARENT/"status.json")
        require(parent["state"] in {"RUNNING","WAITING"},"Parent queue must complete before starting")
        try:
            process = psutil.Process(parent["pid"])
            require(PARENT_MODULE in process.cmdline(),"Parent worker identity differs")
            G4.heartbeat(JOB,"WAITING","published_queue",parent_pid=process.pid,test_locked=True)
            process.wait()
        except psutil.NoSuchProcess:
            pass
    require(marker.is_file(),"Published queue exited before writing its completion marker")


def run(codes=("S04","S03")):
    dev,archive = inventory(check_archive=True)
    monitor = {r["key"] for r in G4.rows(g9.MONITOR)}
    require(len(monitor)==512,"Monitor changed")
    rows = [r for r in dev if r["split"]=="train"]
    contexts = g11.gpu_ready()
    cfgs = {code:published.config(code) for code in codes}
    if "S03" in codes:
        cfgs["S03"].update(anchor=ANCHOR,alpha_max=.1,anchor_warmup_fraction=.1,w_ce=1.,w_dice=1.,
                           prompts=uga.PROMPTS,uncertainty_interpolation="bilinear")
    immutable_json(REPORT/"configurations.json",cfgs)
    sources = {p.name:G4.digest(p) for p in (Path(__file__),Path(uga.__file__),Path(training.__file__))}
    smokes = G4.saved_json(REPORT/"smokes.json",{})
    for code in codes:
        if code in smokes:
            continue
        cfg = cfgs[code]
        audit = None
        G4.heartbeat(JOB,"RUNNING","preflight",model=code,test_locked=True)
        try:
            g11.gpu_ready(contexts)
            license_sha = published.audit_repo(cfg)
            if code=="S03":
                def progress(i,n):
                    G4.heartbeat(JOB,"RUNNING","train_uncertainty",processed=i,total=n,test_locked=True)
                    G4.log(f"UGA-UNet uncertainty {i}/{n}")
                audit = uga.build(rows,archive,WEIGHTS,VENDOR,CACHE,progress)
                examples = []
                for row in rows:
                    _,proof = uga.read_map(CACHE/uga.member_name(row["key"]),row["key"])
                    if not proof["zero"]:
                        examples.append(row["key"])
                    if len(examples)==8:
                        break
                immutable_json(CACHE/"anchor_examples.json",examples)
                training.clear_cuda()
            result = smoke(cfg,dev,archive)
            smokes[code] = dict(**result,license_sha256=license_sha,
                               cache_audit_sha256=G4.digest(CACHE/"audit.json") if audit else None)
        except (ImportError,RuntimeError,ValueError,AttributeError,TypeError,AssertionError,OSError) as error:
            smokes[code] = dict(state="BLOCKED",reason=f"{type(error).__name__}: {error}")
        training.clear_cuda()
        G4.save_json(REPORT/"smokes.json",smokes)
    selected = [code for code in ("S03","S04") if code in smokes and smokes[code]["state"]=="PASS"]
    immutable_json(REPORT/"queue.json",dict(selected=selected,sources=sources,test_locked=True))
    results = []
    for code in selected:
        with patch.multiple(training,RUN=JOB,setup_emcad=setup), patch.object(
                g9.baseline,"optimize_native",optimize), patch.object(g9,"DATASET",dataset if code=="S03" else SOURCE_DATASET):
            _,report = training.fit_segmenter(cfgs[code],dev,archive,None,None,monitor,smokes[code],sources,contexts)
        for policy,result in report["checkpoints"].items():
            h = result["history"]
            metrics = result["metrics"]["macro"]
            results.append(dict(model=code,policy=policy,epoch=result["epoch"],dice=metrics["dice"],iou=metrics["iou"],
                bf1_2px=metrics["bf1_2px"],loss_gap=h["loss_gap"],dice_gap=h["f1_gap"],
                iou_gap=abs(h["train_monitor_iou"]-h["validation_iou"]),fit_s=report["elapsed_training_s"],
                peak_mib=report["peak_mib"]))
        training.clear_cuda()
    put_csv(REPORT/"validation.csv",results)
    G4.save_json(JOB/"COMPLETED.json",dict(selected=selected,test_locked=True))
    G4.heartbeat(JOB,"COMPLETED","report_ready",selected=selected,test_locked=True)


def main():
    JOB.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(VENDOR))
    sys.path.append(str(published.DEPS))
    with G4.process_lock(JOB/"run.lock"):
        try:
            if (JOB/"COMPLETED.json").is_file():
                return
            wait_parent()
            with g9.baseline.gpu_locks():
                run()
        except Exception as error:
            G4.heartbeat(JOB,"FAILED","pipeline_error",reason=str(error),test_locked=True)
            raise


if __name__=="__main__":
    main()
