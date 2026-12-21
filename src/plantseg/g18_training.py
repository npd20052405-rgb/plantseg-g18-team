"""Shared-engine local training, CUDA preflight and resumable prediction caches."""
import time
import random
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from . import g9_g10_pilot as g9, g17_training as trainer, g18_local as local
from .clean_v1 import load_pair
from .g7_crps import member_guard, require
from .g17_protocol import G4, ROOT, immutable_json

RUN = ROOT/"runs/g18_campaign"
OUT = ROOT/"reports/g18_campaign"
WEIGHTS = ROOT/"weights/g18/resnet34-b627a593.pth"
WEIGHT_SHA = "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"
ORIGINAL_OPTIMIZE = g9.baseline.optimize_native


def setup(cfg):
    G4.seed_all(42)
    with patch.object(g9.baseline,"build",lambda *_:local.LocalExpert(WEIGHTS)):
        return g9.baseline.setup(cfg)


class TrainingBatches:
    def __init__(self,batches,model):
        self.batches,self.dataset,self.model = batches,batches.dataset,model
        self.dataset.epoch = batches.generator.initial_seed()-42

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        for x,y,w,keys in self.batches:
            self.model.sample_weight = None if w[0] is None else torch.stack(w).cuda(non_blocking=True)
            yield x,y,None,keys


def optimize(model,opt,scaler,batches,cfg,progress=None):
    return ORIGINAL_OPTIMIZE(model,opt,scaler,TrainingBatches(batches,model),cfg,progress)


def cfg_for(name,batch,weight_sha,amp="float16"):
    variant = name.split("-")[-1]
    return {**G4.settings()["common"],"id":name,"name":f"ResNet34 U-Net {name}","batch":batch,
            "accumulation":8//batch,"amp":amp,"variant":variant,"weights_sha256":weight_sha,
            "initialization":"torchvision ResNet34_Weights.IMAGENET1K_V1, decoder seed 42",
            "loss":"Component-weighted BCE + Soft Dice" if variant=="L2" else "BCE + Soft Dice",
            "validation_view":"global" if variant=="L0" else "tile","test_locked":True}


def preflight(dev,archive,weight_sha):
    attempts = []
    records = [r for r in dev if r["split"]=="train"][:8]
    for batch in (8,4,2,1):
        try:
            torch.cuda.reset_peak_memory_stats()
            cfg = cfg_for("P-L2",batch,weight_sha)
            model,opt,scheduler,scaler = setup(cfg)
            train = local.LocalDataset(archive,records,"L2",True)
            val = local.LocalDataset(archive,records[:1],"L2",False)
            try:
                start = time.perf_counter()
                _,updates = optimize(model,opt,scaler,G4.loader(train,batch,43),cfg)
                torch.cuda.synchronize()
                train_seconds = time.perf_counter()-start
                require(updates==1 and bool(opt.state),"No finite optimizer step during CUDA smoke")
                start = time.perf_counter()
                result = G4.evaluate(model,G4.loader(val,1,42),cfg,boundaries=True)
                tile_seconds = time.perf_counter()-start
            finally:
                train.close()
                val.close()
            require(result["images"]==1,"Invalid CUDA validation smoke")
            proof = dict(batch=batch,amp=cfg["amp"],parameters=sum(p.numel() for p in model.parameters()),
                         trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                         allocated_mib=torch.cuda.max_memory_allocated()/2**20,step8_s=train_seconds,
                         tiled_sample_eval_s=tile_seconds,attempts=attempts)
            del model,opt,scheduler,scaler
            trainer.clear_cuda()
            return proof
        except torch.OutOfMemoryError as error:
            attempts.append(dict(batch=batch,state="OOM",reason=str(error)))
        # Clear outside the exception scope so Python releases CUDA traceback references.
        if "model" in locals():
            del model,opt,scheduler,scaler
        trainer.clear_cuda()
    raise RuntimeError(f"No safe physical batch at 512×512: {attempts}")


def fit(name,dev,archive,split,split_audit,monitor,proof,source,contexts):
    cfg = cfg_for(name,proof["batch"],proof["weights_sha256"],proof["amp"])
    variant = cfg["variant"]
    def data_factory(path,records,_size,training=False):
        return local.LocalDataset(path,records,variant,training)
    def photo_factory(path,records,config):
        return local.LocalDataset(path,records,config["variant"],True)
    def train_setup(config):
        return (*setup(config),{"encoder_sha256":proof["weights_sha256"],"decoder_seed":42})
    def train_optimize(model,opt,scaler,batches,config,progress,on_update):
        result = optimize(model,opt,scaler,batches,config,progress)
        on_update(result[1],{})
        return result
    original_checkpoint = G4.checkpoint
    def checkpoint(*args,**kwargs):
        state = original_checkpoint(*args,**kwargs)
        algorithm,values,position,has_gauss,gauss = np.random.get_state()
        state["rng"] = dict(torch=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                            python=random.getstate(),numpy=(algorithm,values.tolist(),position,has_gauss,gauss),
                            next_epoch_seed=43+state["epoch"])
        return state
    heldout = name.startswith("P-")
    with (patch.multiple(trainer,RUN=RUN,setup_emcad=setup),
          patch.multiple(g9,DATASET=data_factory,PhotometricTrain=photo_factory,setup=train_setup,optimize=train_optimize),
          patch.object(g9.baseline,"optimize_native",optimize),patch.object(G4,"checkpoint",checkpoint)):
        return trainer.fit_segmenter(cfg,dev,archive,split if heldout else None,split_audit,monitor,
                                     {**proof,"init":{"encoder_sha256":proof["weights_sha256"],"decoder_seed":42}},
                                     source,contexts)


@torch.inference_mode()
def cache_local(name,folder,summary,records,archive,proof):
    selected = summary["checkpoints"].get("eligible") or summary["checkpoints"]["unrestricted"]
    keys = [r["key"] for r in records]
    variant = name.split("-")[-1]
    views = ["g"] if variant=="L0" else ["g","t"]
    final = folder/"aligned_logits.npy"
    partial = folder/"aligned_logits.partial.npy"
    status = folder/"aligned_logits.json"
    shape = (len(keys),len(views),512,512)
    identity = dict(keys=keys,sha256=selected["sha256"],shape=list(shape),views=views,
                    checkpoint_policy="eligible" if "eligible" in summary["checkpoints"] else "unrestricted",
                    manifest=G4.EXPECTED_SHA,test_locked=True)
    old = G4.saved_json(status,{})
    require(not old or old["identity"]==identity,"Local cache identity changed")
    if old.get("file_sha"):
        if not final.exists() and partial.exists():
            require(G4.digest(partial)==old["file_sha"],"Local partial cache SHA differs")
            partial.replace(final)
        require(final.is_file() and G4.digest(final)==old["file_sha"],"Local cache SHA differs")
        return final,old
    start = old.get("completed",0)
    require(0<=start<len(keys),"Invalid cache position")
    array = np.load(partial,mmap_mode="r+",allow_pickle=False) if start else np.lib.format.open_memmap(
        partial,mode="w+",dtype=np.float32,shape=shape)
    require(array.shape==shape and array.dtype==np.float32,"Partial cache array differs")
    path = folder/selected["file"]
    require(G4.digest(path)==selected["sha256"],"Local checkpoint SHA differs")
    state = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    require(state["epoch"]==selected["epoch"] and state["identity"]==summary["identity"],"Local checkpoint identity differs")
    model = local.LocalExpert().cuda().eval()
    model.load_state_dict(state["model"],strict=True)
    elapsed = old.get("elapsed_s",0.)
    since = time.perf_counter()
    with ZipFile(archive) as raw:
        for i in range(start,len(keys)):
            row = records[i]
            member_guard(row)
            rgb,_ = load_pair(raw,row)
            samples = [local.normalize(local.rgb_array(rgb,512))]
            if "t" in views:
                samples.append(local.tiles_from_rgb(rgb))
            for j,sample in enumerate(samples):
                with torch.autocast("cuda",dtype=torch.float16,enabled=proof["amp"]=="float16"):
                    z = model(pixel_values=sample[None].cuda()).logits
                value = z[0,0].float().cpu().numpy()
                require(np.isfinite(value).all(),"Nonfinite local cache logits")
                array[i,j] = value
            if i%64==0 and i+1<len(keys):
                array.flush()
                G4.save_json(status,dict(identity=identity,completed=i+1,elapsed_s=elapsed+time.perf_counter()-since))
                G4.heartbeat(RUN,"RUNNING","local_prediction_cache",model=name,processed=i+1,total=len(keys),test_locked=True)
    array.flush()
    del array,model,state
    saved = dict(identity=identity,completed=len(keys),elapsed_s=elapsed+time.perf_counter()-since,file_sha=G4.digest(partial))
    G4.save_json(status,saved)
    partial.replace(final)
    trainer.clear_cuda()
    return final,saved
