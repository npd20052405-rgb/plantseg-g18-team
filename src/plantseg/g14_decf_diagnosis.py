"""Run G14 on frozen DECF EMA checkpoints and Train/Validation cache only."""
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from . import decf_ablation_queue as g13, g11_complementarity as g11, g11f_runner as f6
from . import g14_decf_statistics as stat
from .clean_v1 import read_mask
from .decf_ablation_models import DECF
from .g10_residual import NativeEMA
from .g4_metrics import _erode, loss_parts, scores
from .g4_train import resized
from .g7_crps import inventory, require

G4, ROOT = f6.G4, f6.ROOT
RUN = ROOT/"runs/g14_decf_diagnosis"
OUT = ROOT/"reports/g14_decf_diagnosis"
READ = g13.g9.READ
C7 = g13.ORDER["C7"]


def preflight():
    dev, archive = inventory(check_archive=True)
    ids = [r["key"] for r in dev]
    positions = {k:i for i,k in enumerate(ids)}
    monitor_path = g13.g9.MONITOR
    monitor = [r["key"] for r in G4.rows(monitor_path)]
    frozen_monitor = ROOT/"runs/g4_baseline_v2/train_monitor_ids.csv"
    require(len(set(monitor))==512 and G4.rows(monitor_path)==G4.rows(frozen_monitor)
            and all(k in positions and k.startswith("train/") for k in monitor),"Monitor IDs differ")
    summary = READ(C7/"evaluation_summary.json")
    config = READ(C7/"config.json")
    prov = READ(g13.COMBINED/"prediction_provenance.json")
    require(summary["identity"]=={**{k:v for k,v in prov.items() if k!="cached"},"configuration":config}
            and config["id"]=="C7_FULL_SEED42" and config["seed"]==42 and config["size"]==512
            and config["threshold"]==.5 and config["ema_decay"]==.99 and config["test_locked"]
            and prov["benchmark"]==G4.EXPECTED_SHA and prov["monitor"]==G4.digest(monitor_path),
            "C7 benchmark/configuration provenance differs")
    for name,sha in prov["implementation"].items():
        require(G4.digest(Path(__file__).with_name(name))==sha,f"G13 source mismatch: {name}")
    history = G4.rows(C7/"metrics_history.csv")
    selected = summary["checkpoints"]["unconstrained"]
    best_epoch,eligible = G4.selected_epochs([{k:float(r[k]) for k in ("validation_f1","loss_gap","f1_gap")} for r in history])
    require(READ(C7/"status.json")["state"]=="COMPLETED" and summary["epochs"]==len(history)==12
            and best_epoch==selected["epoch"]==2 and not eligible,"C7 checkpoint selection mismatch")
    per_image = C7/selected["per_image_path"]
    require(G4.digest(per_image)==selected["per_image_sha256"],"C7 per-image artifact checksum mismatch")
    old = READ(f6.REPORT/"prediction_provenance.json")
    cache_identity = {k:old[k] for k in ("benchmark","experts","preprocess","logits","torch","test_locked")}
    paths, fingerprints = [],{}
    for key, model in (("A","E0-B"),("B","E0-A")):
        expert = prov["experts"][key]
        require(expert==old["experts"][key] and expert["weights"]=="NativeEMA"
                and expert["run"]==g11.MODELS[model] and expert["epoch"]=={"A":8,"B":14}[key],
                f"Expert {key} EMA provenance differs")
        require(G4.digest(ROOT/expert["checkpoint"])==expert["checkpoint_sha256"],f"Expert {key} checksum differs")
        path = Path(prov["cached"][key]["path"])
        require(path.resolve() in {(f6.CACHE/f"{key}_logits.npy").resolve(),
                                  (g13.QUEUE/"recovered_cache"/f"{key}_logits.npy").resolve()},"Unexpected cache path")
        verified = g11.cache_fingerprint(path,path.with_name(f"{key}_logits_index.json"),cache_identity,ids)
        require(verified and verified["sha256"]==prov["caches"][key] and verified["shape"]==[5191,512,512],
                f"Expert {key} canonical logit cache mismatch")
        paths.append(path)
    models = {}
    for epoch, name in ((2,selected["checkpoint"]),(12,"last.pt")):
        path = C7/name
        sha = G4.digest(path)
        state = torch.load(path,map_location="cpu",weights_only=True)
        require(state["epoch"]==epoch and state["identity"]==summary["identity"],f"Epoch {epoch} identity differs")
        if epoch==2:
            require(sha==selected["checkpoint_sha256"],"C7 best checkpoint changed")
        else:
            require(state["ema_evaluation"] and state["stop_reason"]==summary["stop_reason"]
                    and len(state["history"])==len(history) and all(float(b["validation_f1"])==a["validation_f1"]
                        and float(b["loss_gap"])==a["loss_gap"] for a,b in zip(state["history"],history,strict=True)),
                    "C7 last checkpoint history or EMA differs")
        model = NativeEMA(DECF())
        model.load_state_dict(state["model"],strict=True)
        models[epoch] = model.requires_grad_(False).cuda().eval()
        fingerprints[epoch] = {"path":str(path),"sha256":sha,"weights":"NativeEMA","epoch":epoch}
        del state
    require(G4.digest(g11.OUT/"comparison.csv")==prov["g11_reference_sha256"],"Original G11 comparison changed")
    e1 = next(r for r in G4.rows(g11.OUT/"comparison.csv") if r["model"]=="E1")
    G4.save_json(OUT/"provenance.json",dict(benchmark=prov["benchmark"],monitor=prov["monitor"],
         experts={k:prov["experts"][k] for k in ("A","B")},cache={k:prov["cached"][k] for k in ("A","B")},
         checkpoints=fingerprints,c7_history_sha256=G4.digest(C7/"metrics_history.csv"),
         test_locked=True,alphas=stat.ALPHAS,implementation={name:G4.digest(Path(__file__).with_name(name)) for name in
             ("g14_decf_diagnosis.py","g14_decf_statistics.py","g14_decf_reporting.py")}))
    by_key = {r["key"]:r for r in dev}
    splits = {"monitor":[by_key[k] for k in monitor],"val":[r for r in dev if r["split"]=="val"]}
    monitored = set(monitor)
    rest = [r for r in dev if r["split"]=="train" and r["key"] not in monitored]
    return splits,rest,archive,paths,positions,models,history,e1,G4.rows(per_image)


def decomposition(history,e1):
    rows = [stat.gap_row("E1",0,*(float(e1[k]) for k in ("monitor_loss","val_loss","monitor_bce","val_bce")))]
    for item in history:
        rows.append(stat.gap_row("C7",int(item["epoch"]),*(float(item[k]) for k in
                    ("train_monitor_loss","validation_loss","monitor_bce","val_bce"))))
        require(abs(rows[-1]["absolute_total_gap"]-float(item["loss_gap"]))<1e-8,"Signed gap history replay failed")
    return rows


def case_scores(logits,y,truth,edge,near):
    p = resized(logits[:,None],truth.shape)[0].sigmoid()
    native_pred = (p >= .5).cpu().numpy()
    parts = loss_parts(logits,y)
    counts = g11.boundary_counts(native_pred,truth,edge,near)
    return dict(loss=float(parts[0][0]),bce=float(parts[1][0]),soft_dice=float(parts[2][0]),**counts,**scores(counts))


@torch.inference_mode()
def compare(splits,archive,paths,positions,models,book,old_val):
    records = []
    previous = {row["key"]:row for row in old_val}
    for split, rows in splits.items():
        data = f6.CachedDataset(archive,rows,512,paths,positions)
        try:
            for step,(x,y,(native,),(key,)) in enumerate(G4.loader(data,1,42),1):
                x,y = x.cuda(non_blocking=True),y.cuda(non_blocking=True)
                probabilities = x[:,3:].sigmoid()
                a,b = probabilities[0].cpu().numpy()
                truth = native.astype(bool)
                gt = y[0].cpu().numpy().astype(bool)
                fraction = float(truth.mean())
                group = stat.band(fraction)
                state,disagree = book.expert(split,group,gt,a,b)
                edge = truth & ~_erode(truth,1)
                near = cv2.dilate(edge.astype(np.uint8),g11.RADIUS_2).astype(bool)
                z0 = g11.soft_vote(x[:,3:].transpose(0,1))
                p0 = z0.sigmoid()[0].cpu().numpy()
                bce0 = F.binary_cross_entropy_with_logits(z0,y.float(),reduction="none")[0].cpu().numpy()
                book.endpoint("E1",split,gt,p0,bce0,disagree)
                baseline = case_scores(z0,y,truth,edge,near)
                meta = dict(split=split,key=key,group=group,lesion_fraction=fraction)
                for epoch,model in models.items():
                    with torch.autocast("cuda",dtype=torch.float16):
                        out = model(pixel_values=x)
                    residual = torch.where(out.disagreement,out.dcr,out.jer)
                    require(bool(torch.equal(out.logits[:,0],z0+residual)),"Canonical replay endpoints differ")
                    p1 = out.probability[0].cpu().numpy()
                    bce1 = F.binary_cross_entropy_with_logits(out.logits[:,0],y.float(),reduction="none")[0].cpu().numpy()
                    tag = f"C7_epoch{epoch}"
                    book.endpoint(tag,split,gt,p1,bce1,disagree)
                    book.transitions(tag,split,group,gt,p0,p1,state,disagree,residual[0].cpu().numpy(),bce1-bce0)
                    for alpha in stat.ALPHAS:
                        if alpha==0:
                            res = baseline
                        else:
                            z = out.logits[:,0] if alpha==1 else z0+alpha*residual
                            res = case_scores(z,y,truth,edge,near)
                        if split=="val" and epoch==2 and alpha==1:
                            require(all(res[k]==int(previous[key][k]) for k in ("tp","fp","fn","tn")),
                                    f"Archived native score mismatch for {key}")
                        records.append(dict(**meta,checkpoint_epoch=epoch,alpha=alpha,**res,
                                            fp_change=res["fp"]-baseline["fp"],fn_change=res["fn"]-baseline["fn"]))
                if step==1 or step%100==0 or step==len(rows):
                    G4.heartbeat(RUN,"RUNNING","checkpoint_diagnosis",split=split,done=step,total=len(rows),test_locked=True)
                    G4.log(f"G14 {split}: {step}/{len(rows)}; epoch 2 and 12; alpha endpoints checked")
                    g13.g9.baseline.temperature_guard()
        finally:
            data.close()
    return records


def full_train(rest,archive,paths,positions,book):
    cached = [np.load(path,mmap_mode="r",allow_pickle=False) for path in paths]
    with ZipFile(archive) as data:
        for step,row in enumerate(rest,1):
            mask = read_mask(data,row)
            y = np.asarray(Image.fromarray(mask).resize((512,512),Image.Resampling.NEAREST),dtype=bool)
            coordinates = positions[row["key"]]
            z = torch.from_numpy(np.stack([item[coordinates] for item in cached]))
            a,b = z.cuda().sigmoid().cpu().numpy()
            book.expert("train_other",stat.band(float(mask.mean())),y,a,b)
            if step==1 or step%250==0 or step==len(rest):
                G4.heartbeat(RUN,"RUNNING","full_train_expert_shift",done=step,total=len(rest),test_locked=True)
                G4.log(f"G14 Train outside Monitor: {step}/{len(rest)}")


def main():
    from .g14_decf_reporting import export
    RUN.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for path in (RUN/"run.lock",g13.QUEUE/"queue.lock",f6.BASE/"queue.lock",g11.OUT/"run.lock"):
            locks.enter_context(G4.process_lock(path))
        locks.enter_context(g13.g9.baseline.gpu_locks())
        if READ(RUN/"status.json",{}).get("state")=="COMPLETED":
            return
        try:
            G4.heartbeat(RUN,"RUNNING","verify_provenance",test_locked=True)
            g11.gpu_ready()
            cv2.setNumThreads(2)
            torch.set_num_threads(2)
            splits,rest,archive,paths,positions,models,history,e1,old_val = preflight()
            G4.log("G14 provenance verified: G9-B/G9-A cached, C7 EMA epoch 2 and 12, no optimizer")
            book=stat.Book()
            rows=compare(splits,archive,paths,positions,models,book,old_val)
            del models
            torch.cuda.empty_cache()
            full_train(rest,archive,paths,positions,book)
            G4.heartbeat(RUN,"RUNNING","reporting",test_locked=True)
            export(book,rows,decomposition(history,e1),history,e1,OUT)
            G4.heartbeat(RUN,"COMPLETED","report_ready",test_locked=True)
        except Exception as error:
            G4.heartbeat(RUN,"FAILED","analysis_error",reason=str(error),test_locked=True)
            raise


if __name__=="__main__":
    main()
