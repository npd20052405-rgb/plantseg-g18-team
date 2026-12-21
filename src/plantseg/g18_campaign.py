"""Detached G18 scheduler. All CUDA work is behind the shared GPU lease."""
from pathlib import Path
import shutil
import sys
import time
import traceback
from unittest.mock import patch

import cv2
import psutil
import torch

from . import g9_g10_pilot as g9, g11_complementarity as g11, g16_regional_fusion as g16
from . import g17_training as prior_training
from . import g18_error as error, g18_evaluate as ev, g18_policy as policy, g18_training as train
from .g17_protocol import G4, ROOT, immutable_json, put_csv
from .g7_crps import inventory,require

RUN,OUT = train.RUN,train.OUT
G17 = ROOT/"runs/g17_extended"
G17_REPORT = ROOT/"reports/g17_extended"
DEPENDENCIES = {"published_supplement":"src.plantseg.g17_supplement",
                "published_missing":"src.plantseg.g17_missing","published_uga":"src.plantseg.g17_uga_after"}
ALLOWED_TERMINAL = {"FAILED","BLOCKED","INTERRUPTED","COMPLETED"}


class Blocked(ValueError):
    pass


def phase(state,name,**fields):
    G4.heartbeat(RUN,state,name,test_locked=True,**fields)
    G4.atomic(OUT/"G18_STATUS.json",lambda temp:shutil.copyfile(RUN/"status.json",temp))
    G4.log(f"G18 {state} {name} {fields}")


def dependency_identity(path,state,module):
    pid = state["pid"]
    try:
        process = psutil.Process(pid)
        command = process.cmdline()
        if module in command and Path(process.cwd()).resolve()==ROOT.resolve():
            return process,command
        if state["state"] in ALLOWED_TERMINAL:
            # A terminal status may refer to a PID since recycled by Windows.
            return None,command
        raise Blocked(f"Cannot verify live predecessor {path.name} PID {pid}")
    except psutil.NoSuchProcess:
        return None,[]


def handoff():
    evidence = []
    for name,module in DEPENDENCIES.items():
        folder = G17/name
        state_file = folder/"status.json"
        if not state_file.is_file():
            raise Blocked(f"Predecessor status missing: {name}")
        state = G4.saved_json(state_file)
        process,command = dependency_identity(folder,state,module)
        pid = state["pid"]
        if process is not None:
            phase("WAITING","gpu_predecessor",dependency=name,dependency_pid=pid,dependency_command=command)
            try:
                process.wait()
            except psutil.NoSuchProcess:
                pass
        final = G4.saved_json(state_file)
        if final["state"] not in ALLOWED_TERMINAL:
            raise Blocked(f"{name} exited with ambiguous status: {final['state']}")
        if final["pid"]!=pid:
            raise Blocked(f"{name} worker changed while G18 waited")
        complete = folder/"COMPLETED.json"
        if final["state"]=="COMPLETED" and not complete.is_file():
            raise Blocked(f"{name} has no completion marker")
        marker = G4.saved_json(complete,{})
        if marker and not marker.get("test_locked",False):
            raise Blocked(f"Test lock not found in {name} completion marker")
        evidence.append(dict(run=name,pid=pid,command=command,status=final,
                             marker_sha256=G4.digest(complete) if complete.is_file() else None))
    G4.save_json(OUT/"gpu_handoff.json",evidence)


def inputs():
    dev,archive = inventory(check_archive=True)
    train_ids = {r["key"] for r in dev if r["split"]=="train"}
    monitor = {r["key"] for r in G4.rows(g9.MONITOR)}
    split_file = G17_REPORT/"held_out_split.csv"
    split = G4.rows(split_file)
    audit = G4.saved_json(G17_REPORT/"held_out_split_audit.json")
    require(G4.digest(split_file)==audit["sha256"],"G17 held-out partition SHA changed")
    ev.select_keys(split,train_ids)
    er = {r["key"] for r in split if r["partition"]=="expert_train"}
    inner = {r["key"] for r in split if r["partition"]=="expert_inner_val"}
    meta = [r for r in split if r["partition"]=="meta_train"]
    require((len(er),len(inner),len(meta),len(monitor))==(3110,444,888,512) and monitor<=er,
            "G17 partition sizes or frozen Monitor changed")
    groups = {}
    for row in split:
        require(groups.setdefault(row["isolation_group"],row["partition"])==row["partition"],
                "Risk group crosses original held-out split")
    meta_split = error.split_meta(meta)
    immutable_json(OUT/"meta_partitions.json",{k:[r["key"] for r in rows] for k,rows in meta_split.items()})
    ordered = [r for r in dev if r["split"]=="val" or r["key"] in monitor]
    ev.select_keys(ordered,monitor|{r["key"] for r in dev if r["split"]=="val"})
    paths_p,keys_p = [],[r["key"] for r in meta+ordered]
    proof_p = {}
    for code,architecture in (("A","mask2former"),("B","sam2")):
        folder = G17/f"P-{code}"
        report = G4.saved_json(folder/"checkpoint_comparison.json")
        cp = report["checkpoints"]["eligible"]
        config = report["identity"]["config"]
        name = config.get("parent_experiment")
        require(name==("G9-B" if code=="A" else "G9-A") and architecture in
                (config.get("architecture","")+config["name"]).lower().replace("-",""),"Unexpected held-out architecture")
        cache = G4.saved_json(folder/"logits.json")
        file = folder/"logits.npy"
        p = cache["proof"]
        require(report["identity"]["split"]==audit["sha256"] and p["split"]==audit["sha256"]
                and p["policy"]=="ELIGIBLE" and p["keys"]==keys_p and len(keys_p)==cache["completed"]
                and p["checkpoint_sha256"]==cp["sha256"]==G4.digest(folder/cp["file"])
                and p["epoch"]==cp["epoch"] and cache["sha256"]==G4.digest(file),"Held-out cache provenance differs")
        paths_p.append(file)
        proof_p[code] = dict(model=config["name"],checkpoint_sha=cp["sha256"],epoch=cp["epoch"],
                             cache_sha=cache["sha256"],parameters=report["parameters"])
    with patch.object(g16,"OUT",OUT):
        old_dev,old_zip,paths_f,old_monitor,_ = g16.inputs()
    require(dev==old_dev and old_zip==archive and monitor==old_monitor,"G17 full-expert inventory differs")
    provenance = G4.saved_json(OUT/"provenance.json")
    require(provenance["experts"]["A"]["run"]=="G9-B" and provenance["experts"]["B"]["run"]=="G9-A",
            "Full experts reversed")
    immutable_json(OUT/"campaign_inputs.json",dict(benchmark=G4.EXPECTED_SHA,heldout_sha=audit["sha256"],
        monitor_sha=G4.digest(g9.MONITOR),meta_sha=G4.digest(OUT/"meta_partitions.json"),
        P=proof_p,F=provenance,test_locked=True))
    return (dev,archive,split,audit,monitor,meta_split,meta,ordered,
            ev.MapBank(paths_p,keys_p),ev.MapBank(paths_f,[r["key"] for r in dev]))


def locals_for(prefix,dev,archive,split,audit,monitor,proof,sources,contexts,records):
    banks,quality,resources = {},{},{}
    failures = G4.saved_json(OUT/"local_blockers.json",{})
    for variant in ("L0","L1","L2"):
        name = prefix+"-"+variant
        phase("RUNNING","local_expert",model=name)
        if name in failures:
            continue
        try:
            folder,report = train.fit(name,dev,archive,split,audit,monitor,proof,sources,contexts)
            path,cache = train.cache_local(name,folder,report,records,archive,proof)
        except (torch.OutOfMemoryError, FloatingPointError) as exc:
            failures[name] = dict(state="BLOCKED",reason=str(exc),batch=proof["batch"],
                                  planned_recovery="batch smoke matched across all locals; preserve any checkpoint")
            G4.save_json(OUT/"local_blockers.json",failures)
        else:
            banks[variant] = ev.MapBank([path],cache["identity"]["keys"],cache["identity"]["views"])
            quality[variant] = cache["identity"]["checkpoint_policy"]=="eligible"
            resources[name] = dict(checkpoint=cache["identity"],cache_sha=cache["file_sha"],
                elapsed_fit_s=report["elapsed_training_s"],elapsed_cache_s=cache["elapsed_s"],
                parameters=report["parameters"],trainable=report["trainable"],peak_training_mib=report["peak_mib"],
                best_val=report["checkpoints"]["unrestricted"],best_eligible=report["checkpoints"].get("eligible"))
        prior_training.clear_cuda()
    return banks,quality,resources


def report(summary,rows,paired):
    lines = ["# G18 Consensus-Informed Error Recovery","",f"**Kết luận** {summary['decision']}","",
             "Seed 42. Validation thăm dò. Test khóa. P, F-fixed và F-full được báo riêng.",
             "Các pixel ngoài cổng giữ logit E1 trên lưới canonical. Nội suy native có thể ảnh hưởng pixel lân cận.",
             "Bootstrap lấy mẫu ghép cặp theo nhóm rủi ro. Đối chiếu trên Validation có khả năng thiên lệch lựa chọn.",
             "MACs toàn hệ thống để trống. Latency end-to-end và số forward nằm trong hồ sơ tài nguyên.","",
             "| Protocol | Biến thể | Trạng thái | Dice | IoU | BF1 @2px | Loss Gap | Dice Gap | IoU Gap |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        values = " | ".join(f"{r[k]:.5f}" if r.get(k) is not None else "—" for k in
                            ("val_dice","val_iou","val_bf1_2px","loss_gap","dice_gap","iou_gap"))
        lines.append(f"| {r['protocol']} | {r['code']} {r['method']} | {r['status']} | {values} |")
    G4.atomic(OUT/"G18_FINAL_REPORT.md",lambda path:path.write_text("\n".join(lines)+"\n",encoding="utf8"))
    fields = ["# G18 — Ablation ghép cặp","","| Protocol | So sánh | Metric | Delta | CI 95% |",
              "|---|---|---|---:|---|"]
    fields.extend(f"| {r['protocol']} | {r['candidate']} vs {r['reference']} | {r['metric']} | {r['delta']:.5f} | [{r['lo']:.5f}, {r['hi']:.5f}] |"
                  for r in paired)
    G4.atomic(OUT/"G18_ABLATION.md",lambda path:path.write_text("\n".join(fields)+"\n",encoding="utf8"))


def baseline_snapshot():
    files = {"historical":G17_REPORT/"HISTORICAL_VALIDATION_VERIFIED.csv",
             "published_supplement":G17_REPORT/"published_supplement/validation.csv",
             "published_missing":G17_REPORT/"published_missing/validation.csv",
             "published_uga":G17_REPORT/"published_uga/validation.csv"}
    result = []
    for name,path in files.items():
        if path.is_file():
            result.extend(dict(source=name,source_sha256=G4.digest(path),**r) for r in G4.rows(path))
    emcad = G4.saved_json(G17/"EMCAD-B2"/"checkpoint_comparison.json")
    for policy_name,entry in emcad["checkpoints"].items():
        m,h = entry["metrics"]["macro"],entry["history"]
        result.append(dict(source="G17",model="EMCAD/PVT-v2 B2",policy=policy_name,epoch=entry["epoch"],
            val_dice=m["dice"],val_iou=m["iou"],val_bf1_2px=m["bf1_2px"],loss_gap=h["loss_gap"],dice_gap=h["f1_gap"]))
    put_csv(OUT/"historical_baselines.csv",result)


def run(contexts):
    start = time.perf_counter()
    phase("RUNNING","input_verification")
    dev,archive,split,audit,monitor,part,meta,ordered,p_expert,f_expert = inputs()
    require(shutil.disk_usage(ROOT).free>=32*2**30,"Less than 32 GiB free before checkpoint and cache generation")
    weight_sha = G4.digest(train.WEIGHTS)
    require(weight_sha==train.WEIGHT_SHA,"ResNet34 torchvision ImageNet weights differ")
    sources = {path.name:G4.digest(path) for path in Path(__file__).parent.glob("g18_*.py")}
    immutable_json(OUT/"G18_CONFIG_REGISTRY.json",dict(configurations=policy.REGISTRY,protocols={
        k:list(v) for k,v in policy.PROTOCOLS.items()},primary=policy.PRIMARY,heads={
        k:list(v) for k,v in error.HEADS.items()},thresholds=list(policy.THRESHOLDS),weights_sha=weight_sha,
        source=sources,test_locked=True))
    baseline_snapshot()
    replay_file = OUT/"e1_replay.json"
    if not replay_file.exists():
        phase("RUNNING","e1_replay")
        prior = G4.rows(G17_REPORT/"REGIONAL_ALL.csv")
        checks = {}
        for name,bank in (("P",p_expert),("F",f_expert)):
            expected = next(r for r in prior if r["protocol"]==name and r["code"]=="R00")
            checks[name] = ev.replay(ev.Images(archive,bank,{}),ordered,monitor,expected)
        G4.save_json(replay_file,checks)
    checks = G4.saved_json(replay_file)
    if not all(row["error"]<=.0001 for name in ("P","F") for row in checks[name]):
        raise Blocked("E1 replay exceeded 0.01 percentage points")
    preflight = OUT/"cuda_preflight.json"
    if not preflight.exists():
        phase("RUNNING","cuda_preflight")
        G4.save_json(preflight,{**train.preflight(dev,archive,weight_sha),"weights_sha256":weight_sha,
                              "gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__)})
    proof = G4.saved_json(preflight)
    require(proof["weights_sha256"]==weight_sha,"Preflight initialization changed")
    step=proof["step8_s"]
    budget = dict(local_optimization_hours_ceiling=step*(3*390+3*556)*60/3600,
                  tiled_eval_hours_ceiling=proof["tiled_sample_eval_s"]*2*(1024+1261)*60/3600)
    G4.atomic(OUT/"G18_PREFLIGHT.md",lambda p:p.write_text(
        f"# G18 preflight\n\nE1 replay đạt dung sai 1e-4. Batch vật lý {proof['batch']}, hiệu dụng 8.\n"
        f"8 ảnh chia batch mất {step:.2f} giây ở smoke. Một ảnh tiled eval mất {proof['tiled_sample_eval_s']:.2f} giây.\n"
        f"Ước lượng trần ở 60 epoch từ smoke là {budget['local_optimization_hours_ceiling']:.1f} giờ tối ưu"
        f" và {budget['tiled_eval_hours_ceiling']:.1f} giờ đánh giá tiled. Chưa gồm các bước còn lại.\n",encoding="utf8"))
    p_banks,p_quality,resources = locals_for("P",dev,archive,split,audit,monitor,proof,sources,contexts,meta+ordered)
    p = ev.Images(archive,p_expert,p_banks)
    if "L2" in p_banks:
        phase("RUNNING","oracle_feasibility")
        ev.feasibility(p,ordered,OUT/"oracle_per_image.csv")
        summary_oracle()
    heads,head_cost = {},{}
    for code in error.HEADS:
        required = None if code=="H0" else "L1" if code=="H5" else "L2"
        if required is not None and not p_quality.get(required,False):
            continue
        phase("RUNNING","fit_error_head",head=code)
        identity = dict(code=code,inputs_sha=G4.digest(OUT/"campaign_inputs.json"),sources=sources,
                        local_sha=resources.get("P-"+str(required),{}).get("cache_sha"),
                        meta_fit=[r["key"] for r in part["meta_fit"]],seed=42,epochs=12)
        try:
            heads[code],head_cost[code] = ev.fit_head(code,p,part["meta_fit"],identity)
        except (torch.OutOfMemoryError,FloatingPointError) as exc:
            head_cost[code] = dict(state="BLOCKED",reason=str(exc))
            prior_training.clear_cuda()
    policy_proof = dict(heads={h:v["sha"] for h,v in head_cost.items() if "sha" in v},sources=sources,
                        meta_sha=G4.digest(OUT/"meta_partitions.json"))
    frozen = OUT/"frozen_policy.json"
    if frozen.exists():
        saved = G4.saved_json(frozen)
        require(saved["identity"]==policy_proof,"Frozen policy inputs changed")
    else:
        phase("RUNNING","calibration_and_policy")
        cal = ev.calibrate(p,part["meta_cal"],heads)
        selected = ev.thresholds(p,part["meta_policy"],heads,cal)
        saved = dict(identity=policy_proof,calibration=cal,selection=selected,
                     cal_ids=[r["key"] for r in part["meta_cal"]])
        immutable_json(frozen,saved)
    f_banks,f_quality,f_cost = locals_for("F",dev,archive,split,audit,monitor,proof,sources,contexts,ordered)
    resources.update(f_cost)
    data,subs,paired = [],[],[]
    for name,bank,quality in (("P",p,p_quality),("F-fixed",ev.Images(archive,f_expert,p_banks),p_quality),
                              ("F-full",ev.Images(archive,f_expert,f_banks),f_quality)):
        phase("RUNNING","evaluate_"+name)
        cache_prefix = "F-" if name=="F-full" else "P-"
        identity = dict(protocol=name,sources=sources,policy_sha=G4.digest(frozen),
                        local={k:resources[cache_prefix+k]["cache_sha"] for k in bank.locals},
                        ids=[r["key"] for r in ordered])
        rows,blocked = ev.evaluate(name,bank,ordered,monitor,heads,saved["calibration"],
                                   saved["selection"]["configurations"],quality,identity)
        a,b,c = ev.summarize(name,rows,blocked)
        data.extend(a)
        subs.extend(b)
        paired.extend(c)
    require(len(data)==74,"G18 registry not fully accounted")
    put_csv(OUT/"G18_RESULTS.csv",data)
    put_csv(OUT/"eligible.csv",[r for r in data if r["status"]=="ELIGIBLE"])
    put_csv(OUT/"unrestricted_blocked.csv",[r for r in data if r["status"]!="ELIGIBLE"])
    put_csv(OUT/"G18_SMALL_LESIONS.csv",subs)
    put_csv(OUT/"G18_PAIRED_BOOTSTRAP.csv",paired)
    primary = [r for r in data if r["protocol"]=="F-full" and r["code"]=="R20"][0]
    verdict = decision(primary,data)
    full_cost = system_cost(resources,head_cost,OUT)
    cost_path = OUT/"inference_cost.json"
    if cost_path.exists():
        full_cost = G4.saved_json(cost_path)
    elif "F-full" in full_cost and "R20" in saved["selection"]["configurations"]:
        phase("RUNNING","end_to_end_latency")
        try:
            full_cost["F-full"]["end_to_end_latency_ms"] = latency_run(
                resources,heads["H4"],saved,[r for r in ordered if r["split"]=="val"],archive)
        except (torch.OutOfMemoryError,RuntimeError,ValueError) as exc:
            full_cost["F-full"]["latency_status"] = f"Unavailable: {exc}"
        prior_training.clear_cuda()
        G4.save_json(cost_path,full_cost)
    summary = dict(decision=verdict,primary=primary,counts={s:sum(r["status"]==s for r in data)
        for s in ("ELIGIBLE","UNRESTRICTED","BLOCKED")},resources=resources,heads=head_cost,system=full_cost,
        elapsed_this_process_s=time.perf_counter()-start,test_locked=True)
    G4.save_json(OUT/"summary.json",summary)
    report(summary,data,paired)
    G4.save_json(RUN/"COMPLETED.json",dict(sha256=G4.digest(OUT/"summary.json"),test_locked=True))
    phase("COMPLETED","report_ready",decision=verdict)


def decision(primary,data):
    if primary["status"]=="BLOCKED":
        return "BLOCKED"
    controls = [r for r in data if r["protocol"]=="F-full" and r["code"] in {"R00",*[f"R{i:02}" for i in range(7,13)]}
                 and r["status"]=="ELIGIBLE"]
    dice,iou = primary["val_dice"],primary["val_iou"]
    if primary["status"]!="ELIGIBLE":
        return "NO-GO"
    better = all(dice>r["val_dice"] and iou>r["val_iou"] for r in controls)
    if better and dice>=.7761 and iou>=.6672:
        return "STRONG GO"
    if better and dice>=.7661 and iou>=.6572:
        return "GO"
    if better or (dice>=.7661 and iou>=.6572):
        return "BORDERLINE"
    return "NO-GO"


def system_cost(resources,heads,out):
    prior = G4.saved_json(out/"campaign_inputs.json")
    p_experts = sum(prior["P"][c]["parameters"] for c in ("A","B"))
    f_experts = sum(G4.saved_json(g9.folder(name)/"constrained_validation_summary.json")["parameters"]
                    for name in ("G9-A","G9-B"))
    result = {}
    for name,base,local_id in (("P",p_experts,"P-L2"),("F-fixed",f_experts,"P-L2"),("F-full",f_experts,"F-L2")):
        if local_id in resources and "parameters" in heads.get("H4",{}):
            result[name] = dict(parameters=base+resources[local_id]["parameters"]+heads["H4"]["parameters"],
                                expert_forwards=2,local_global_forwards=1,local_tile_forwards=4,head_forwards=1,
                                end_to_end_latency_ms=None,macs=None)
    return result


def latency_run(resources,head,policy_state,records,archive):
    from .g18_local import LocalExpert
    settings = G4.saved_json(g9.CONFIG)
    provenance = G4.saved_json(OUT/"campaign_inputs.json")["F"]["experts"]
    experts=[]
    for code,key in (("A","G9-B"),("B","G9-A")):
        cfg=g9.config_for(key,settings)
        model,opt,sched,scaler,_=g9.setup(cfg)
        del opt,sched,scaler
        source=ROOT/provenance[code]["checkpoint"]
        saved=torch.load(source,map_location="cpu",weights_only=True,mmap=True)
        model.load_state_dict(saved["model"],strict=True)
        del saved
        # Apply exactly the stored EMA parameter/buffer values before measuring.
        model.student.load_state_dict(model.shadow(),strict=False)
        experts.append(model.student.eval().requires_grad_(False))
        del model
    selected=resources["F-L2"]["best_eligible"] or resources["F-L2"]["best_val"]
    network=LocalExpert().cuda().eval()
    saved=torch.load(RUN/"F-L2"/selected["file"],map_location="cpu",weights_only=True,mmap=True)
    network.load_state_dict(saved["model"],strict=True)
    del saved
    sample=[records[int(i)] for i in torch.linspace(0,len(records)-1,14).tolist()]
    return ev.benchmark_system(experts,network,head,policy_state["calibration"]["H4"]["model"],
                               policy_state["selection"]["configurations"]["R20"]["chosen"]["tau"],sample,archive)


def summary_oracle():
    rows = G4.rows(OUT/"oracle_per_image.csv")
    lines = ["# G18 — Oracle trên lưới canonical","",
             "| Nhóm | N | Coverage E1 lỗi D | C | U | Precision U | Joint FN U | Joint FP U | Vùng C/ảnh |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,subset in (("Validation",[r for r in rows if r["split"]=="val"]),
                         ("Validation native min ≥896",[r for r in rows if r["split"]=="val" and r["native_supports_896"]=="True"]),
                         ("Validation native min <896",[r for r in rows if r["split"]=="val" and r["native_supports_896"]=="False"]),
                         ("Validation lesion <1%",[r for r in rows if r["split"]=="val" and float(r["lesion_fraction"])<.01]),
                         ("Validation lesion <5%",[r for r in rows if r["split"]=="val" and float(r["lesion_fraction"])<.05])):
        if not subset:
            continue
        total = lambda field:sum(int(r[field]) for r in subset)
        ratios = [total(key)/max(1,total(den)) for key,den in
                  (("D_errors","e1_errors"),("C_errors","e1_errors"),("U_errors","e1_errors"),
                   ("U_errors","U_pixels"),("U_joint_fn","joint_fn"),("U_joint_fp","joint_fp"))]
        rendered = " | ".join(f"{v:.2%}" for v in ratios)
        lines.append(f"| {label} | {len(subset)} | {rendered} | {total('new_regions')/len(subset):.2f} |")
    G4.atomic(OUT/"G18_ORACLE_AUDIT.md",lambda p:p.write_text("\n".join(lines)+"\n",encoding="utf8"))


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    with G4.process_lock(RUN/"worker.lock"):
        done = RUN/"COMPLETED.json"
        if done.exists():
            require(G4.saved_json(done)["sha256"]==G4.digest(OUT/"summary.json"),"Completed G18 checksum differs")
            return
        try:
            handoff()
            with g9.baseline.gpu_locks():
                try:
                    contexts = g11.gpu_ready()
                except (ValueError,RuntimeError) as exc:
                    raise Blocked(f"GPU handoff could not be verified: {exc}") from exc
                run(contexts)
        except (Blocked,PermissionError) as exc:
            phase("BLOCKED","preflight_blocked",reason=str(exc))
        except Exception as exc:
            phase("FAILED","worker_error",reason=str(exc))
            traceback.print_exc(file=sys.stderr)
            raise


if __name__=="__main__":
    main()
