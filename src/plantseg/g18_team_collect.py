"""Verify member handoffs and assemble G18 from existing frozen checkpoints."""

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import cv2
import torch

from . import g18_campaign as campaign, g18_evaluate as ev, g18_team as team, g18_training as train
from . import g11_complementarity as g11, g17_training as prior, g9_g10_pilot as g9
from .g17_protocol import G4, ROOT, immutable_json, put_csv
from .g7_crps import require


def receipts(incoming, lock, dev, heldout):
    expected = {p+"-"+v for p in team.PROTOCOLS for v in team.VARIANTS}
    inner = {r["key"] for r in heldout if r["partition"]=="expert_inner_val"}
    original_val = {r["key"] for r in dev if r["split"]=="val"}
    accepted = {}
    allow = {"config.json","history.csv","checkpoint_comparison.json","eligible_validation.csv",
             "unrestricted_validation.csv","best_gap_constrained.pt","best_val_dice.pt"}
    for code in sorted(expected):
        folder = incoming/code
        receipt = G4.saved_json(folder/"handoff.json")
        if not receipt:
            continue
        require(receipt["study"]==team.LOCK and receipt["model"]==code and receipt["test_locked"],
                f"Not a G18 team handoff: {code}")
        names = set(receipt["files"])
        require(names<=allow and {"config.json","history.csv","checkpoint_comparison.json"}<=names,
                "Unexpected handoff filenames")
        for file,hash_value in receipt["files"].items():
            require(G4.digest(folder/file)==hash_value,f"Handoff file SHA differs: {code}/{file}")
        report = G4.saved_json(folder/"checkpoint_comparison.json")
        ident = report["identity"]
        expected_split = lock["held_out_sha"] if code.startswith("P-") else G4.EXPECTED_SHA
        require(ident["split"]==receipt["split"]==expected_split and ident["benchmark"]==G4.EXPECTED_SHA
                and ident["monitor"]==receipt["monitor"]==G4.digest(team.INPUTS/"train_monitor_ids.csv")
                and ident["sources"]["team_lock"]==G4.digest(team.INPUTS/"study_lock.json")
                and ident["torch"]==lock["environment"]["torch"] and ident["cuda"]==lock["environment"]["cuda"]
                and ident["config"]==G4.saved_json(folder/"config.json")==train.cfg_for(code,1,train.WEIGHT_SHA),
                f"Training settings or provenance differs: {code}")
        raw_history = G4.rows(folder/"history.csv")
        require(len(raw_history)==report["epochs"] and [int(r["epoch"]) for r in raw_history]==list(range(1,len(raw_history)+1)),
                f"Epoch coverage differs: {code}")
        history = [{key:float(row[key]) for key in ("validation_f1","loss_gap","f1_gap")} for row in raw_history]
        best,eligible = G4.selected_epochs(history)
        require({p:c["epoch"] for p,c in report["checkpoints"].items()}==
                ({"unrestricted":best,"eligible":eligible} if eligible else {"unrestricted":best}),
                f"Checkpoint selection differs: {code}")
        for policy,cp in report["checkpoints"].items():
            require(cp["file"] in names and cp["sha256"]==receipt["files"][cp["file"]],"Checkpoint proof differs")
            scored = G4.rows(folder/f"{policy}_validation.csv")
            expected_ids = inner if code.startswith("P-") else original_val
            require(len(scored)==len(expected_ids) and {r["key"] for r in scored}==expected_ids,
                    f"Wrong validation population: {code}")
        accepted[code] = folder,report
    return accepted,sorted(expected-set(accepted))


def assemble(accepted,dev,heldout,monitor,expert_cache,out,report_dir):
    # Keep final assembly separate from the historical sequential worker.
    out.mkdir(parents=True,exist_ok=True)
    report_dir.mkdir(parents=True,exist_ok=True)
    proof = G4.saved_json(team.INPUTS/"expert_caches.json")
    wanted = [r for r in dev if r["split"]=="val" or r["key"] in monitor]
    meta = [r for r in heldout if r["partition"]=="meta_train"]
    by_id = {r["key"]:r for r in meta}
    meta_sets = G4.saved_json(team.INPUTS/"meta_partitions.json")
    partitions = {k:[by_id[key] for key in ids] for k,ids in meta_sets.items()}
    banks = {}
    for protocol,keys in (("P",[r["key"] for r in meta+wanted]),("F",[r["key"] for r in dev])):
        paths = [expert_cache/f"{protocol}-{code}.npy" for code in ("A","B")]
        for code,path in zip(("A","B"),paths,strict=True):
            require(path.is_file() and G4.digest(path)==proof[protocol][code]["cache_sha"],
                    f"Frozen G17 cache SHA differs: {path.name}")
        banks[protocol] = ev.MapBank(paths,keys)
    immutable_json(report_dir/"campaign_inputs.json",dict(benchmark=G4.EXPECTED_SHA,
        monitor_sha=G4.digest(team.INPUTS/"train_monitor_ids.csv"),P=proof["P"],F=proof["F"],
        source="accepted team checkpoints and unchanged G17 caches",test_locked=True))
    immutable_json(report_dir/"meta_partitions.json",meta_sets)
    e1 = {r["protocol"]:r for r in G4.rows(team.INPUTS/"e1_reference.csv")}
    checks = {p:ev.replay(ev.Images(team.RAW,b,{}),wanted,monitor,e1[p]) for p,b in banks.items()}
    immutable_json(report_dir/"e1_replay.json",checks)

    def inputs():
        return (dev,team.RAW,heldout,{"sha256":G4.digest(team.INPUTS/"held_out_split.csv")},
                monitor,partitions,meta,wanted,banks["P"],banks["F"])

    def only_cache(prefix,dev_rows,archive,split,audit,mon,smoke_proof,sources,contexts,records):
        locals,quality,resources = {},{},{}
        for variant in team.VARIANTS:
            code = prefix+"-"+variant
            source,summary = accepted[code]
            target = out/code
            target.mkdir(exist_ok=True)
            for item in summary["checkpoints"].values():
                dst=target/item["file"]
                if not dst.exists():
                    G4.atomic(dst,lambda tmp:shutil.copyfile(source/item["file"],tmp))
                require(G4.digest(dst)==item["sha256"],"Local assembly checkpoint hash mismatch")
            path,cache=train.cache_local(code,target,summary,records,archive,{**smoke_proof,"amp":"float16"})
            locals[variant]=ev.MapBank([path],cache["identity"]["keys"],cache["identity"]["views"])
            quality[variant]=cache["identity"]["checkpoint_policy"]=="eligible"
            resources[code]=dict(checkpoint=cache["identity"],cache_sha=cache["file_sha"],
                elapsed_fit_s=summary["elapsed_training_s"],elapsed_cache_s=cache["elapsed_s"],
                parameters=summary["parameters"],trainable=summary["trainable"],
                peak_training_mib=summary["peak_mib"],source_gpu=summary["identity"]["gpu"],
                best_val=summary["checkpoints"]["unrestricted"],best_eligible=summary["checkpoints"].get("eligible"))
            prior.clear_cuda()
        return locals,quality,resources

    def compute_cost(resources,heads,_):
        output = {}
        if "parameters" not in heads.get("H4",{}):
            return output
        for protocol,expert,local_name in (("P","P","P-L2"),("F-fixed","F","P-L2"),("F-full","F","F-L2")):
            output[protocol] = dict(parameters=sum(proof[expert][label]["parameters"] for label in ("A","B"))+
                resources[local_name]["parameters"]+heads["H4"]["parameters"],expert_forwards=2,
                local_global_forwards=1,local_tile_forwards=4,head_forwards=1,macs=None,end_to_end_latency_ms=None)
        return output

    def document_baselines():
        put_csv(report_dir/"historical_baselines.csv",list(e1.values()))

    def budget_smoke(*_):
        result = team.smoke("P",dev,heldout)
        return {**result,"step8_s":result["smoke_step8_s"],"tiled_sample_eval_s":result["tiled_eval_s"]}

    def latency_unavailable(*_):
        raise ValueError("Raw G17 model checkpoints are absent from the four-cache handoff")

    with (
        patch.multiple(campaign,RUN=out,OUT=report_dir,inputs=inputs,locals_for=only_cache,
                       baseline_snapshot=document_baselines,system_cost=compute_cost,latency_run=latency_unavailable),
        patch.multiple(train,RUN=out,OUT=report_dir,preflight=budget_smoke),
        patch.multiple(ev,RUN=out,OUT=report_dir),
    ):
        campaign.run(g11.gpu_ready())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--incoming",type=Path,default=ROOT/"incoming")
    parser.add_argument("--expert-cache",type=Path)
    parser.add_argument("--assemble",action="store_true")
    args=parser.parse_args()
    lock,dev,heldout,monitor,_=team.checked_inputs(check_assets=args.assemble)
    accepted,missing=receipts(args.incoming,lock,dev,heldout)
    print("Accepted:",", ".join(sorted(accepted)) or "none")
    print("Missing:",", ".join(missing) or "none")
    if args.assemble:
        require(not missing and args.expert_cache is not None and torch.cuda.is_available(),
                "Assembly requires six verified handoffs, four frozen G17 caches and CUDA")
        team.initialize_runtime()
        cv2.setNumThreads(2)
        torch.set_num_threads(2)
        out=ROOT/"runs/g18_team_assembly"
        out.mkdir(parents=True,exist_ok=True)
        with G4.process_lock(out/"worker.lock"),g9.baseline.gpu_locks():
            if (out/"COMPLETED.json").is_file():
                return
            assemble(accepted,dev,heldout,monitor,args.expert_cache,out,ROOT/"reports/g18_team_assembly")


if __name__=="__main__":
    main()
