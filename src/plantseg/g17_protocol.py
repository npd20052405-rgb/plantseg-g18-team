"""Freeze a group-aware development partition and audit historical evidence."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np

from . import g9_g10_pilot as g9
from .clean_v1 import load_pair
from .g7_crps import require
from .leakage_safe import CANDIDATE

G4, ROOT = g9.engine, g9.ROOT
RUN = ROOT / "runs/g17_extended"
OUT = ROOT / "reports/g17_extended"
PARTITIONS = ("expert_train", "expert_inner_val", "meta_train")


def put_csv(path, data):
    if data:
        fields = list(dict.fromkeys(field for row in data for field in row))
        G4.atomic(path, lambda tmp: G4.output_csv(tmp, data, fields))


def immutable_json(path, data):
    if path.exists():
        require(g9.READ(path) == data, f"Frozen experiment input changed: {path.name}")
    else:
        G4.save_json(path, data)


def alloc(train, monitor, lesion):
    # Connect duplicate and risk namespaces transitively, including groups
    # that touch only through metadata of different members.
    keys = sorted(row["key"] for row in train)
    root = dict(zip(keys, keys, strict=True))

    def find(key):
        while root[key] != key:
            root[key] = root[root[key]]
            key = root[key]
        return key

    known = {}
    for row in train:
        for field in ("risk_group", "duplicate_group"):
            if row[field]:
                key = row["key"]
                first = known.setdefault((field, row[field]), key)
                left, right = sorted((find(key), find(first)))
                root[right] = left
    groups = defaultdict(list)
    for key in keys:
        groups[find(key)].append(key)
    targets = np.array([len(keys) - round(.1 * len(keys)) - round(.2 * len(keys)),
                        round(.1 * len(keys)), round(.2 * len(keys))])
    bins = {key: int(np.searchsorted([.01, .05, .10], lesion[key], side="right")) for key in keys}
    wanted = targets[:, None] * np.bincount(list(bins.values()), minlength=4)[None, :] / len(keys)
    counts = np.zeros(3, dtype=int)
    strata = np.zeros((3, 4), dtype=int)
    assignment = {}
    rng = np.random.default_rng(42)
    ordered = sorted(groups.items())
    ordered = sorted((ordered[i] for i in rng.permutation(len(ordered))),
                     key=lambda item: (not bool(monitor.intersection(item[1])), -len(item[1])))
    require(monitor <= set(keys), "Monitor is outside original Train")
    for group, members in ordered:
        histogram = np.bincount([bins[key] for key in members], minlength=4)
        if monitor.intersection(members):
            index = 0
        else:
            # Incremental squared error to the frozen targets, with a
            # stronger weight on absolute image counts than on size strata.
            cost = (2 * (counts-targets) * len(members) + len(members)**2) / np.maximum(targets, 1)
            cost += .25 * (((2 * (strata-wanted) * histogram + histogram**2)
                            / np.maximum(wanted, 1)).sum(axis=1))
            index = int(np.argmin(cost))
        counts[index] += len(members)
        strata[index] += histogram
        assignment.update({key: (PARTITIONS[index], group) for key in members})
    require(all(counts) and len(assignment) == len(train), "Incomplete held-out split")
    return assignment, dict(zip(PARTITIONS, counts.tolist(), strict=True)), strata.tolist()


def split(dev, monitor, archive):
    train = sorted((r for r in dev if r["split"] == "train"), key=lambda row: row["key"])
    files = [
        ROOT / CANDIDATE / "image_pair_evidence.csv",
        ROOT / "reports/g2_audit/exhaustive_retrieval/new_verification.csv",
    ]
    audit_root = ROOT / "data/plantseg_leakage_safe_expanded_candidate"
    parent = ROOT / CANDIDATE
    parent_verified = {filename: expected for expected, filename in
                       (line.split(maxsplit=1) for line in (parent/"checksums.sha256").read_text().splitlines())}
    require(G4.digest(files[0]) == parent_verified[files[0].name] and
            G4.digest(files[1]) == g9.READ(audit_root/"provenance.json")["new_evidence_sha256"],
            "Known relation artifacts differ from the benchmark provenance")
    attrs = G4.profiles(train)
    for row in train:
        require({"risk_group", "duplicate_group", "image", "mask", "sha256"} <= row.keys(),
                "Required risk metadata is missing")
    assignment, counts, bins = alloc(train, monitor, {k: v["lesion_fraction"] for k, v in attrs.items()})
    output = OUT / "held_out_split.csv"
    audit = OUT / "held_out_split_audit.json"
    if output.exists() and audit.exists():
        saved = g9.READ(audit)
        result = G4.rows(output)
        require(saved["sha256"] == G4.digest(output) and saved["benchmark"] == G4.EXPECTED_SHA
                and len(result) == len(train)
                and {r["key"]: (r["partition"], r["isolation_group"]) for r in result} == assignment,
                "Frozen split checksum, IDs or groups changed")
        return result, saved
    fields = defaultdict(dict)
    result = []
    with ZipFile(archive) as raw:
        for row in train:
            partition, group = assignment[row["key"]]
            rgb, _ = load_pair(raw, row)
            height, width = rgb.shape[:2]
            pixel = sha256(struct.pack("<II", width, height) + rgb.tobytes()).hexdigest()
            jpeg = sha256(raw.read(row["image"])).hexdigest()
            require(row["sha256"] == jpeg, f"Original JPEG hash differs: {row['key']}")
            for field, value in (("image", row["image"]), ("mask", row["mask"]), ("file", jpeg),
                                 ("rgb", pixel), ("group", group)):
                previous = fields[field].setdefault(value, partition)
                require(previous == partition, f"Internal split shares {field}: {row['key']}")
            result.append({**row, "partition": partition, "isolation_group": group, "rgb_sha256": pixel})
    retained = {r["key"] for r in dev}
    checked = Counter()
    for path in files:
        for edge in G4.rows(path):
            if edge["decision"] in {"distinct", "confirmed_distinct"}:
                continue
            a, b = edge["left"], edge["right"]
            if a in assignment and b in retained or b in assignment and a in retained:
                require(a in assignment and b in assignment and assignment[a][0] == assignment[b][0],
                        f"Known relation violates split isolation: {a} / {b}")
                checked[edge["decision"]] += 1
    require(all(assignment[key][0] == "expert_train" for key in monitor), "Monitor left Expert-Train")
    put_csv(output, result)
    saved = dict(benchmark=G4.EXPECTED_SHA, sha256=G4.digest(output), seed=42, partitions=counts,
                 lesion_bins=["<1%", "1–<5%", "5–<10%", ">=10%"], lesion_band_counts=bins,
                 monitor=len(monitor), groups=len(fields["group"]), links=dict(checked),
                 relation_artifacts={path.name: G4.digest(path) for path in files}, test_locked=True)
    immutable_json(audit, saved)
    return result, saved


def fairness():
    rows = []
    legacy = {"g4_segformer_b0_seed42", "g4_baseline_v2"}
    for path in sorted((ROOT/"runs").glob("*/*/config.json")):
        if path.parent.parent == RUN:
            continue
        cfg = g9.READ(path)
        stage = path.parent.parent.name
        manifest = cfg.get("benchmark_sha256")
        state = g9.READ(path.parent/"status.json", {})
        audit_files = sorted(p.name for p in path.parent.glob("*summary.json"))
        if stage in legacy:
            category = "historical protocol"
        elif stage == "g4_baseline_v3":
            category = "controlled architecture comparison"
        elif stage in {"g4_baseline_v3_continuation", "g8_architecture_pilot"}:
            category = "complete-method comparison when native objective differs"
        elif stage in {"g7_1_crps", "g7_2_generalization", "g9_strong_backbone"}:
            category = "enhanced training comparison"
        else:
            category = "complete-method comparison"
        monitored = stage not in legacy and manifest == G4.EXPECTED_SHA
        row = dict(stage=stage, run=path.parent.name, algorithm=cfg.get("name", cfg.get("id")),
                   category=category, state=state.get("state"), config=str(path.relative_to(ROOT)),
                   config_sha256=G4.digest(path), manifest_sha256=manifest, train=4442 if monitored else None,
                   validation=749 if monitored else None, split_id_provenance="locked manifest" if monitored else "unverified",
                   monitor_size=cfg.get("monitor_size"), monitor_id_sha256="verify against run/checkpoint identity",
                   seed=cfg.get("seed"), resolution=cfg.get("size"), threshold=cfg.get("threshold"),
                   optimizer=cfg.get("optimizer", "AdamW where verified in stage trainer"),
                   lr=cfg.get("lr"), weight_decay=cfg.get("weight_decay"),
                   augmentation=cfg.get("augmentation") or cfg.get("photometric_bounds", "see stage trainer"),
                   ema_decay=cfg.get("ema_decay"), batch=cfg.get("batch"), accumulation=cfg.get("accumulation"),
                   effective_batch=(cfg["batch"]*cfg["accumulation"] if cfg.get("batch") and cfg.get("accumulation") else None),
                   epochs=cfg.get("epochs"), patience=cfg.get("patience"), early_stopping=cfg.get("early_stopping"),
                   training_loss=cfg.get("training_objective") or cfg.get("optimization_loss") or cfg.get("loss"),
                   evaluation_loss=cfg.get("evaluation_loss") or cfg.get("eval_objective", "see stage evaluator"),
                   checkpoint_policy=cfg.get("checkpoint_selection", "verify against stage history"),
                   pretrained=cfg.get("source") or cfg.get("weights"), evaluator="see stage implementation",
                   evidence="; ".join(audit_files))
        rows.append(row)
    rows.extend([dict(stage="G11/G16", run="E1", algorithm="Equal Soft Voting", category="matched fusion comparison",
                      manifest_sha256=G4.EXPECTED_SHA, evidence="G16 E1 replay and original Expert cache"),
                 dict(stage="G16", run="oracle", algorithm="Ground-truth oracle", category="diagnostic only",
                      evidence="G16_ORACLE_COMPARISON.csv")])
    put_csv(OUT/"FAIR_COMPARISON_MATRIX.csv", rows)
    return rows
