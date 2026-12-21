"""Build a PlantSeg leakage candidate without using review decisions or mask scores."""
import io
import json
import math
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from .clean_v1 import (AUDIT, G1, GRAPH, OUT, PRIORITY, RAW, REVIEW, digest, output_csv,
                       output_json, rows, scene_components, verify_checksums)
from .g2_verify import exact_transform

CANDIDATE = Path("data/plantseg_leakage_safe_candidate")
MINIMUM = {"inliers": 35, "inlier_fraction": .85, "coverage_left": .12, "coverage_right": .12,
           "overlap_left": .85, "overlap_right": .85, "intensity_ncc": .985,
           "gradient_ncc": .90, "textured_tiles": 8, "tile_ncc_p25": .97}
MAXIMUM = {"median_reprojection_px": .75, "absolute_gray_error": 8}
CONFIRMED = {"exact_jpeg", "exact_rgb_d4", "strong_geometric_duplicate"}
INPUTS = [AUDIT / "image_mask_metrics.csv", AUDIT / "near_duplicates.csv",
          AUDIT / "embedding_candidates.csv", REVIEW / "image_exact_verification.csv",
          REVIEW / "image_alignment_verification.csv"]
HISTORICAL_VOTES = GRAPH / "effective_duy_visual_votes.csv"


def pair_key(a, b):
    return tuple(sorted((a, b)))


def strong_geometry(row):
    if not row or row["alignment_status"] != "strong" or row["alignment_hypothesis"] not in {
        "normal", "mirrored_then_affine"
    }:
        return False
    try:
        matrix = np.asarray(json.loads(row["affine"]), dtype=float)
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            return False
        scales = np.linalg.svd(matrix[:, :2], compute_uv=False)
        if not (.25 <= scales[-1] <= scales[0] <= 4 and scales[0] / scales[-1] <= 1.16):
            return False
        high = all(math.isfinite(float(row[k])) and float(row[k]) >= v for k, v in MINIMUM.items())
        low = all(math.isfinite(float(row[k])) and 0 <= float(row[k]) <= v for k, v in MAXIMUM.items())
        return high and low
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return False


def components(pairs):
    return list(scene_components({"left": a, "right": b, "relation": "same_original"} for a, b in pairs))


def assignments(samples, evidence):
    groups = components(pair for pair, e in evidence.items() if e["decision"] in CONFIRMED)
    group_ids = {key: f"A{number:04}" for number, group in enumerate(groups, 1) for key in group}
    unit = {key: group_ids.get(key, key) for key in samples}
    members = defaultdict(list)
    for key, group in unit.items():
        members[group].append(key)
    unresolved = {pair_key(unit[a], unit[b]) for (a, b), e in evidence.items()
                  if e["decision"] == "uncertain" and unit[a] != unit[b]}
    risk_ids = {}
    risk_groups = components(unresolved)
    for number, component in enumerate(risk_groups, 1):
        for group in component:
            risk_ids[group] = f"R{number:04}"
    buckets = defaultdict(set)
    for group in members:
        buckets[risk_ids.get(group, group)].add(group)

    result = {}
    for related in buckets.values():
        winner_split = min((samples[key]["split"] for group in related for key in members[group]),
                           key=PRIORITY.index)
        for group in related:
            eligible = [key for key in members[group] if samples[key]["split"] == winner_split]
            winner = min(eligible, default="")
            for key in members[group]:
                if winner:
                    status = "keep" if key == winner else "duplicate"
                    reason = "image_only_representative" if key == winner else "confirmed_redundant_copy"
                else:
                    status, reason = "hold", "unresolved_image_link_lower_priority_split"
                result[key] = {"key": key, "duplicate_group": group_ids.get(key, ""),
                               "risk_group": risk_ids.get(group, ""), "image_status": status,
                               "image_reason": reason, "representative": winner}
    return result, groups, risk_groups


def classify(root, samples):
    computed = defaultdict(dict)
    _, hash_csv, embed_csv, rgb_csv, geom_csv = INPUTS
    for row in rows(root / hash_csv):
        computed[pair_key(row["left"], row["right"])]["pHash_dHash"] = {
            field: row[field] for field in ("phash_distance", "dhash_distance")}
    for row in rows(root / embed_csv):
        computed[pair_key(row["left"], row["right"])]["DINOv2"] = row["cosine_similarity"]
    hash_groups = defaultdict(list)
    for key, row in samples.items():
        hash_groups[(row["sha256"], row["md5"])].append(key)
    for group in hash_groups.values():
        for a, b in combinations(sorted(group), 2):
            computed[a, b]["exact_jpeg"] = True
    for row in rows(root / geom_csv):
        key = pair_key(row["left"], row["right"])
        if key not in computed:
            continue
        geometry_fields = [*MINIMUM, *MAXIMUM, "affine", "alignment_hypothesis", "alignment_status"]
        computed[key]["geometry"] = {field: row[field] for field in geometry_fields}
    with ZipFile(root / RAW) as archive:
        for row in rows(root / rgb_csv):
            if row["method"] != "entire_exif_rgb_equal_under_d4":
                continue
            a, b = row["left"], row["right"]
            images = []
            for key in (a, b):
                with Image.open(io.BytesIO(archive.read(samples[key]["image"]))) as image:
                    images.append(np.asarray(ImageOps.exif_transpose(image).convert("RGB")))
            transform = exact_transform(*images)
            if not transform:
                raise ValueError(f"Failed to reproduce RGB proof for {a} / {b}")
            computed[pair_key(a, b)]["exact_rgb_d4"] = {"left": a, "right": b, "transform": transform}
    result = {}
    for pair, proof in sorted(computed.items()):
        if not set(pair) <= samples.keys():
            raise ValueError(f"Unknown image in evidence: {pair}")
        decision = "uncertain"
        if proof.get("exact_jpeg"):
            decision = "exact_jpeg"
        elif proof.get("exact_rgb_d4"):
            decision = "exact_rgb_d4"
        elif strong_geometry(proof.get("geometry")):
            decision = "strong_geometric_duplicate"
        result[pair] = {"left": pair[0], "right": pair[1], "decision": decision,
                        "evidence": json.dumps(proof, sort_keys=True)}
    return result


def audit_masks(root, images):
    """Read independent saved mask checks. No mask evidence participates in grouping."""
    original = {f"{r['split']}/{r['id']}": r for r in rows(root / G1)}
    components_by_key = {r["key"]: r for r in rows(root / AUDIT / "mask_components_full.csv")}
    disagreement = defaultdict(list)
    for e in rows(root / AUDIT / "exact_mask_conflicts.csv"):
        if not e["iou"] or float(e["iou"]) == 1:
            continue
        for key in (e["left"], e["right"]):
            disagreement[key].append(float(e["iou"]))
    result = {}
    for key, img in images.items():
        row, topology = original[key], components_by_key[key]
        counts = {int(k): n for k, n in json.loads(row["value_counts"]).items()}
        pixels = int(row["mask_width"]) * int(row["mask_height"])
        size = (int(row["image_width"]), int(row["image_height"]))
        if int(row["orientation"]) in {5, 6, 7, 8}:
            size = size[::-1]
        valid = (size == (int(row["mask_width"]), int(row["mask_height"]))
                 and row["image"] == img["image"] and row["mask"] == img["mask"]
                 and row["mask_ndim"] == "2" and row["dtype"] == "uint8" and counts
                 and min(counts) >= 0 and max(counts) <= 115 and sum(counts.values()) == pixels)
        flags = []
        foreground = pixels - counts.get(0, 0)
        if foreground != int(topology["lesion_pixels"]):
            raise ValueError(f"Mask audit disagreement: {key}")
        if foreground in (0, pixels):
            flags.append("empty_mask" if foreground == 0 else "full_frame_mask")
        minimum_iou = min(disagreement[key], default=None)
        if minimum_iou is not None:
            flags.append("known_exact_jpeg_mask_disagreement")
            if minimum_iou < .50:
                flags.append("exact_jpeg_mask_iou_below_0.50")
        if not valid:
            flags.append("technical_mask_failure")
        result[key] = {"key": key, "mask_technical_status": "pass" if valid else "fail",
                       "lesion_fraction": topology["lesion_fraction"], "components": topology["components"],
                       "min_exact_jpeg_mask_iou": "" if minimum_iou is None else minimum_iou,
                       "mask_flags": "|".join(flags)}
    return result


def validate_manifest(result, evidence, manifest):
    keys = [r["key"] for r in manifest]
    if len(keys) != len(set(keys)) or set(keys) != {k for k, v in result.items() if v["image_status"] == "keep"}:
        raise ValueError("Retained manifest does not agree with image assignment")
    used_groups, risk_splits = set(), defaultdict(set)
    for row in manifest:
        group, risk = row["duplicate_group"], row["risk_group"]
        if group:
            if group in used_groups:
                raise ValueError(f"Multiple retained images in confirmed group {group}")
            used_groups.add(group)
        if risk:
            risk_splits[risk].add(row["split"])
    if any(len(splits) > 1 for splits in risk_splits.values()):
        raise ValueError("Unresolved risk component crosses splits")
    kept = set(keys)
    for (a, b), edge in evidence.items():
        if a in kept and b in kept:
            if edge["decision"] in CONFIRMED or result[a]["risk_group"] != result[b]["risk_group"]:
                raise ValueError(f"Image evidence unaccounted: {a} / {b}")


def build(root, directory):
    # Read only the verified raw ZIP fingerprint. Clean v1 decisions are unnecessary here.
    raw_hash = digest(root / RAW)
    g1_archive_md5 = json.loads((root / G1.with_name("summary.json")).read_text(encoding="utf-8"))["md5"]
    if digest(root / RAW, "md5") != g1_archive_md5:
        raise ValueError("Raw archive does not match the G1 audit")
    inventory = rows(root / INPUTS[0])
    samples = {r["key"]: r for r in inventory}
    if len(inventory) != 7774 or len(samples) != 7774:
        raise ValueError("Unexpected PlantSeg inventory")
    evidence = classify(root, samples)
    result, groups, risks = assignments(samples, evidence)
    image_manifest = [{**result[k], "split": r["split"], "image": r["image"], "mask": r["mask"],
                       "sha256": r["sha256"]}
                      for k, r in sorted(samples.items())]
    keep = [r for r in image_manifest if r["image_status"] == "keep"]
    validate_manifest(result, evidence, keep)
    mask_report = audit_masks(root, samples)
    usable = [r for r in keep if mask_report[r["key"]]["mask_technical_status"] == "pass"]
    target = directory
    target.mkdir()
    output_csv(target / "all_images.csv", image_manifest)
    output_csv(target / "image_pair_evidence.csv", list(evidence.values()))
    output_csv(target / "mask_quality_audit.csv", list(mask_report.values()))
    output_csv(target / "split_manifest.csv", usable)
    for split, name in zip(PRIORITY, ("test", "validation", "train")):
        output_csv(target / f"{name}.csv", [r for r in usable if r["split"] == split], list(keep[0]))
    split_counts = {split: dict(Counter(r["image_status"] for r in image_manifest if r["split"] == split))
                    for split in PRIORITY}
    exact_groups = components(pair for pair, e in evidence.items() if e["decision"] in {"exact_jpeg", "exact_rgb_d4"})
    risk_members = defaultdict(set)
    for k, r in result.items():
        if r["risk_group"]:
            risk_members[r["risk_group"]].add(samples[k]["split"])
    output_json(target / "image_summary.json", {
        "original": len(samples), "candidate_pairs": len(evidence),
        "pairs_by_decision": {**dict(Counter(e["decision"] for e in evidence.values())), "distinct": 0},
        "unresolved_cross_split_pairs": sum(e["decision"] == "uncertain" and
            samples[a]["split"] != samples[b]["split"] for (a, b), e in evidence.items()),
        "exact_groups": len(exact_groups),
        "confirmed_groups": len(groups),
        "confirmed_cross_split_groups": sum(len({samples[k]["split"] for k in g}) > 1 for g in groups),
        "unresolved_components": len(risks),
        "unresolved_cross_split_components": sum(len(s) > 1 for s in risk_members.values()),
        "split_counts": split_counts,
        "usable_counts": dict(Counter(r["split"] for r in usable)),
        "retained_mask_flag_counts": dict(Counter(f for r in usable
                    for f in mask_report[r["key"]]["mask_flags"].split("|") if f)),
        "mask_technical_failures_among_image_representatives": len(keep) - len(usable),
        "known_confirmed_or_unresolved_cross_split": 0,
    })
    quality_sources = [G1, G1.with_name("summary.json"), AUDIT / "mask_components_full.csv",
                       AUDIT / "exact_mask_conflicts.csv"]
    output_json(target / "provenance.json", {
        "raw_zip_sha256": raw_hash,
        "duplicate_policy_minimum": MINIMUM, "duplicate_policy_maximum": MAXIMUM,
        "scale_bounds": [.25, 4], "maximum_anisotropy": 1.16, "split_priority": PRIORITY,
        "inputs": {p.as_posix(): digest(root / p) for p in [*INPUTS, *quality_sources]},
        "implementation_sha256": digest(Path(__file__)),
    })
    (target / "checksums.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(target.iterdir())), encoding="ascii")


def main():
    root = Path(__file__).resolve().parents[2]
    version = root / CANDIDATE
    if not version.exists():
        with tempfile.TemporaryDirectory(prefix=".plantseg_leakage_", dir=version.parent) as temp:
            stage = Path(temp) / "candidate"
            build(root, stage)
            verify_checksums(stage)
            stage.rename(version)
    verify_checksums(version)
    print((version / "image_summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
