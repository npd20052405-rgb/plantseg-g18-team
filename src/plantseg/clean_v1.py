"""Build and verify the PlantSeg Clean v1 manifest from audited evidence."""
import csv
import hashlib
import io
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps

RAW = Path("data/raw/plantseg.zip")
OUT = Path("data/plantseg_clean_v1")
AUDIT = Path("reports/g2_audit")
REVIEW = AUDIT / "review"
SUP = REVIEW / "duy_confirmed/supplement_01"
GRAPH = SUP / "final_graph"
G1 = Path("reports/g1_full/mask_audit.csv")
RAW_MD5 = "9358a66dff88cdd15c4fe009763c40a3"
PRIORITY = ("test", "val", "train")
DIRECT = ("identical", "equivalent_boundary")
THRESHOLDS = {"mask_iou_min": .95, "disagreement_fraction_max": .01,
              "boundary_fraction_min": .98, "boundary_radius_px": 3,
              "lesion_overlap_min": .995}
INPUTS = [
    G1, G1.with_name("summary.json"), AUDIT / "image_mask_metrics.csv",
    AUDIT / "exact_mask_conflicts.csv", REVIEW / "image_automation.csv",
    REVIEW / "image_alignment_verification.csv", REVIEW / "image_review_queue.csv",
    SUP / "conflict_analysis/supplemental_geometry.csv",
    SUP / "final_human/amendments.json", GRAPH / "resolutions.json",
    GRAPH / "effective_duy_visual_votes.csv", GRAPH / "effective_projection_votes.csv",
    GRAPH / "grouping_edges.csv", GRAPH / "manifest_b_preview.csv", GRAPH / "summary.json",
]


def digest(path, algorithm="sha256"):
    with path.open("rb") as file:
        value = hashlib.new(algorithm)
        for block in iter(lambda: file.read(2**20), b""):
            value.update(block)
    return value.hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def output_csv(path, values, fields=None):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields or list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def output_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def load_pair(archive, row):
    """Read a manifest entry, applying EXIF to the JPEG only."""
    with Image.open(io.BytesIO(archive.read(row["image"]))) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    mask = read_mask(archive, row)
    if rgb.shape[:2] != mask.shape:
        raise ValueError(f"Image/mask mismatch: {row['key']}")
    return rgb, mask


def read_mask(archive, row):
    with Image.open(io.BytesIO(archive.read(row["mask"]))) as image:
        mask = np.asarray(image)
    if mask.ndim != 2 or mask.dtype != np.uint8 or mask.max() > 115:
        raise ValueError(f"Unsupported PNG pixels: {row['key']}")
    return np.asarray(mask > 0, dtype=np.uint8)


def measure(left, right):
    intersection = cv2.countNonZero(left & right)
    union = cv2.countNonZero(left | right)
    iou = intersection / union if union else 1
    difference = left ^ right
    changed = cv2.countNonZero(difference)
    area_a, area_b = cv2.countNonZero(left), cv2.countNonZero(right)
    fraction = changed / difference.size
    boundary = ""
    if not changed:
        state = "identical"
    elif iou >= .95 and fraction <= .01:
        kernel = np.ones((3, 3), dtype=np.uint8)
        wide = np.ones((5, 5), dtype=np.uint8)
        near_a, near_b = [cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel), wide)
                          for mask in (left, right)]
        boundary = (cv2.countNonZero(difference & left & near_b)
                    + cv2.countNonZero(difference & right & near_a)) / changed
        state = "equivalent_boundary" if boundary >= .98 else "mixed_disagreement"
    elif iou < .50:
        state = "severe_disagreement"
    elif min(area_a, area_b) < .8 * max(area_a, area_b):
        state = "lesion_extent_difference"
    else:
        state = "mixed_disagreement"
    return {"mask_relation": state, "iou": iou, "disagreement_fraction": fraction,
            "boundary_fraction": boundary, "lesion_pixels_a": area_a, "lesion_pixels_b": area_b}


def scale_matrix(shape, limit):
    h, w = shape
    # Pillow calculates aspect-preserving thumbnail dimensions using its own rounding.
    thumb = Image.new("L", (w, h))
    thumb.thumbnail((limit, limit), Image.Resampling.NEAREST)
    sx, sy = thumb.width / w, thumb.height / h
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]), thumb.width


def compare_aligned(left, right, evidence, limit):
    sa, _ = scale_matrix(left.shape, limit)
    sb, width = scale_matrix(right.shape, limit)
    affine = np.vstack((json.loads(evidence["affine"]), [0, 0, 1]))
    hypothesis = evidence.get("alignment_hypothesis", evidence.get("hypothesis"))
    if hypothesis == "mirrored_then_affine":
        affine = affine @ np.array([[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]])
    elif hypothesis != "normal":
        return {"mask_relation": "unrecognized_transform"}
    mapping = np.linalg.inv(sa) @ affine @ sb
    if not np.all(np.isfinite(mapping)) or abs(np.linalg.det(mapping)) < 1e-8:
        return {"mask_relation": "invalid_transform"}

    def compare_one(a, b, matrix):
        warp = lambda x: cv2.warpAffine(x, matrix[:2], a.shape[::-1], flags=cv2.INTER_NEAREST)
        coverage = warp(np.ones_like(b))
        overlap = cv2.countNonZero(a & coverage) / max(cv2.countNonZero(a), 1)
        return overlap, measure(a & coverage, warp(b))

    coverage_a, forward = compare_one(left, right, mapping)
    coverage_b, reverse = compare_one(right, left, np.linalg.inv(mapping))
    state = forward["mask_relation"]
    if min(coverage_a, coverage_b) < .995:
        state = "insufficient_lesion_overlap"
    elif forward["mask_relation"] not in DIRECT or reverse["mask_relation"] not in DIRECT:
        state = "aligned_disagreement"
    elif "equivalent_boundary" in (forward["mask_relation"], reverse["mask_relation"]):
        state = "equivalent_boundary"
    return {**forward, "mask_relation": state, "iou_reverse": reverse["iou"],
            "coverage_a": coverage_a, "coverage_b": coverage_b}


def technical(original, sample):
    size = (int(original["image_width"]), int(original["image_height"]))
    orientation = int(original["orientation"])
    if orientation in {5, 6, 7, 8}:
        size = size[::-1]
    counts = {int(k): n for k, n in json.loads(original["value_counts"]).items()}
    pixels = int(original["mask_width"]) * int(original["mask_height"])
    return (size == (int(original["mask_width"]), int(original["mask_height"]))
            and sample["aligned_size"] == "True"
            and sample["image"] == original["image"] and sample["mask"] == original["mask"]
            and original["dtype"] == "uint8" and original["mask_ndim"] == "2"
            and counts and min(counts) >= 0 and max(counts) <= 115
            and sum(counts.values()) == pixels and 0 < pixels - counts.get(0, 0) < pixels)


def edge_index(path, predicate):
    return {frozenset((r["left"], r["right"])): r for r in rows(path) if predicate(r)}


def scene_components(edges):
    links = defaultdict(set)
    for e in edges:
        if e["relation"] in {"same_original", "same_scene"}:
            links[e["left"]].add(e["right"])
            links[e["right"]].add(e["left"])
    visited = set()
    for key in sorted(links):
        if key in visited:
            continue
        component, pending = {key}, [key]
        while pending:
            new = links[pending.pop()] - component
            component.update(new)
            pending.extend(sorted(new))
        visited.update(component)
        yield component


def verify_graph(edges, samples, final):
    kept = {r["key"] for r in final if r["status"] == "keep"}
    retained_groups = [samples[k]["group_id"] for k in kept if samples[k]["group_id"]]
    if len(retained_groups) != len(set(retained_groups)):
        raise ValueError("Multiple representatives of a duplicate group")
    for e in edges:
        a, b = (samples[e[k]] for k in ("left", "right"))
        same_group = bool(a["group_id"]) and a["group_id"] == b["group_id"]
        if e["relation"] == "distinct" and same_group:
            raise ValueError(f"Unaccounted graph contradiction: {e['pair_id']}")
        if e["relation"] == "same_original" and not same_group:
            raise ValueError(f"Unaccounted duplicate edge: {e['pair_id']}")
    for component in scene_components(edges):
        splits = {samples[k]["split"] for k in component & kept}
        if "train" in splits and len(splits) > 1:
            raise ValueError("Known scene crosses train and evaluation")


def build(root, target):
    if digest(root / RAW, "md5") != RAW_MD5:
        raise ValueError("Raw PlantSeg ZIP checksum mismatch")
    samples = {r["key"]: r for r in rows(root / GRAPH / "manifest_b_preview.csv")}
    metrics = {r["key"]: r for r in rows(root / AUDIT / "image_mask_metrics.csv")}
    original = {f"{r['split']}/{r['id']}": r for r in rows(root / G1)}
    edges = rows(root / GRAPH / "grouping_edges.csv")
    votes = rows(root / GRAPH / "effective_duy_visual_votes.csv")
    candidates = rows(root / REVIEW / "image_automation.csv")
    if len(samples) != 7774 or samples.keys() != metrics.keys() or samples.keys() != original.keys():
        raise ValueError("Source inventories disagree")
    edge_ids = {r["pair_id"] for r in edges}
    if len(edge_ids) != len(edges) or not edge_ids <= {r["pair_id"] for r in candidates}:
        raise ValueError("Invalid grouping-edge inventory")
    geometry = [(edge_index(root / REVIEW / "image_alignment_verification.csv",
                            lambda r: r["alignment_status"] == "strong" and r["affine"]), 420),
                (edge_index(root / SUP / "conflict_analysis/supplemental_geometry.csv",
                            lambda r: r["strong_alignment"] == "True" and r["affine"]), 780)]
    identity = edge_index(root / REVIEW / "image_automation.csv",
                          lambda r: r["method"] == "entire_exif_rgb_equal_under_d4"
                          and r["exact_transform"] == "identity")
    members = defaultdict(list)
    final = {}
    pair_audit, group_audit = [], []
    with ZipFile(root / RAW) as archive:
        names = set(archive.namelist())
        for key, r in sorted(samples.items()):
            m, o = metrics[key], original[key]
            valid = (m["image"] in names and m["mask"] in names and technical(o, m)
                     and r["plant_disease"] not in {"", "unknown"})
            final[key] = {
                "key": key, "id": m["id"], "split": r["split"], "image": m["image"],
                "mask": m["mask"], "sha256": m["sha256"], "group_id": r["group_id"],
                "plant_disease": r["plant_disease"], "source_host": r["source_host"],
                "lesion_pixels": m["lesion_pixels"], "lesion_fraction": m["lesion_fraction"],
                "lesion_bin": r["lesion_bin"], "orientation": o["orientation"],
                "technical_pass": valid, "status": "keep" if valid else "quarantine",
                "reason": "singleton_g1_technical_pass" if valid else "technical_or_missing_metadata",
                "representative": key if valid else "",
            }
            if r["group_id"]:
                members[r["group_id"]].append(key)

        @lru_cache(maxsize=20)
        def mask(key):
            return read_mask(archive, final[key])

        @lru_cache(maxsize=None)
        def compare(a, b):
            pair = frozenset((a, b))
            x, y = mask(a), mask(b)
            record = {"a": a, "b": b, "group_id": samples[a]["group_id"],
                      "same_plant_disease": samples[a]["plant_disease"] == samples[b]["plant_disease"],
                      "method": "no_valid_direct_alignment", "alignment_pair_id": "",
                      "mask_relation": "unverified_coordinate_frame", "iou": "", "iou_reverse": "",
                      "disagreement_fraction": "", "boundary_fraction": "", "coverage_a": "",
                      "coverage_b": "", "lesion_pixels_a": int(x.sum()), "lesion_pixels_b": int(y.sum())}
            if x.shape == y.shape and (metrics[a]["sha256"] == metrics[b]["sha256"] or pair in identity):
                record.update(measure(x, y))
                record["method"] = "exact_jpeg_or_identity_rgb_frame"
            else:
                for index, limit in geometry:
                    if pair not in index:
                        continue
                    e = index[pair]
                    record.update(compare_aligned(x, y, e, limit) if e["left"] == a
                                  else compare_aligned(y, x, e, limit))
                    if e["left"] != a:
                        record["coverage_a"], record["coverage_b"] = record["coverage_b"], record["coverage_a"]
                        record["lesion_pixels_a"], record["lesion_pixels_b"] = record["lesion_pixels_b"], record["lesion_pixels_a"]
                    record.update(method=f"direct_sift_ransac_{limit}:{e.get('alignment_hypothesis', e.get('hypothesis'))}",
                                  alignment_pair_id=e["pair_id"])
                    break
            pair_audit.append(record)
            return record

        for group, keys in sorted(members.items()):
            ordered = sorted(keys, key=lambda k: (PRIORITY.index(final[k]["split"]), k))
            valid = [k for k in ordered if final[k]["technical_pass"]]
            start = len(pair_audit)
            evidence = {}
            for i, a in enumerate(valid):
                for b in valid[i + 1:]:
                    evidence[frozenset((a, b))] = compare(*sorted((a, b)))
            winner = ""
            if len({samples[k]["plant_disease"] for k in keys}) > 1:
                reason = "plant_disease_conflict"
            elif len(valid) != len(keys):
                reason = "group_technical_exception"
            else:
                for anchor in valid:
                    if all(evidence[frozenset((anchor, other))]["mask_relation"] in DIRECT
                           for other in valid if other != anchor):
                        winner = anchor
                        break
                results = {r["mask_relation"] for r in pair_audit[start:]}
                if winner:
                    reason = "verified_equivalent_annotation"
                elif results - {*DIRECT, "unverified_coordinate_frame", "insufficient_lesion_overlap"}:
                    reason = "substantive_mask_conflict"
                else:
                    reason = "mask_equivalence_unverified"
            group_audit.append({"group_id": group, "size": len(keys), "representative": winner,
                                "reason": reason, "pairs_checked": len(pair_audit) - start,
                                "original_splits": "+".join(sorted({samples[k]["split"] for k in keys})),
                                "plant_disease_count": len({samples[k]["plant_disease"] for k in keys})})
            for key in keys:
                state = ("keep" if key == winner else "duplicate") if winner else "quarantine"
                final[key].update(status=state, representative=winner, reason=reason)

        # Keep source splits. If a confirmed scene spans train and evaluation, remove its train copies.
        for component in scene_components(edges):
            retained = [final[k] for k in component if final[k]["status"] == "keep"]
            if any(r["split"] != "train" for r in retained):
                for r in retained:
                    if r["split"] == "train":
                        for related in final.values():
                            if related["representative"] == r["key"]:
                                related.update(status="quarantine", representative="",
                                               reason="same_scene_train_evaluation")
        for split in PRIORITY:
            subset = [r for r in final.values() if r["split"] == split and r["status"] == "keep"]
            for sample in subset[:2]:
                load_pair(archive, sample)

    final_rows = list(final.values())
    verify_graph(edges, samples, final_rows)
    if Counter(r["status"] for r in final_rows).total() != 7774:
        raise ValueError("Manifest does not reconcile")
    target.mkdir()
    output_csv(target / "all_images.csv", final_rows)
    kept = [r for r in final_rows if r["status"] == "keep"]
    output_csv(target / "split_manifest.csv", kept)
    for split, filename in zip(PRIORITY, ("test.csv", "validation.csv", "train.csv")):
        output_csv(target / filename, [r for r in kept if r["split"] == split])
    for status, filename in (("duplicate", "duplicates.csv"), ("quarantine", "quarantine.csv")):
        output_csv(target / filename, [r for r in final_rows if r["status"] == status], list(final_rows[0]))
    output_csv(target / "duplicate_groups.csv", group_audit)
    output_csv(target / "mask_pair_evidence.csv", pair_audit)
    output_csv(target / "mask_case_triage.csv", [
        {**r, "final_group": final[r["left"]]["group_id"], "final_status": final[r["left"]]["status"],
         "final_reason": final[r["left"]]["reason"]}
        for r in rows(root / AUDIT / "exact_mask_conflicts.csv")])
    shutil.copyfile(root / GRAPH / "grouping_edges.csv", target / "grouping_edges.csv")
    shutil.copyfile(root / GRAPH / "effective_duy_visual_votes.csv", target / "duy_visual_votes.csv")
    shutil.copyfile(root / SUP / "final_human/amendments.json", target / "duy_amendments.json")
    shutil.copyfile(root / GRAPH / "resolutions.json", target / "supplementary_resolutions.json")
    distribution = []
    for dimension in ("plant_disease", "source_host", "lesion_bin"):
        counts = defaultdict(Counter)
        for r in final_rows:
            for split in (r["split"], "all"):
                counts[split, r[dimension]][r["status"]] += 1
        for (split, value), sizes in sorted(counts.items()):
            distribution.append({"dimension": dimension, "split": split, "value": value,
                                 "before": sizes.total(), **{key: sizes[key] for key in ("keep", "duplicate", "quarantine")}})
    output_csv(target / "distribution.csv", distribution)
    source_hashes = {p.as_posix(): digest(root / p) for p in INPUTS}
    source_hashes[RAW.as_posix()] = digest(root / RAW)
    output_json(target / "provenance.json", {
        "input_sha256": source_hashes, "raw_md5": RAW_MD5, "thresholds": THRESHOLDS,
        "implementation_sha256": digest(Path(__file__)), "reviewer_count": 1,
        "reviewer": "Nguyen Pham Duy", "priority": PRIORITY,
    })
    output_json(target / "summary.json", {
        "original": len(final_rows), "counts": dict(Counter(r["status"] for r in final_rows)),
        "splits": {split: dict(Counter(r["status"] for r in final_rows if r["split"] == split)) for split in PRIORITY},
        "groups": len(group_audit), "cross_split_groups": sum("+" in r["original_splits"] for r in group_audit),
        "group_reasons": dict(Counter(r["reason"] for r in group_audit)),
        "quarantine_reasons": dict(Counter(r["reason"] for r in final_rows if r["status"] == "quarantine")),
        "mask_pair_relations": dict(Counter(r["mask_relation"] for r in pair_audit)),
        "effective_human_votes": dict(Counter(r["decision"] for r in votes)),
        "edge_relations": dict(Counter(r["relation"] for r in edges)),
        "candidate_ids_without_grouping_edge": len({r["pair_id"] for r in candidates} - edge_ids),
        "plant_disease_before": len({r["plant_disease"] for r in final_rows}),
        "plant_disease_after": len({r["plant_disease"] for r in kept}),
        "known_leakage_in_retained": 0, "graph_conflicts": 0,
    })
    (target / "checksums.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(target.iterdir())), encoding="ascii")


def verify_checksums(directory):
    expected = {}
    for line in (directory / "checksums.sha256").read_text(encoding="ascii").splitlines():
        checksum, name = line.split("  ", 1)
        if name in expected or Path(name).name != name:
            raise ValueError(f"Invalid checksum entry: {name}")
        expected[name] = checksum
    if set(expected) != {p.name for p in directory.iterdir() if p.name != "checksums.sha256"}:
        raise ValueError("Clean version files differ from checksum inventory")
    for name, checksum in expected.items():
        if digest(directory / name) != checksum:
            raise ValueError(f"Checksum mismatch: {name}")


def generate(root, verify_only=False, rebuild=False):
    published = root / OUT
    if verify_only:
        verify_checksums(published)
        return
    if published.exists() and not rebuild:
        raise FileExistsError(published)
    with tempfile.TemporaryDirectory(prefix=".plantseg_clean_", dir=published.parent) as temp:
        staging = Path(temp) / "version"
        cv2.setNumThreads(1)
        build(root, staging)
        verify_checksums(staging)
        if rebuild:
            verify_checksums(published)
            if (staging / "checksums.sha256").read_bytes() != (published / "checksums.sha256").read_bytes():
                raise ValueError("Rebuild differs from published version")
        else:
            staging.rename(published)
