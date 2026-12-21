"""Evaluate the 16 additional full-training configurations with the frozen policy."""
from unittest.mock import patch

from . import g18_evaluate as ev, g18_policy as policy, g18_team_collect as collector
from .g17_protocol import G4, ROOT, put_csv, immutable_json
from .g7_crps import require

PROTOCOLS = {name: tuple(policy.REGISTRY) for name in policy.PROTOCOLS}
EXTRA = tuple(code for code in PROTOCOLS["F-full"] if code not in policy.PROTOCOLS["F-full"])


def registry():
    return [dict(protocol=p, code=c, method=policy.REGISTRY[c], primary=c == policy.PRIMARY)
            for p, codes in PROTOCOLS.items() for c in codes]


def merge(original, extension):
    rows = original + extension
    expected = {(r["protocol"], r["code"]) for r in registry()}
    require(len(rows) == 90 and {(r["protocol"], r["code"]) for r in rows} == expected,
            "Missing or duplicate evaluation configurations")
    return rows


def assemble(accepted, dev, heldout, monitor, expert_cache):
    run = ROOT / "runs/team_cier_90"
    reports = ROOT / "reports/team_cier_90"
    standard = reports / "reference_74"
    extension = reports / "additional_16"
    extra_run = run / "additional_16"
    for path in (reports, extension, extra_run):
        path.mkdir(parents=True, exist_ok=True)
    previous_evaluate = ev.evaluate
    previous_aggregate = ev.aggregate

    def aggregate(rows):
        result = previous_aggregate(rows)
        tp, fp, fn = (sum(int(row[k]) for row in rows) for k in ("tp", "fp", "fn"))
        dice_denom = 2 * tp + fp + fn
        iou_denom = tp + fp + fn
        return {**result, "micro_dice": 2 * tp / dice_denom if dice_denom else 1.0,
                "micro_iou": tp / iou_denom if iou_denom else 1.0}

    def evaluate(protocol, bank, rows, monitor, models, calibration, choices, quality, identity):
        result = previous_evaluate(protocol, bank, rows, monitor, models, calibration, choices, quality, identity)
        if protocol == "F-full":
            with patch.multiple(ev, RUN=extra_run, OUT=extension), patch.dict(policy.PROTOCOLS, {"F-full": EXTRA}):
                extra = previous_evaluate(protocol, bank, rows, monitor, models, calibration, choices, quality,
                                          {**identity, "registry": list(EXTRA)})
            with patch.dict(policy.PROTOCOLS, {"F-full": PROTOCOLS["F-full"]}):
                metrics, groups, paired = ev.summarize(protocol, result[0] + extra[0], result[1] + extra[1])
            put_csv(extension / "results.csv", [r for r in metrics if r["code"] in EXTRA])
            groups = [r for r in groups if r["code"] in EXTRA]
            paired = [r for r in paired if r["reference"] in EXTRA]
            if groups:
                put_csv(extension / "groups.csv", groups)
            if paired:
                put_csv(extension / "paired.csv", paired)
        return result

    with patch.multiple(ev, evaluate=evaluate, aggregate=aggregate):
        collector.assemble(accepted, dev, heldout, monitor, expert_cache, run, standard)
    results = merge(G4.rows(standard / "G18_RESULTS.csv"), G4.rows(extension / "results.csv"))
    put_csv(reports / "results_90.csv", results)
    for base, extra, name in (
        ("G18_SMALL_LESIONS.csv", "groups.csv", "lesion_subgroups.csv"),
        ("G18_PAIRED_BOOTSTRAP.csv", "paired.csv", "paired_bootstrap.csv"),
    ):
        combined = [r for path in (standard / base, extension / extra) if path.exists() for r in G4.rows(path)]
        if combined:
            put_csv(reports / name, combined)
    put_csv(reports / "ablation.csv", [r for r in results if int(r["code"][1:]) >= 13])
    immutable_json(reports / "registry.json", dict(rows=registry(), test_locked=True, additional_fits=0))
    primary = next(r for r in results if r["protocol"] == "F-full" and r["code"] == policy.PRIMARY)
    immutable_json(reports / "summary.json", dict(
        primary=primary, accounting=len(results), blocked=sum(r["status"] == "BLOCKED" for r in results),
        additional_fits=0, sha256=G4.digest(reports / "results_90.csv"), test_locked=True))
