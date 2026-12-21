"""Run and compare a fixed eight-image checkpoint replay across member GPUs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import g18_team as team
from .g17_protocol import G4
from .g7_crps import require
from .team_platform import hardware


@torch.inference_mode()
def replay(folder, output, policy):
    _, dev, _, monitor, _ = team.checked_inputs()
    receipt = G4.saved_json(folder / "handoff.json")
    summary = G4.saved_json(folder / "checkpoint_comparison.json")
    choice = summary["checkpoints"][policy]
    checkpoint = folder / choice["file"]
    fingerprint = G4.digest(checkpoint)
    require(fingerprint == choice["sha256"] == receipt["files"][choice["file"]], "Replay checkpoint hash differs")
    selected = sorted((r for r in dev if r["key"] in monitor and r["split"] == "train"), key=lambda r: r["key"])[:8]
    model = team.local.LocalExpert().cuda().eval()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    require(saved["identity"] == summary["identity"] and saved["epoch"] == choice["epoch"], "Replay checkpoint metadata differs")
    model.load_state_dict(saved["model"], strict=True)
    dataset = team.local.LocalDataset(team.RAW, selected, "L0", False)
    logits = []
    try:
        for i in range(len(selected)):
            x, _, _, _ = dataset[i]
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(pixel_values=x[None].cuda()).logits
            logits.append(prediction[0, 0].float().cpu().numpy())
    finally:
        dataset.close()
    values = np.stack(logits)
    require(np.isfinite(values).all(), "Replay produced non-finite values")
    meta = dict(checkpoint=fingerprint, keys=[r["key"] for r in selected],
                environment=hardware(gpu=True), shape=list(values.shape), test_locked=True)
    with output.open("xb") as stream:
        np.savez(stream, logits=values, metadata=json.dumps(meta))


def compare(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        one, two = (json.loads(x["metadata"].item()) for x in (a, b))
        require(all(one[k] == two[k] for k in ("checkpoint", "keys", "shape")), "Compare the same checkpoint and Train IDs")
        x, y = a["logits"], b["logits"]
        require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid replay arrays")
        error = np.abs(x - y)
        return dict(mean_abs_logit=float(error.mean()), max_abs_logit=float(error.max()),
                    p99_abs_logit=float(np.quantile(error, .99)),
                    fraction_different_binary=float(np.mean((x >= 0) != (y >= 0))),
                    first=one["environment"]["gpu"], second=two["environment"]["gpu"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("replay")
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--policy", choices=("eligible", "unrestricted"), default="unrestricted")
    p = actions.add_parser("compare")
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        print(json.dumps(compare(args.first, args.second), indent=2))
    else:
        with team.g9.baseline.gpu_locks():
            replay(args.folder, args.output, args.policy)
