"""G7.2-B paired Train views and EMA, using the locked G4 segmentation loss."""
from copy import deepcopy
from hashlib import sha256
import math
from zipfile import ZipFile

import numpy as np
import torch

from .clean_v1 import load_pair
from .g4_data import transform_pair
from .g4_metrics import loss_parts
from .g4_train import resized
from .g7_crps import member_guard, require, v3


def views(rgb, mask, size, seed, index, spec, with_weak):
    # The G4 probabilities and operation order are unchanged.
    a, b, c, d = np.random.default_rng([seed, index, 10]).random(4)
    geometry = dict(horizontal=a < .5, vertical=b < .15, angle=(d-.5)*16 if c < .35 else 0.)
    lo, hi = spec["strong_brightness_contrast"]
    brightness, contrast = np.random.default_rng([seed, index, 11]).uniform(lo, hi, 2)
    strong, target = transform_pair(rgb, mask, size, **geometry, brightness=brightness, contrast=contrast)
    weak = None
    if with_weak:
        lo, hi = spec["weak_brightness_contrast"]
        brightness, contrast = np.random.default_rng([seed, index, 12]).uniform(lo, hi, 2)
        weak, weak_target = transform_pair(rgb, mask, size, **geometry, brightness=brightness, contrast=contrast)
        require(torch.equal(target, weak_target), "Weak/strong mask geometry differs")
    return strong, target, weak


class PilotTrain(v3.DevelopmentDataset):
    def __init__(self, archive, records, size, config):
        super().__init__(archive, records, size, training=True)
        self.spec = config["pilot"]
        self.with_weak = config["consistency_enabled"]
        self.epoch_seed = config["seed"] + 1
        for row in records:
            member_guard(row)

    def __getitem__(self, i):
        if self.zip is None:
            self.zip = ZipFile(self.path)
        row = self.records[i]
        rgb, mask = load_pair(self.zip, row)
        strong, target, weak = views(rgb, mask, self.size, self.epoch_seed, i, self.spec, self.with_weak)
        return strong, target, weak, row["key"]


class PilotModel(torch.nn.Module):
    """The G4 engine checkpoints both states and evaluates the EMA prediction."""
    def __init__(self, student):
        super().__init__()
        self.student = student
        self.ema = deepcopy(student).requires_grad_(False).eval()

    def forward(self, pixel_values):
        return self.ema(pixel_values=pixel_values)

    def teacher_probabilities(self, image, size):
        with torch.no_grad():
            self.ema.eval()
            return resized(self.ema(pixel_values=image).logits, size).sigmoid()

    @torch.no_grad()
    def update_ema(self, decay):
        for avg, current in zip(self.ema.parameters(), self.student.parameters(), strict=True):
            if current.requires_grad and current.is_floating_point():
                avg.lerp_(current, 1-decay)
            else:
                avg.copy_(current)
        for avg, current in zip(self.ema.buffers(), self.student.buffers(), strict=True):
            avg.copy_(current)


def tensor_fingerprint(model):
    fingerprint = sha256()
    for name, tensor in model.state_dict().items():
        fingerprint.update(name.encode())
        fingerprint.update(repr((tuple(tensor.shape), str(tensor.dtype))).encode())
        fingerprint.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


def balanced_consistency(student, teacher, target):
    error = (student.float() - teacher.detach().float()).square().flatten(1)
    foreground = target.flatten(1).bool()
    foreground_count = foreground.sum(1)
    background_count = foreground.shape[1] - foreground_count
    foreground_mean = (error * foreground).sum(1) / foreground_count.clamp_min(1)
    background_mean = (error * ~foreground).sum(1) / background_count.clamp_min(1)
    classes_present = (foreground_count > 0).int() + (background_count > 0).int()
    return (foreground_mean + background_mean) / classes_present


def weight(config, epoch):
    spec = config["pilot"]
    return spec["alpha_max"] * min(1., epoch / spec["alpha_ramp_epochs"]) if config["consistency_enabled"] else 0.


def optimize(model, optimizer, scaler, batches, config, progress=None, *, on_update=None, stream_hash=None):
    """Use G4 sample-weighted accumulation. The AdamW post-step hook owns EMA updates."""
    model.student.train()
    model.ema.eval()
    optimizer.zero_grad(set_to_none=True)
    device = next(model.student.parameters()).device
    total = torch.zeros(5, device=device)
    seen = updates = attempted = 0
    accumulation = config["accumulation"]
    batches.dataset.epoch_seed = batches.generator.initial_seed()
    alpha = weight(config, batches.dataset.epoch_seed - config["seed"])

    def success(*_):
        nonlocal updates
        model.update_ema(config["pilot"]["ema_decay"])
        updates += 1

    handle = optimizer.register_step_post_hook(success)
    try:
        for step, (strong, target, weak, keys) in enumerate(batches, 1):
            if stream_hash is not None:
                stream_hash.update("\n".join(keys).encode())
                for tensor in (strong, target):
                    stream_hash.update(tensor.numpy().tobytes())
            x, y = strong.to(device, non_blocking=True), target.to(device, non_blocking=True)
            if (step-1) % accumulation == 0:
                denominator = min(config["batch"]*accumulation, len(batches.dataset)-seen)
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                logits = model.student(pixel_values=x).logits
                require(logits.ndim == 4 and logits.shape[:2] == (len(x), 1), "Unexpected student logits shape")
                if config["consistency_enabled"]:
                    q = model.teacher_probabilities(torch.stack(weak).to(device, non_blocking=True), y.shape[-2:])
            z = resized(logits, y.shape[-2:])
            supervised, bce, dice = loss_parts(z, y)
            consistency = balanced_consistency(z.sigmoid(), q, y) if config["consistency_enabled"] else torch.zeros_like(supervised)
            loss = supervised + alpha * consistency
            require(bool(torch.isfinite(loss).all()), f"Nonfinite optimization loss at microbatch {step}")
            scaler.scale(loss.sum()/denominator).backward()
            total += torch.stack([part.detach().sum() for part in (loss, bce, dice, supervised, consistency)])
            seen += len(x)
            if step % accumulation == 0 or step == len(batches):
                attempted += 1
                previous = updates
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.student.parameters(), config["clip_grad_norm"])
                if not scaler.is_enabled():
                    require(bool(torch.isfinite(norm)), "Nonfinite gradient")
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if updates != previous:
                    require(updates == previous + 1, "EMA updated more than once per optimizer step")
                    if on_update and updates == 1:
                        on_update(step, seen, attempted, updates)
                    if progress and (updates == 1 or step % 100 == 0 or step == len(batches)):
                        progress(step, len(batches), seen, float((total[0]/seen).item()))
    finally:
        handle.remove()
    require(updates > 0 and attempted == math.ceil(len(batches)/accumulation), "Invalid optimizer-step count")
    values = ("loss", "bce", "dice", "supervised", "consistency")
    return dict(zip(values, (total/seen).tolist()), alpha=alpha, optimizer_attempts=attempted), updates
