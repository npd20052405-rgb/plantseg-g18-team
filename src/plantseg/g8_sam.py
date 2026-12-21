"""Full effective-batch decoder SAM with AMP and exception-safe restoration."""
from contextlib import contextmanager
from itertools import islice

import torch

from .g4_metrics import loss_parts
from .g4_train import resized


class SuccessfulUpdateSchedule:
    """Preserve the original epoch staircase, indexed by successful updates."""
    def __init__(self, scheduler):
        self.scheduler = scheduler

    def step(self):
        pass  # G4 calls this at epoch end; S1 advances at the AdamW post-step hook.

    def successful_step(self):
        self.scheduler.step()

    def state_dict(self):
        return self.scheduler.state_dict()

    def load_state_dict(self,state):
        self.scheduler.load_state_dict(state)


@contextmanager
def perturbed(decoder, scale, rho):
    active = [p for p in decoder if p.grad is not None]
    if not active:
        raise RuntimeError("SAM decoder has no gradients")
    with torch.no_grad():
        saved = [p.detach().clone() for p in active]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()/scale) for p in active]))
    try:
        with torch.no_grad():
            for p in active:
                p.add_((p.grad.float()/scale)*(rho/norm.clamp_min(1e-12)))
        yield
    finally:
        with torch.no_grad():
            for p,original in zip(active,saved,strict=True):
                p.copy_(original)


def sam_batch(model, optimizer, scaler, group, rho, clip):
    student = model.student
    device = next(student.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    samples = sum(len(x) for x,_,_,_ in group)
    cuda_devices = [device] if device.type=="cuda" else []
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if cuda_devices else None
    bn = [buf for name,buf in student.named_buffers()
          if name.endswith(("running_mean","running_var","num_batches_tracked"))]

    def backward():
        totals = torch.zeros(3,device=device)
        for x,y,_,_ in group:
            x,y = x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            with torch.autocast(device.type,dtype=torch.float16,enabled=scaler.is_enabled()):
                logits = student(pixel_values=x).logits
            parts = loss_parts(resized(logits,y.shape[-2:]),y)
            if not bool(torch.isfinite(parts[0]).all()):
                raise FloatingPointError("Nonfinite S1 forward loss")
            scaler.scale(parts[0].sum()/samples).backward()
            totals += torch.stack([p.detach().sum() for p in parts])
        return totals

    try:
        totals = backward()
        grads = [p.grad for p in student.parameters() if p.grad is not None]
        # The infinity norm detects scaled overflow without extra full-sized masks.
        finite = torch.stack([torch.linalg.vector_norm(g.detach(),ord=float("inf")) for g in grads]).isfinite().all()
        if not bool(finite):
            if not scaler.is_enabled():
                raise FloatingPointError("S1 first pass has invalid gradients without AMP")
            scaler.unscale_(optimizer)
            scaler.update()
            return totals
        buffers = [b.detach().clone() for b in bn]
        try:
            with perturbed(student.decode_head.parameters(),scaler.get_scale(),rho), torch.random.fork_rng(cuda_devices):
                torch.set_rng_state(cpu_rng)
                if cuda_devices:
                    torch.cuda.set_rng_state(gpu_rng,device)
                optimizer.zero_grad(set_to_none=True)
                backward()
        finally:
            with torch.no_grad():
                for b,original in zip(bn,buffers,strict=True):
                    b.copy_(original)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(student.parameters(),clip,error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        return totals
    finally:
        optimizer.zero_grad(set_to_none=True)


def optimize(model, optimizer, scaler, batches, config, progress, on_update, scheduler):
    model.student.train()
    model.ema.eval()
    batches.dataset.epoch_seed = batches.generator.initial_seed()
    sums = torch.zeros(3,device=next(model.parameters()).device)
    seen = updates = attempted = step = 0
    decay = config["pilot"]["ema_decay"]

    def success(*_):
        nonlocal updates
        model.update_ema(decay)
        scheduler.successful_step()
        updates += 1

    handle = optimizer.register_step_post_hook(success)
    try:
        iterator = iter(batches)
        while group := list(islice(iterator,config["accumulation"])):
            attempted += 1
            step += len(group)
            seen += sum(len(x) for x,_,_,_ in group)
            previous = updates
            sums += sam_batch(model,optimizer,scaler,group,config["rho"],config["clip_grad_norm"])
            if updates!=previous and updates==1:
                on_update(step,seen,attempted,updates)
            if progress and (attempted==1 or step%100==0 or step==len(batches)):
                progress(step,len(batches),seen,float(sums[0]/seen))
    finally:
        handle.remove()
    result = dict(zip(("loss","bce","dice"),(sums/seen).tolist()))
    return {**result,"optimizer_attempts":attempted},updates
