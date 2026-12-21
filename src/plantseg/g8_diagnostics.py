"""Mechanism checks collected inside existing evaluation passes."""
import numpy as np
import torch
from torch.nn import functional as F

from .g4_train import resized
from .g7_boundary_stats import boundary

TERMS = ("L","R","G","min_LR","min_LG","min_RG","max_LR","max_LG","max_RG")


class Observer:
    def __init__(self, detailed=False):
        self.detailed = detailed
        self.samples = []
        self.errors = []

    def wrap(self, model, batches):
        def capture(_, args, result):
            self.output = result
        hook = model.register_forward_hook(capture)
        try:
            for batch in batches:
                yield batch
                self.add(*batch[1:])
                del self.output
        finally:
            hook.remove()

    def add(self, target, native, keys):
        output = self.output
        if hasattr(output, "branch_logits"):
            branch = F.interpolate(output.branch_logits.float(),target.shape[-2:],mode="bilinear",align_corners=False)
            p = branch.sigmoid().flatten(2)
            pred = p>=.5
            truth = target.cuda(non_blocking=True).bool().flatten(1)[:,None,:]
            wrong = pred!=truth
            intersection = (pred&truth).sum(2).float()
            union = (pred|truth).sum(2)
            size = (pred.sum(2)+truth.sum(2)).float()
            dice = torch.where(size>0,2*intersection/size,1)
            iou = torch.where(union>0,intersection/union,1)
            pairs = torch.stack([(pred[:,i]!=pred[:,j]).float().mean(1) for i,j in ((0,1),(0,2),(1,2))],1)
            all_wrong = wrong.all(1)
            missed = torch.stack([(all_wrong & truth[:,0]).float().mean(1),
                                  (all_wrong & ~truth[:,0]).float().mean(1)],1)
            wrong_count = wrong.sum(2)
            rescuable = torch.where(wrong_count>0,(wrong & ~all_wrong[:,None,:]).sum(2)/wrong_count,0)
            bins = torch.stack([torch.stack([(p[:,i].mul(10).long().clamp_max(9)==b).float().mean(1)
                                              for b in range(10)],1) for i in range(3)],1)
            base = torch.cat((dice,iou,p.mean(2),pairs,missed,rescuable,bins.flatten(1)),1)
            weights = output.weights
            wstats = None
            if weights is not None:
                w = weights.expand(len(keys),-1,-1,-1).flatten(2)
                interactions = (torch.zeros_like(w[:,3:6]) if output.fusion_mode=="adaptive_average"
                                else w[:,3:6]-w[:,6:9])
                entropy = -(w*w.clamp_min(1e-30).log()).sum(1).mean(1)/np.log(9)
                m = w[:,3:6]+w[:,6:9]
                shapley = w[:,:3]+.5*torch.stack((m[:,0]+m[:,1],m[:,0]+m[:,2],m[:,1]+m[:,2]),1)
                saturation = (w.max(1).values>.9).float().mean(1)
                hist = torch.stack([torch.stack([(w[:,i].mul(10).long().clamp_max(9)==b).float().mean(1)
                                                for b in range(10)],1) for i in range(9)],1)
                wstats = torch.cat((w.mean(2),w.std(2,correction=0),interactions.mean(2),
                                    interactions.abs().mean(2),shapley.mean(2),
                                    entropy[:,None],saturation[:,None],hist.flatten(1)),1)
            for i,key in enumerate(keys):
                self.samples.append((key,base[i].cpu().numpy(),None if wstats is None else wstats[i].cpu().numpy()))
        if self.detailed:
            grid = resized(output.logits,target.shape[-2:])
            y = target.cuda(non_blocking=True)
            nll = F.binary_cross_entropy_with_logits(grid,y.float(),reduction="none").cpu().numpy()
            probability = grid.sigmoid().cpu().numpy()
            for key, loss, p, truth in zip(keys,nll,probability,target.numpy(),strict=True):
                truth = truth.astype(bool)
                pred = p>=.5
                far = ~boundary(truth,2)
                row = {"key":key}
                for label,error,confidence in (("fp",pred&~truth,p),("fn",~pred&truth,1-p)):
                    high = error & (confidence>=.9)
                    row.update({label:int(error.sum()),label+"_high":int(high.sum()),label+"_far":int((error&far).sum()),
                                label+"_high_far":int((high&far).sum()),label+"_bce":float(loss[error].sum()/loss.size),
                                label+"_far_bce":float(loss[error&far].sum()/loss.size)})
                self.errors.append(row)

    def summary(self):
        if not self.samples:
            return {}
        v = np.stack([r[1] for r in self.samples]).mean(0)
        result = dict(images=len(self.samples),scale="512, macro image; error fractions per image",
                      branch_dice=v[:3].tolist(),branch_iou=v[3:6].tolist(),branch_mean_p=v[6:9].tolist(),
                      disagreement_LR_LG_RG=v[9:12].tolist(),all_wrong_fn_fp=v[12:14].tolist(),
                      other_branch_correct_given_branch_wrong=v[14:17].tolist(),
                      branch_probability_histogram=v[17:].reshape(3,10).tolist())
        if self.samples[0][2] is not None:
            w = np.stack([r[2] for r in self.samples])
            mean = w.mean(0)
            result.update(weight_labels=TERMS,mean_weights=mean[:9].tolist(),within_image_weight_std=mean[9:18].tolist(),
                          across_image_mean_weight_std=w[:,:9].std(0).tolist(),
                          signed_interaction_LR_LG_RG=mean[18:21].tolist(),
                          absolute_interaction_LR_LG_RG=mean[21:24].tolist(),shapley=mean[24:27].tolist(),
                          normalized_entropy=float(mean[27]),dominant_weight_fraction=float(mean[28]),
                          weight_histogram=mean[29:].reshape(9,10).tolist())
        return result
