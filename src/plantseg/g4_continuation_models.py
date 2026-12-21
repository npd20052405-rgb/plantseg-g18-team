"""Published continuation architectures and their native training objectives."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F


def mask2former_logits(class_logits, mask_logits):
    """Normalize background/lesion semantic scores; preserve no-object query exclusion."""
    if class_logits.shape[-1] != 3:
        raise ValueError("Mask2Former needs Background, Lesion and no-object query logits")
    weights = class_logits.float().softmax(-1)[...,:2]
    masks = mask_logits.float().sigmoid()
    semantic = torch.einsum("bqc,bqhw->bchw",weights,masks)
    probability = (semantic[:,1]/semantic.sum(1).clamp_min(1e-8)).clamp(1e-6,1-1e-6)
    return torch.logit(probability)[:,None]


def query_targets(target):
    classes,masks=[],[]
    for image in target:
        values=torch.unique(image).long()
        if not torch.isin(values,torch.tensor([0,1],device=values.device)).all():
            raise ValueError("Nonbinary query target")
        classes.append(values)
        masks.append(torch.stack([(image==value).float() for value in values]))
    return masks,classes


class Mask2FormerAdapter(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net=net

    def forward(self,pixel_values,target=None):
        kwargs={}
        if target is not None:
            masks,classes=query_targets(target)
            kwargs={"mask_labels":masks,"class_labels":classes}
        output=self.net(pixel_values=pixel_values,**kwargs)
        logits=mask2former_logits(output.class_queries_logits,output.masks_queries_logits)
        return SimpleNamespace(logits=logits,objective=output.loss if target is not None else None)


def structure_loss(logits,mask):
    """Published SAM2-UNet structure loss, with reduction keyword corrected for PyTorch."""
    weight=1+5*torch.abs(F.avg_pool2d(mask,31,1,15)-mask)
    bce=F.binary_cross_entropy_with_logits(logits.float(),mask.float(),reduction="none")
    bce=(weight*bce).sum((2,3))/weight.sum((2,3))
    probability=logits.float().sigmoid()
    intersection=(probability*mask*weight).sum((2,3))
    union=((probability+mask)*weight).sum((2,3))
    return (bce+1-(intersection+1)/(union-intersection+1)).mean()


class SAM2UNetAdapter(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net=net

    def forward(self,pixel_values,target=None):
        outputs=self.net(pixel_values)
        if len(outputs)!=3 or any(output.shape[1]!=1 for output in outputs):
            raise ValueError("Expected SAM2-UNet head and two auxiliary outputs")
        objective=None
        if target is not None:
            mask=target[:,None].float()
            objective=sum(structure_loss(output,mask) for output in outputs)
        return SimpleNamespace(logits=outputs[0],objective=objective)


def build(config,root):
    if config["architecture"]=="mask2former_swin_tiny":
        from transformers import Mask2FormerForUniversalSegmentation
        net,info=Mask2FormerForUniversalSegmentation.from_pretrained(
            root/config["weights_dir"],local_files_only=True,num_labels=2,
            id2label={0:"background",1:"lesion"},label2id={"background":0,"lesion":1},
            ignore_mismatched_sizes=True,output_loading_info=True)
        allowed={"class_predictor.weight","class_predictor.bias","criterion.empty_weight"}
        mismatched={row[0] for row in info["mismatched_keys"]}
        if (not mismatched or not mismatched<=allowed or info["missing_keys"]
                or info["unexpected_keys"] or info["error_msgs"]
                or net.config.backbone_config.embed_dim!=96
                or net.config.backbone_config.depths!=[2,2,6,2]
                or net.class_predictor.out_features!=3 or net.config.num_queries!=100):
            raise ValueError(f"Unexpected pretrained Mask2Former load: {info}")
        return Mask2FormerAdapter(net)
    if config["architecture"]=="sam2_unet_hiera_large":
        folder=root/config["source_directory"]
        sys.path.insert(0,str(folder))
        official=importlib.import_module("SAM2UNet")
        net=official.SAM2UNet(str(root/config["weights"]))
        if len(net.encoder.blocks)!=48 or not hasattr(net.encoder.blocks[0],"prompt_learn"):
            raise ValueError("Expected published Hiera-L encoder with adapters")
        trainable_encoder=[name for name,p in net.encoder.named_parameters() if p.requires_grad]
        if not trainable_encoder or any("prompt_learn" not in name for name in trainable_encoder):
            raise ValueError("SAM2-UNet must train published adapters with frozen Hiera parameters")
        return SAM2UNetAdapter(net)
    raise ValueError(f"Unqualified architecture: {config['architecture']}")
