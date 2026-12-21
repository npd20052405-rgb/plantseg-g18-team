"""Matched ResNet34 U-Net local experts and deterministic image geometry."""
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34

from .clean_v1 import load_pair
from .g4_data import MEAN, STD, PlantDataset
from .g4_metrics import loss_parts
from .g7_crps import member_guard

SIZE, CANVAS, SEED = 512, 896, 42
ORIGINS = ((0,0),(384,0),(0,384),(384,384))


def bilinear(x, size):
    return F.interpolate(x,size=size,mode="bilinear",align_corners=False)


def decoder(in_channels,out_channels):
    return nn.Sequential(nn.Conv2d(in_channels,out_channels,3,padding=1),nn.GroupNorm(8,out_channels),nn.ReLU(),
                         nn.Conv2d(out_channels,out_channels,3,padding=1),nn.GroupNorm(8,out_channels),nn.ReLU())


class LocalExpert(nn.Module):
    def __init__(self,weights=None):
        super().__init__()
        backbone = resnet34(weights=None)
        if weights is not None:
            backbone.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
        self.stem = nn.Sequential(backbone.conv1,backbone.bn1,backbone.relu)
        self.layers = nn.ModuleList([backbone.layer1,backbone.layer2,backbone.layer3,backbone.layer4])
        self.pool = backbone.maxpool
        self.decoder = nn.ModuleList([decoder(512+256,256),decoder(256+128,128),decoder(128+64,64),decoder(64+64,32)])
        self.head = nn.Conv2d(32,1,1)
        self.sample_weight = None
        self.tile_eval = False
        self.train()

    def train(self,mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module,nn.BatchNorm2d):
                module.eval()
        return self

    def image(self,x):
        features = [self.stem(x)]
        out = self.pool(features[0])
        for layer in self.layers:
            out = layer(out)
            features.append(out)
        for block,skip in zip(self.decoder,reversed(features[:-1]),strict=True):
            out = block(torch.cat((bilinear(out,skip.shape[-2:]),skip),dim=1))
        return self.head(bilinear(out,x.shape[-2:]))

    def forward(self,pixel_values,target=None):
        if pixel_values.ndim==5:
            # One tile at a time bounds evaluation VRAM regardless of train batch.
            result = [stitch([self.image(t[None]).float() for t in x]) for x in pixel_values]
            logits = bilinear(torch.cat(result), (SIZE,SIZE))
        else:
            logits = self.image(pixel_values)
        objective = None
        if target is not None:
            objective = training_loss(logits[:,0],target,self.sample_weight).mean()
        return SimpleNamespace(logits=logits,objective=objective)


def training_loss(logits,mask,weights=None):
    common,bce,dice = loss_parts(logits,mask)
    if weights is None:
        return common
    pixel = F.binary_cross_entropy_with_logits(logits.float(),mask.float(),reduction="none")
    return (pixel*weights).flatten(1).sum(1)/weights.flatten(1).sum(1)+dice


def stitch(tiles):
    if len(tiles)!=4 or any(tile.shape[-2:]!=(SIZE,SIZE) for tile in tiles):
        raise ValueError("Unexpected tile layout")
    win = torch.hann_window(SIZE,periodic=False,device=tiles[0].device,dtype=torch.float32)
    weight = torch.outer(win,win).clamp_min(.05)
    out = torch.zeros((*tiles[0].shape[:-2],CANVAS,CANVAS),device=tiles[0].device,dtype=torch.float32)
    denominator = torch.zeros_like(out)
    for tile,(x,y) in zip(tiles,ORIGINS,strict=True):
        view = (...,slice(y,y+SIZE),slice(x,x+SIZE))
        out[view] += tile*weight
        denominator[view] += weight
    return out/denominator


def weights_from_mask(mask):
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    values = np.ones(len(stats),dtype=np.float32)
    values[1:] = np.clip(np.sqrt(.01*mask.size/stats[1:,cv2.CC_STAT_AREA]),1,4)
    return values[labels]


def rgb_array(rgb,side):
    return np.asarray(Image.fromarray(rgb).resize((side,side),Image.Resampling.BILINEAR))


def mask_array(mask,side):
    return np.asarray(Image.fromarray(mask).resize((side,side),Image.Resampling.NEAREST))


def normalize(rgb):
    return (torch.from_numpy(np.array(rgb)).permute(2,0,1).float()/255- MEAN)/STD


def tiles_from_rgb(rgb):
    canvas = rgb_array(rgb,CANVAS)
    return torch.stack([normalize(canvas[y:y+SIZE,x:x+SIZE]) for x,y in ORIGINS])


def sample_view(key,epoch,variant):
    seed = int.from_bytes(sha256(f"{SEED}:{epoch}:{key}".encode()).digest()[:8],"little")
    rng = np.random.default_rng(seed)
    tiled = rng.random()<.5
    tile = int(rng.integers(0,4))
    augment = (rng.random()<.5,rng.random()<.5,int(rng.integers(0,4)))
    return (tile if tiled and variant!="L0" else None),augment


def augment(x,factors):
    flip_x,flip_y,rotate = factors
    if flip_x:
        x = np.flip(x,1)
    if flip_y:
        x = np.flip(x,0)
    return np.rot90(x,rotate)


class LocalDataset(PlantDataset):
    def __init__(self,archive,records,variant,training=False,tiled=None):
        for row in records:
            member_guard(row)
        super().__init__(archive,records,SIZE,training)
        self.variant,self.epoch = variant,1
        self.tiled = variant!="L0" if tiled is None else tiled

    def __getitem__(self,i):
        if self.zip is None:
            self.zip = ZipFile(self.path)
        row = self.records[i]
        rgb,mask = load_pair(self.zip,row)
        if not self.training:
            return (tiles_from_rgb(rgb) if self.tiled else normalize(rgb_array(rgb,SIZE)),
                    torch.from_numpy(mask_array(mask,SIZE).copy()),mask,row["key"])
        tile,transforms = sample_view(row["key"],self.epoch,self.variant)
        side = SIZE if tile is None else CANVAS
        x,y = rgb_array(rgb,side),mask_array(mask,side)
        w = mask_array(weights_from_mask(mask),side) if self.variant=="L2" else None
        if tile is not None:
            tx,ty = ORIGINS[tile]
            crop = np.s_[ty:ty+SIZE,tx:tx+SIZE]
            x,y = x[crop],y[crop]
            if w is not None:
                w = w[crop]
        return (normalize(augment(x,transforms)),torch.from_numpy(augment(y,transforms).copy()),
                None if w is None else torch.from_numpy(augment(w,transforms).copy()),row["key"])
