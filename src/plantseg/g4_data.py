"""Read the locked benchmark and apply synchronized JPEG/PNG transforms."""
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset

from .clean_v1 import digest, load_pair, rows

EXPECTED_SHA = "0b33c7976d5837bd4a73366ce4f5abb86383c1deb97971e61642c5c90c188a72"
RAW_SHA = "cbdfb273eb26fea93fda52bbfe4766cc31881feb3a1202b13e4d85e8a4c0bcfa"
QC = Path("reports/g2_audit/exhaustive_retrieval/official_test_severe_mask_flags.csv")
MEAN = torch.tensor([.485,.456,.406]).view(3,1,1)
STD = torch.tensor([.229,.224,.225]).view(3,1,1)


def benchmark(root, check_raw=True):
    lock = json.loads((root/"configs/benchmark.json").read_text(encoding="utf8"))
    manifest = root/lock["manifest"]
    if lock["manifest_sha256"] != EXPECTED_SHA or digest(manifest) != EXPECTED_SHA:
        raise ValueError(f"Manifest SHA-256 mismatch: {manifest}")
    data = rows(manifest)
    if (lock["counts"] != {"train":4442,"val":749,"test":1533}
            or len({r["key"] for r in data}) != len(data)
            or Counter(r["split"] for r in data) != lock["counts"]):
        raise ValueError("Locked split inventory differs")
    zip_path = root/lock["raw_archive"]
    if check_raw and digest(zip_path) != RAW_SHA:
        raise ValueError(f"Raw ZIP SHA-256 mismatch: {zip_path}")
    test = {r["key"] for r in data if r["split"] == "test"}
    if digest(root/QC) != "bd9cfea209e676d9bfcb59f5e9a6034ef62e05d663bc286f20a71cac761977f4":
        raise ValueError("Locked Test QC list checksum mismatch")
    flagged = [r["key"] for r in rows(root/QC)]
    if len(flagged) != 24 or len(set(flagged)) != 24 or not set(flagged) <= test:
        raise ValueError("Invalid locked Test QC strata")
    return data, zip_path, set(flagged)


def transform_pair(rgb, mask, size, horizontal=False, vertical=False, angle=0., brightness=1., contrast=1.):
    x = Image.fromarray(rgb).resize((size,size), Image.Resampling.BILINEAR)
    y = Image.fromarray(mask.astype(np.uint8)).resize((size,size), Image.Resampling.NEAREST)
    if horizontal:
        x, y = ImageOps.mirror(x), ImageOps.mirror(y)
    if vertical:
        x, y = ImageOps.flip(x), ImageOps.flip(y)
    if angle:
        x = x.rotate(angle, Image.Resampling.BILINEAR, fillcolor=(124,116,104))
        y = y.rotate(angle, Image.Resampling.NEAREST, fillcolor=0)
    if brightness != 1.:
        x = ImageEnhance.Brightness(x).enhance(brightness)
    if contrast != 1.:
        x = ImageEnhance.Contrast(x).enhance(contrast)
    pixels = torch.from_numpy(np.array(x)).permute(2,0,1).float().div_(255)
    return (pixels-MEAN)/STD, torch.from_numpy(np.array(y))


class PlantDataset(Dataset):
    def __init__(self, archive, records, size, training=False):
        if training and any(r["split"] != "train" for r in records):
            raise ValueError("Only Train can use the optimization loader")
        self.path, self.records, self.size, self.training = archive, records, size, training
        self.zip = None

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        return {**vars(self), "zip":None}

    def close(self):
        if self.zip is not None:
            self.zip.close()
            self.zip = None

    def __getitem__(self, i):
        if self.zip is None:
            self.zip = ZipFile(self.path)
        row = self.records[i]
        rgb,mask = load_pair(self.zip,row)
        args = {}
        if self.training:
            a,b,c,d,e,f = torch.rand(6).tolist()
            args = dict(horizontal=a<.5, vertical=b<.15, angle=(d-.5)*16 if c<.35 else 0.,
                        brightness=.9+.2*e, contrast=.9+.2*f)
        x,y = transform_pair(rgb,mask,self.size,**args)
        return x,y,None if self.training else mask,row["key"]


def collate(items):
    xs, ys, natives, keys = zip(*items)
    return torch.stack(xs), torch.stack(ys), natives, keys


def loader(dataset, batch, seed):
    return DataLoader(dataset,batch_size=batch,shuffle=dataset.training,collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed),pin_memory=True,num_workers=0)
