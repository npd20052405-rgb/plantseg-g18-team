"""Train-only MedSAM uncertainty cache for the published UGA-UNet objective."""

import ast
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from .clean_v1 import load_pair
from .g4_data import RAW_SHA, transform_pair
from .g7_crps import member_guard, require
from .g17_protocol import G4, immutable_json

PROMPTS = dict(n_prompts=12,jitter=5,min_area=20,strategy="centroid",seed=42)


def train_only(row):
    member_guard(row)
    require(row["split"]=="train","MedSAM cache accepts Train exclusively")


def transform(rgb, mask, uncertainty, size, horizontal, vertical, angle, brightness, contrast):
    x,y = transform_pair(rgb,mask,size,horizontal,vertical,angle,brightness,contrast)
    u = Image.fromarray(uncertainty).resize((size,size),Image.Resampling.BILINEAR)
    if horizontal:
        u = ImageOps.mirror(u)
    if vertical:
        u = ImageOps.flip(u)
    if angle:
        u = u.rotate(angle,Image.Resampling.BILINEAR,fillcolor=0)
    return x,y,torch.from_numpy(np.asarray(u).copy()).float().div_(255)


class AnchorTrain(torch.utils.data.Dataset):
    def __init__(self, archive, records, size, cache):
        for row in records:
            train_only(row)
        self.path,self.records,self.size,self.cache = archive,records,size,cache
        self.training,self.raw = True,None

    def __len__(self):
        return len(self.records)

    def close(self):
        if self.raw is not None:
            self.raw.close()
            self.raw = None

    def __getitem__(self, i):
        if self.raw is None:
            self.raw = ZipFile(self.path)
        row = self.records[i]
        rgb,mask = load_pair(self.raw,row)
        u,_ = read_map(self.cache / member_name(row["key"]),row["key"])
        a,b,c,d,e,f = torch.rand(6).tolist()
        x,y,u = transform(rgb,mask,u,self.size,a<.5,b<.15,(d-.5)*16 if c<.35 else 0.,.9+.2*e,.9+.2*f)
        return x,y,u,row["key"]


def member_name(key):
    return sha256(key.encode("utf8")).hexdigest()+".npz"


def read_map(path,key):
    with np.load(path,allow_pickle=False) as data:
        u = data["map"]
        proof = json.loads(str(data["proof"]))
    require(proof["key"]==key and u.shape==(512,512) and u.dtype==np.uint8 and
            sha256(u.tobytes()).hexdigest()==proof["map_sha256"],f"Invalid uncertainty cache: {key}")
    return u,proof


def teacher(vendor,weights):
    generator = vendor/"scripts/generate_uncertainty.py"
    return generator_class(generator)(model_name=str(weights),device="cuda",**PROMPTS)


def generator_class(generator):
    # The pinned repository omits the dataset package imported by its CLI.
    # Load the author class verbatim, using the audited PlantSeg loader instead.
    source = ast.parse(generator.read_text(encoding="utf-8"))
    implementation, = [node for node in source.body
                       if isinstance(node,ast.ClassDef) and node.name=="MedSAMUncertainty"]
    namespace = dict(torch=torch,np=np,cv2=cv2)
    exec(compile(ast.Module(body=[implementation],type_ignores=[]),str(generator),"exec"),namespace)
    return namespace["MedSAMUncertainty"]


@torch.inference_mode()
def embedded_map(model,image,mask):
    """Same point perturbations and postprocessing, sharing the frozen image embedding."""
    points = model.prompts(mask)
    if not points:
        return np.zeros(mask.shape,dtype=np.float32)
    inputs = model.processor(image,return_tensors="pt").to(model.device)
    embedding = model.model.get_image_embeddings(inputs["pixel_values"])
    h,w = mask.shape
    predictions = []
    for _ in range(model.n_prompts):
        perturbed = [[int(np.clip(x+model.rng.integers(-5,6),0,w-1)),
                      int(np.clip(y+model.rng.integers(-5,6),0,h-1))] for x,y in points]
        prompt = model.processor(image,input_points=[perturbed],input_labels=[[1]*len(points)],
                                 return_tensors="pt").to(model.device)
        pred = model.model(image_embeddings=embedding,input_points=prompt["input_points"],
                           input_labels=prompt["input_labels"]).pred_masks
        predictions.append(model.processor.image_processor.post_process_masks(
            pred.cpu(),prompt["original_sizes"].cpu(),prompt["reshaped_input_sizes"].cpu())[0][0][0].numpy())
    variance = cv2.GaussianBlur(np.var(np.stack(predictions),axis=0),(3,3),0)
    return (variance/(float(variance.max())+1e-6)).astype(np.float32)


def build(records,archive,weights,vendor,cache,progress):
    require(len(records)==len({r["key"] for r in records})==4442,"Expected exactly 4,442 Train IDs")
    for row in records:
        train_only(row)
    provenance = json.loads((weights/"provenance.json").read_text(encoding="utf-8-sig"))
    require(G4.digest(weights/"pytorch_model.bin")==provenance["weight_sha256"],"MedSAM weight hash mismatch")
    cache.mkdir(exist_ok=True)
    immutable_json(cache/"identity.json", dict(archive=RAW_SHA,benchmark=G4.EXPECTED_SHA,
                   ids=[r["key"] for r in records],teacher=provenance,prompts=PROMPTS,gaussian=[3,3],
                   implementation=G4.digest(Path(__file__)),test_locked=True))
    model = None
    proofs, rng_state = [], None
    mode_path = cache/"teacher_mode.json"
    mode = G4.saved_json(mode_path,{})
    with ZipFile(archive) as raw:
        for idx,row in enumerate(records,1):
            key = row["key"]
            path = cache/member_name(key)
            if path.exists():
                _,proof = read_map(path,key)
                rng_state = proof["rng_after"]
                if model is not None:
                    model.rng.bit_generator.state = rng_state
            else:
                rgb,mask = load_pair(raw,row)
                contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                small = sum(cv2.contourArea(c)<=PROMPTS["min_area"] for c in contours)
                if model is None:
                    model = teacher(vendor,weights)
                    if rng_state is not None:
                        model.rng.bit_generator.state = rng_state
                if not mode and model.prompts(mask):
                    before = model.rng.bit_generator.state
                    try:
                        fast = embedded_map(model,rgb,mask)
                    except (TypeError,ValueError,RuntimeError,AttributeError):
                        fast = None
                    model.rng.bit_generator.state = before
                    original = model.uncertainty_map(rgb,mask)
                    mode = dict(mode="embedding_reuse" if fast is not None and np.allclose(fast,original,atol=1e-6)
                                else "official_reference", parity_atol=1e-6)
                    immutable_json(mode_path,mode)
                    u = original
                else:
                    infer = embedded_map if mode.get("mode")=="embedding_reuse" else lambda m,x,y:m.uncertainty_map(x,y)
                    u = infer(model,rgb,mask)
                require(np.isfinite(u).all() and u.min()>=0 and u.max()<=1,"Invalid MedSAM uncertainty")
                quantized = (u*255).astype(np.uint8)
                mapped = np.asarray(Image.fromarray(quantized).resize((512,512),Image.Resampling.BILINEAR))
                rng_state = model.rng.bit_generator.state
                proof = dict(key=key,map_sha256=sha256(mapped.tobytes()).hexdigest(),
                             zero=not bool(mapped.any()),small_excluded=small,contours=len(contours),
                             unprompted=not bool(model.prompts(mask)),rng_after=rng_state)
                def write(tmp):
                    with tmp.open("wb") as stream:
                        np.savez_compressed(stream,map=mapped,proof=json.dumps(proof))
                G4.atomic(path,write)
            proofs.append(proof)
            if idx==1 or idx%50==0 or idx==len(records):
                progress(idx,len(records))
    n = len(proofs)
    require(len(list(cache.glob("*.npz")))==n,"Cache has unmatched IDs")
    audit = dict(images=n,zero_maps=sum(x["zero"] for x in proofs),unprompted_images=sum(x["unprompted"] for x in proofs),
                 images_with_small_excluded=sum(x["small_excluded"]>0 for x in proofs),
                 contours=sum(x["contours"] for x in proofs),small_contours_excluded=sum(x["small_excluded"] for x in proofs),
                 per_image_map_sha256={x["key"]:x["map_sha256"] for x in proofs},test_locked=True)
    audit["zero_map_fraction"] = audit["zero_maps"]/n
    audit["small_contour_fraction"] = audit["small_contours_excluded"]/max(1,audit["contours"])
    immutable_json(cache/"audit.json",audit)
    return audit
