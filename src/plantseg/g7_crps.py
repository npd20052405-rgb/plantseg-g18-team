"""G7.1 K3 only: reuse locked G4 V3 training and checkpoint selection."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path, PurePosixPath
from threading import Event, Thread
import time
import traceback
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

from . import crps, g4_train, g4v3 as v3, g4_continuation as gpu
from .clean_v1 import digest, rows, output_csv
from .g4_data import RAW_SHA, loader
from .g4_metrics import aggregate, counts, loss_parts, scores

ROOT = v3.ROOT
RUN = ROOT/'runs/g7_1_crps'
REPORT = ROOT/'reports/g7_1_crps'
K3 = RUN/'K3'
BASE_PATH = ROOT/'runs/g4_baseline_v3/B04'
BASE_CONFIG = ROOT/'configs/g4_baseline_v3.json'
SPEC = ROOT/'configs/g7_1_crps.json'
BASE_IDENTITY = v3.identity
BASE_SETUP = v3.setup


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def member_guard(row):
    split = row['split']
    require(split in ('train','val') and row['key'].startswith(split+'/'),'TEST_LOCKED: invalid ID or split')
    for field,folder in [('image','images'),('mask','annotations')]:
        name = row[field]
        parts = PurePosixPath(name).parts
        require('\\' not in name and len(parts)==4 and parts[:3]==('plantseg',folder,split)
                and '..' not in parts and PurePosixPath(parts[3]).stem==row['key'].split('/',1)[1],
                f'TEST_LOCKED: invalid {field} member for {row["key"]}')


def inventory(check_archive=True):
    spec = read(ROOT/'configs/benchmark.json')
    manifest = ROOT/spec['manifest']
    require(digest(manifest)==spec['manifest_sha256']==v3.EXPECTED_SHA,'Locked manifest changed')
    entries = rows(manifest)
    require(Counter(r['split'] for r in entries)=={'train':4442,'val':749,'test':1533}
            and len({r['key'] for r in entries})==len(entries),'Manifest inventory changed')
    dev = [r for r in entries if r['split'] in ('train','val')]
    for r in dev:
        member_guard(r)
    archive = ROOT/spec['raw_archive']
    if check_archive:
        require(digest(archive)==RAW_SHA,'Raw archive SHA-256 changed')
    return dev, archive


def configuration():
    base = read(BASE_PATH/'config.json')
    spec = read(BASE_CONFIG)
    expected = {**spec['common'],**spec['models']['B04'],'id':'B04',
                'config_sha256':digest(BASE_CONFIG),'benchmark_sha256':v3.EXPECTED_SHA}
    require(base==expected,'Stored B04 config does not match G4 V3')
    p = read(SPEC)
    require(p=={'baseline':'B04','pilot':'K3','lambda':.1,'eta':.25,'margin':.5,
                'max_components':16,'max_pixels':32,'progress_interval_seconds':3600},'K3 protocol changed')
    return base,{**base,'id':'K3','name':'SegFormer-B2 + Full CRPS','crps':p,
                 'optimization_loss':'BCEWithLogits + Soft Dice + 0.1 CRPS',
                 'crps_config_sha256':digest(SPEC)}


def pilot_identity(base, config):
    source = BASE_IDENTITY(base)
    g4_smoke = read(ROOT/'reports/g4v3/B04.json')['identity']
    require(source==g4_smoke,'Executable G4 environment/provenance differs from B04')
    monitor = ROOT/'runs/g4_baseline_v3/train_monitor_ids.csv'
    require(digest(monitor)=='353a7059569c8cc106b7451e750eb43929e0c46679f795a446665eef524ee69d'
            and len(rows(monitor))==512,'Frozen Train-Monitor changed')
    return {**source,'id':config['id'],'b04_init':source['weights'],
            'crps_config_sha256':config['crps_config_sha256'],
            'crps_code_sha256':digest(Path(crps.__file__)),
            'runner_sha256':digest(Path(__file__))}


def crps_optimize(model,opt,scaler,batches,config,progress=None):
    p = config['crps']
    rng = np.random.default_rng(batches.generator.initial_seed())
    def train_loss(logits,target):
        base,bce,dice = loss_parts(logits,target)
        packed = crps.pack_pairs(target.detach().cpu().numpy(),rng,p['max_components'],p['max_pixels'])
        extra = crps.auxiliary(logits,packed,p['eta'],p['margin'])
        return base+p['lambda']*extra,bce,dice
    def report(step,total,seen,loss):
        gpu.temperature_guard()
        if progress is not None:
            progress(step,total,seen,loss)
    # G4 optimizer, AMP, clipping, accumulation and sample normalization stay identical.
    with patch.object(g4_train,'loss_parts',train_loss):
        result,updates = g4_train.optimize(model,opt,scaler,batches,config,report)
    result['crps'] = (result['loss']-result['bce']-result['dice'])/p['lambda']
    return result,updates


def training_csv(path,records,fields=None):
    # The inherited writer normally receives a temporary filename from atomic().
    if records and 'optimization_loss' in records[0]:
        history=[{**r,'optimization_crps_derived':(r['optimization_loss']-r['optimization_bce']-r['optimization_dice'])/.1,
                  'iou_gap':abs(r['train_monitor_iou']-r['validation_iou'])} for r in records]
        output_csv(path,history,fields)
        v3.atomic(K3/'history.csv',lambda f:output_csv(f,history))
    else:
        output_csv(path,records,fields)


def spatial_counts(pred,truth,mask512):
    n, labels = cv2.connectedComponents(truth.astype(np.uint8),connectivity=8)
    sizes = np.bincount(labels.ravel(),minlength=n)[1:]
    hit = np.bincount(labels[pred],minlength=n)[1:]
    _, _, owner = crps.component_rings(mask512)
    footprint = Image.fromarray((owner>0).astype(np.uint8)).resize(
        (truth.shape[1],truth.shape[0]),Image.Resampling.NEAREST)
    bg = truth==0
    ring = (np.asarray(footprint)>0)&bg
    rest = bg&~ring
    return dict(components=n-1,missed=int((hit==0).sum()),below_half=int((2*hit<sizes).sum()),
                coverage_sum=float((hit/sizes).sum()),ring_bg=int(ring.sum()),ring_fp=int((pred&ring).sum()),
                outside_bg=int(rest.sum()),outside_fp=int((pred&rest).sum()))


@torch.inference_mode()
def final_evaluate(model,batches,config,boundaries=False,callback=None):
    model.eval()
    total = torch.zeros(3,device='cuda')
    result = []
    for x,target,native,keys in batches:
        with torch.autocast('cuda',dtype=torch.float16):
            logits = model(pixel_values=x.cuda(non_blocking=True)).logits
        parts = loss_parts(g4_train.resized(logits,target.shape[-2:]),target.cuda(non_blocking=True))
        require(torch.isfinite(parts[0]).all().item(),'Nonfinite evaluation loss')
        total += torch.stack([a.sum() for a in parts])
        for i,(truth,key) in enumerate(zip(native,keys)):
            require(key.startswith('val/'),'TEST_LOCKED: expected Validation')
            pred = (g4_train.resized(logits[i:i+1],truth.shape)[0].sigmoid()>=config['threshold']).cpu().numpy()
            result.append(dict(key=key,**counts(pred,truth,boundaries),**spatial_counts(pred,truth,target[i].numpy())))
    pixels = [{k:v for k,v in r.items() if k in ('tp','fp','fn','tn') or k.startswith(('bf1_','biou_'))} for r in result]
    measures = aggregate(pixels)
    measures.update(dict(zip(('loss','bce','dice_loss'),(total/len(result)).tolist())))
    if callback:
        callback(result)
    return measures


def extras(path, records, valid_keys):
    require(len(records)==749 and {r['key'] for r in records}==valid_keys,'Validation IDs do not match')
    report = {}
    for name,upper in [('all',1.01),('under5pct',.05),('under1pct',.01)]:
        rr = [r for r in records if (r['tp']+r['fn'])/sum(r[k] for k in ('tp','fp','fn','tn'))<upper]
        sums = {k:sum(r[k] for r in rr) for k in ('tp','fp','fn','tn','components','missed','below_half',
                  'coverage_sum','ring_bg','ring_fp','outside_bg','outside_fp')}
        require(sums['ring_fp']+sums['outside_fp']==sums['fp'],'FPR ring partition differs')
        ratio = lambda num,den: sums[num]/den if den else None
        report[name] = dict(images=len(rr),dice=float(np.mean([scores(r)['dice'] for r in rr])),
            iou=float(np.mean([scores(r)['iou'] for r in rr])),**sums,
            fnr=ratio('fn',sums['tp']+sums['fn']),fpr=ratio('fp',sums['tn']+sums['fp']),
            ring_fpr=ratio('ring_fp',sums['ring_bg']),outside_fpr=ratio('outside_fp',sums['outside_bg']),
            component_miss_rate=ratio('missed',sums['components']),
            component_coverage=ratio('coverage_sum',sums['components']))
    require([report[k]['images'] for k in ('all','under5pct','under1pct')]==[749,173,28],'Area groups changed')
    v3.save_json(path,report)
    return report


def finish(model,val,config,path,ident,state,attrs):
    best,eligible = v3.selected_epochs(state['history'])
    summary = dict(id='K3',best_unconstrained_epoch=best,best_eligible_epoch=eligible,
                   selection_status='ELIGIBLE_CHECKPOINT' if eligible else 'NO_ELIGIBLE_CHECKPOINT',
                   epochs=state['epoch'],stop_reason=state['stop_reason'],test_locked=True)
    if eligible:
        v3.heartbeat(path,'RUNNING','final_validation',epoch=eligible)
        capture = []
        def evaluate(net,batches,cfg,boundaries=False,callback=None):
            return final_evaluate(net,batches,cfg,boundaries,
                                  lambda r:(capture.extend(r),callback(r) if callback else None))
        with patch.object(v3,'evaluate',evaluate):
            primary = v3.finish_one(model,val,config,path,ident,state,attrs,
                'best_gap_constrained.pt','constrained',eligible)
        extras(path/'spatial_metrics.json',capture,{r['key'] for r in val.records})
        v3.save_json(path/'validation_summary.json',primary)
        summary['constrained_sha256'] = digest(path/'best_gap_constrained.pt')
    summary['best_val_sha256'] = digest(path/'best_val_dice.pt')
    v3.save_json(path/'checkpoint_comparison.json',summary)
    v3.heartbeat(path,'COMPLETED','validation_done',**summary)


def gpu_ready():
    for item in gpu.active_cuda_processes():
        cmd = item.get('command') or ['']
        exe = cmd[0].lower()
        require(exe.startswith('c:\\program files\\windowsapps\\openai.codex_')
                and Path(exe).name=='chatgpt.exe','Another CUDA process is active')
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=3*2**30,'CUDA or sufficient VRAM unavailable')
    gpu.temperature_guard()


def smoke(base,config,dev,archive,identity):
    v3.seed_all(42)
    torch.cuda.reset_peak_memory_stats()
    model,opt,scheduler,scaler = BASE_SETUP(base)
    classifier = model.decode_head.classifier.weight
    original = classifier.detach().clone()
    data = [r for r in dev if r['split']=='train'][:config['batch']*config['accumulation']]
    ds = v3.DevelopmentDataset(archive,data,config['size'],training=True)
    start=time.perf_counter()
    try:
        result,updates = crps_optimize(model,opt,scaler,loader(ds,config['batch'],42),config)
    finally:
        ds.close()
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    require(updates==1 and not torch.equal(original,classifier.detach()) and result['crps']>0
            and all(math.isfinite(v) for v in result.values()),'Smoke update or CRPS loss invalid')
    proof = dict(state='PASSED',identity=identity,gpu=torch.cuda.get_device_name(),training_images=len(data),
                optimizer_updates=updates,microbatches=len(data)//config['batch'],seconds=seconds,
                peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,loss=result,test_locked=True)
    v3.save_json(RUN/'smoke.json',proof)
    print(json.dumps(proof,ensure_ascii=False),flush=True)


def k0_analysis(base,dev,archive):
    val = [r for r in dev if r['split']=='val']
    expected = {r['key']:r for r in rows(BASE_PATH/'constrained_validation_metrics.csv')}
    ckpt = BASE_PATH/'best_gap_constrained.pt'
    source = BASE_PATH/'constrained_validation_summary.json'
    fingerprint = dict(checkpoint=digest(ckpt),metric_csv=digest(BASE_PATH/'constrained_validation_metrics.csv'),
        summary=digest(source),config=digest(BASE_PATH/'config.json'),runner=digest(Path(__file__)),
        geometry=digest(Path(crps.__file__)),manifest=v3.EXPECTED_SHA)
    cache = REPORT/'k0_provenance.json'
    if cache.exists() and read(cache)==fingerprint and (REPORT/'k0_spatial_metrics.json').exists():
        return
    artifact = torch.load(ckpt,map_location='cpu',weights_only=True,mmap=True)
    expected_id = {**BASE_IDENTITY(base),'monitor':digest(BASE_PATH.parent/'train_monitor_ids.csv')}
    require(artifact['identity']==expected_id and artifact['epoch']==3 and read(source)['best_epoch']==3,
            'K0 checkpoint or monitor mismatch')
    v3.seed_all(42)
    model,opt,scheduler,scaler = BASE_SETUP(base)
    del opt,scheduler,scaler
    model.load_state_dict(artifact['model'],strict=True)
    dataset = v3.DevelopmentDataset(archive,val,base['size'])
    records = []
    try:
        final_evaluate(model,loader(dataset,base['batch'],42),base,False,records.extend)
    finally:
        dataset.close()
    require(len(expected)==749 and all(all(r[k]==int(expected[r['key']][k]) for k in ('tp','fp','fn','tn'))
            for r in records),'K0 replay differs from original G4 confusion counts')
    extras(REPORT/'k0_spatial_metrics.json',records,{r['key'] for r in val})
    v3.atomic(REPORT/'k0_spatial_per_image.csv',lambda f:output_csv(f,records))
    v3.save_json(cache,fingerprint)


def export_report():
    comparison = read(K3/'checkpoint_comparison.json')
    columns = ('Model','Epoch','Total epochs','Dice','IoU','mIoU','Precision','Recall','BF1 2 px',
               'BF1 0.75%','BIoU 2%','Monitor loss','Val loss','Loss gap','Dice gap','IoU gap','Params','Peak MiB','Train min')
    def fmt(v):
        return f'{v:.5f}' if isinstance(v,float) else str(v)
    def line(items):
        return '| '+' | '.join(map(fmt,items))+' |'
    base = read(BASE_PATH/'constrained_validation_summary.json')
    candidate = read(K3/'validation_summary.json') if comparison['best_eligible_epoch'] else None
    selection = [('K0',base),('K3',candidate)]
    smoke_record = read(RUN/'smoke.json')
    tests = read(RUN/'unit_tests.json')
    report = ['# G7.1 — Pilot K3 Full CRPS','',
              f'PlantSeg Leakage-Safe Extended. Train 4.442, Train-Monitor 512, Validation 749. Test khóa. Manifest `{v3.EXPECTED_SHA}`.',
              f'K3: {comparison["selection_status"]}. K1/K2 hoãn. Mọi kết quả chính dùng GAP-CONSTRAINED.',
              f'Unit tests {tests["state"]} ({tests["tests"]} bài). Smoke {smoke_record["state"]}, '+
              f'{smoke_record["training_images"]} ảnh Train, {smoke_record["optimizer_updates"]} update, '+
              f'{smoke_record["peak_cuda_mib"]:.2f} MiB, {smoke_record["seconds"]:.2f} giây.',
              '',line(columns),line(['---']*len(columns))]
    for name,r in selection:
        if r is None:
            report.append(line([name,'NO_ELIGIBLE_CHECKPOINT',comparison['epochs'],*(['—']*(len(columns)-3))]))
            continue
        m,g = r['validation']['macro'],r['best_monitor']
        report.append(line([name,r['best_epoch'],r['epochs'],*[m[k] for k in (
            'dice','iou','miou','precision','recall','bf1_2px','bf1_0.75pct','boundary_iou_2pct')],
            g['train_monitor_loss'],g['validation_loss'],g['loss_gap'],g['f1_gap'],
            abs(g['train_monitor_iou']-g['validation_iou']),r['parameters'],r['peak_cuda_mib'],r['training_seconds']/60]))
    subs=('Model','Group','n','Dice','IoU','FP','FN','FPR','FNR','Ring FPR','Outside FPR','Components','Missed','<50%','Mean coverage')
    report.extend(['','Vành được dựng trên GT 512 bằng quy tắc CRPS, resize nearest về PNG gốc và cắt theo nền GT.','',line(subs),line(['---']*len(subs))])
    for name,path in [('K0',REPORT/'k0_spatial_metrics.json'),('K3',K3/'spatial_metrics.json')]:
        if name=='K3' and candidate is None:
            continue
        for group,r in read(path).items():
            report.append(line([name,group,*[r[k] for k in ('images','dice','iou','fp','fn','fpr','fnr','ring_fpr',
                          'outside_fpr','components','missed','below_half','component_coverage')]]))
    report.extend(['','## Diễn giải','',
        ('K3 không có checkpoint hợp lệ. Không xếp hạng K3 theo Validation Dice không ràng buộc.' if candidate is None else
         f'Chênh Dice K3 − K0 toàn Validation: {100*(candidate["validation"]["macro"]["dice"]-base["validation"]["macro"]["dice"]):+.2f} điểm %. '
         'Đọc cùng Dice dưới 5%, số thành phần bỏ sót, Precision/FPR và hai gap trong các bảng trên.'),
        'K0–K3 đo tác động của cơ chế đầy đủ ở seed 42. Cần K1 và K2 ở lượt được duyệt riêng để phân tách tác dụng của vị trí vành và margin. Không kết luận về Test hoặc tính mới.'])
    v3.atomic(REPORT/'G7_1_REPORT.md',lambda f:f.write_text('\n'.join(report)+'\n',encoding='utf-8'))


def hourly(stop, interval):
    while not stop.wait(interval):
        state = v3.saved_json(K3/'status.json',v3.saved_json(RUN/'status.json',{}))
        with (RUN/'progress_hourly.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'checked_at':g4_train.stamp(),'pid':os.getpid(),**state})+'\n')


def code_fingerprints():
    return {'runner':digest(Path(__file__)),'crps':digest(Path(crps.__file__)),'spec':digest(SPEC)}


def unit_tests():
    import unittest
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_g7_crps.py')
    suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_g4*.py'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    v3.save_json(RUN/'unit_tests.json',dict(state='PASSED' if result.wasSuccessful() else 'FAILED',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),code=code_fingerprints()))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('tests','smoke','run'))
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False
    for p in (K3,REPORT):
        p.mkdir(parents=True,exist_ok=True)
    if args.command=='tests':
        unit_tests()
        return
    stop=Event()
    with v3.process_lock(RUN/'queue.lock'),gpu.gpu_locks():
        try:
            if args.command=='run' and v3.saved_json(RUN/'status.json',{}).get('state')=='COMPLETED':
                require((REPORT/'G7_1_REPORT.md').is_file(),'Completed status lacks report')
                return
            gpu_ready()
            base,config=configuration()
            identity=pilot_identity(base,config)
            dev,archive=inventory()
            if args.command=='smoke':
                smoke(base,config,dev,archive,identity)
                return
            proof=read(RUN/'smoke.json')
            tests=read(RUN/'unit_tests.json')
            require(proof['state']=='PASSED' and proof['identity']==identity and tests['state']=='PASSED'
                    and tests['code']==code_fingerprints(),
                    'Matching tests and smoke evidence required')
            v3.heartbeat(RUN,'RUNNING','K3',test_locked=True)
            Thread(target=hourly,args=(stop,config['crps']['progress_interval_seconds']),daemon=True).start()
            status = v3.saved_json(K3/'status.json',{})
            if status.get('state')!='COMPLETED':
                v3.heartbeat(K3,'RUNNING','initializing',test_locked=True,resume=(K3/'last.pt').exists())
                with patch.multiple(v3,DIRECTORY=RUN,identity=lambda cfg:identity,
                        setup=lambda cfg:BASE_SETUP(base),optimize=crps_optimize,
                        finish=finish,output_csv=training_csv):
                    v3.run_training(config,dev,archive,K3)
            result=read(K3/'status.json')
            if result['state']=='INTERRUPTED':
                v3.heartbeat(RUN,'INTERRUPTED','safe_stop',test_locked=True)
                return
            require(result['state']=='COMPLETED','K3 not terminal')
            match=read(K3/'checkpoint_comparison.json')
            require(digest(K3/'best_val_dice.pt')==match['best_val_sha256'] and read(K3/'config.json')==config,
                    'Completed artifact fingerprint mismatch')
            if match['best_eligible_epoch']:
                require(digest(K3/'best_gap_constrained.pt')==match['constrained_sha256'],'K3 best checkpoint changed')
            v3.heartbeat(RUN,'RUNNING','K0_validation_report',test_locked=True)
            torch.cuda.empty_cache()
            k0_analysis(base,dev,archive)
            export_report()
            v3.heartbeat(RUN,'COMPLETED','report_saved',test_locked=True,report=str(REPORT/'G7_1_REPORT.md'))
        except Exception as error:
            v3.heartbeat(RUN,'INTERRUPTED' if 'THERMAL_PAUSE_REQUIRED' in str(error) else 'FAILED',
                         args.command,test_locked=True,reason=str(error))
            traceback.print_exc()
            raise SystemExit(1)
        finally:
            stop.set()


if __name__=='__main__':
    main()
