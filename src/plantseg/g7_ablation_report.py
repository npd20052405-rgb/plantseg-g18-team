"""Build a Validation-only report from the committed K0–K3 artifacts."""

import numpy as np

from . import g7_crps as k3

RUN, REPORT = k3.RUN, k3.REPORT
MODELS = ('K0','K1','K2','K3')
METRICS = ('dice','iou','miou','background_iou','precision','recall','bf1_2px','bf1_0.75pct','boundary_iou_2pct')
LABELS = ('Dice','IoU','mIoU','Background IoU','Precision','Recall','BF1 2 px','BF1 0,75%','BIoU 2%')
STRATA = [('under1pct',0,.01,28),('1to5pct',.01,.05,145),('5to10pct',.05,.1,127),
          ('atleast10pct',.1,1.01,449),('under5pct',0,.05,173),('all',0,1.01,749)]


def read_optional(path):
    return k3.read(path) if path.exists() else None


def md_table(headers, values):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']*len(headers),*values])


def num(value,precision=5):
    return f'{float(value):.{precision}f}' if value is not None else '—'


def pct(value):
    return f'{100*float(value):.2f}%' if value is not None else '—'


def groups(path,valid):
    data=k3.rows(path)
    k3.require(len(data)==749 and {r['key'] for r in data}==valid,'Expected exact 749 Validation IDs')
    keyed={}
    for r in data:
        p={key:int(r[key]) for key in ('tp','tn','fp','fn')}
        keyed[r['key']]={**p,**{key:float(r[key]) for key in ('components','missed','below_half','coverage_sum','ring_fp','ring_bg','outside_fp','outside_bg')},
                        **k3.scores(p),'fraction':(p['tp']+p['fn'])/sum(p.values())}
    result={}
    for name,lo,hi,expected in STRATA:
        subset=[r for r in keyed.values() if lo<=r['fraction']<hi]
        k3.require(len(subset)==expected,'Unexpected lesion area counts')
        totals={key:sum(r[key] for r in subset) for key in ('tp','tn','fp','fn','components','missed','below_half',
                'coverage_sum','ring_fp','ring_bg','outside_fp','outside_bg')}
        k3.require(totals['ring_fp']+totals['outside_fp']==totals['fp'],'Ring and outside counts do not partition FP')
        result[name]={**totals,'n':expected,
                      **{k:float(np.mean([r[k] for r in subset])) for k in ('dice','iou','precision','recall')},
                      **{k:(n/d if d else None) for k,n,d in (
                          ('fpr',totals['fp'],totals['fp']+totals['tn']),('fnr',totals['fn'],totals['fn']+totals['tp']),
                          ('ring_fpr',totals['ring_fp'],totals['ring_bg']),('outside_fpr',totals['outside_fp'],totals['outside_bg']),
                          ('coverage',totals['coverage_sum'],totals['components']))}}
    return result,keyed


def write(k3_best_val):
    data,_=k3.inventory(check_archive=False)
    keys={r['key'] for r in data if r['split']=='val'}
    folders={'K0':k3.BASE_PATH,**{m:RUN/m for m in ('K1','K2','K3')}}
    main={m:read_optional(folder/'constrained_validation_summary.json') for m,folder in folders.items()}
    best={m:(k3_best_val if m=='K3' else k3.read(folder/'unconstrained_validation_summary.json'))
          for m,folder in folders.items()}
    histories={m:k3.rows(folder/('training.csv' if m=='K0' else 'history.csv')) for m,folder in folders.items()}
    header=['Model','Checkpoint epoch','Tổng epoch',*LABELS,'Train-Monitor loss','Val loss','Loss Gap','Dice Gap','IoU Gap',
            'Eligibility','Tham số','Peak MiB','Phút huấn luyện']

    def summary(r,m,detail):
        if r is None:
            return [m,'NO_ELIGIBLE_CHECKPOINT',len(histories[m]),*(['—']*(len(header)-3))]
        g=r['best_monitor']
        eligible=float(g['loss_gap'])<.1 and float(g['f1_gap'])<.1
        k3.require(not detail or eligible,'Primary summary fails gap constraints')
        return [m,r['best_epoch'],len(histories[m]),*(pct(r['validation']['macro'].get(k)) for k in METRICS),
                *(num(g[k]) for k in ('train_monitor_loss','validation_loss','loss_gap','f1_gap')),
                num(abs(float(g['train_monitor_iou'])-float(g['validation_iou']))),
                'PASS' if eligible else 'FAIL',r.get('parameters','—'),num(r.get('peak_cuda_mib'),1),
                num(r['training_seconds']/60,2) if 'training_seconds' in r else '—']

    lines=['# G7.1 — K0/K1/K2/K3 trên PlantSeg Leakage-Safe Extended',
           f'Manifest `{k3.v3.EXPECTED_SHA}`. Seed 42. Train 4.442, Train-Monitor 512, Validation 749. Test khóa.',
           'K0 và K3 dùng artifact cũ. K2 giữ vành và tắt margin. K1 giữ margin và lấy nền ngẫu nhiên cùng ngân sách. Các lượt K1/K2 dùng cùng pretrained B04.',
           '## Kết quả chính, GAP-CONSTRAINED',md_table(header,[summary(main[m],m,True) for m in MODELS]),
           '## Phân tích phụ, Best Validation Dice không ràng buộc',
           md_table(header[:-3],[summary(best[m],m,False)[:-3] for m in MODELS]),
           '## Nhóm kích thước và lỗi',
           'Dice/IoU/Precision/Recall macro theo ảnh. FPR/FNR gộp theo pixel. Vành GT như G7.1 K3. Bỏ sót nghĩa là không giao thành phần GT. Nhóm <1% thuộc nhóm <5%.']
    geom, per_image = {},{}
    for m in MODELS:
        if main[m] is not None:
            path=REPORT/'k0_spatial_per_image.csv' if m=='K0' else folders[m]/'constrained_validation_metrics.csv'
            geom[m],per_image[m]=groups(path,keys)
            k3.require(abs(geom[m]['all']['dice']-main[m]['validation']['macro']['dice'])<1e-12,
                       f'{m}: macro Dice differs from saved summary')
    geokeys=('dice','iou','precision','recall','fpr','fnr','ring_fpr','outside_fpr','coverage')
    lines.append(md_table(['Model','Nhóm','n',*geokeys,'FP','FN','Thành phần','Bỏ sót','Phủ <50%'],
        [[m,g,r['n'],*(pct(r[k]) for k in geokeys),*(int(r[k]) for k in ('fp','fn','components','missed','below_half'))]
         for m,gg in geom.items() for g,r in gg.items()]))
    lines.extend(['## Hiệu ứng ablation, điểm phần trăm',
                  'K3 − K1 kiểm tra nền trong vành. K3 − K2 kiểm tra margin. K1/K2/K3 − K0 đo tác động của từng cấu hình auxiliary supervision.'])
    effects=[]
    for left,right,factor in [('K3','K1','Vành cục bộ'),('K3','K2','Margin'),*( (m,'K0','Auxiliary') for m in ('K1','K2','K3'))]:
        if left not in geom or right not in geom:
            effects.append([f'{left} − {right}',factor,*(['—']*5)])
            continue
        dif=lambda grp,k:100*(geom[left][grp][k]-geom[right][grp][k])
        effects.append([f'{left} − {right}',factor,*(f'{x:+.2f}' for x in (dif('all','dice'),dif('under5pct','dice'),
                         dif('under1pct','dice'),dif('under5pct','fpr'))),
                       int(geom[left]['under5pct']['missed']-geom[right]['under5pct']['missed'])])
    lines.append(md_table(['So sánh','Yếu tố','ΔDice toàn bộ','ΔDice <5%','ΔDice <1%','ΔFPR <5%','Δbỏ sót <5%'],effects))
    lines.extend(['## Diễn biến chọn checkpoint',md_table(['Model','Epoch hợp lệ','Epoch cuối','Val Dice cuối','Loss Gap cuối','Dice Gap cuối'],
                  [[m,', '.join(r['epoch'] for r in h if float(r['loss_gap'])<.1 and float(r['f1_gap'])<.1) or 'Không có',
                    h[-1]['epoch'],pct(h[-1]['validation_f1']),num(h[-1]['loss_gap']),num(h[-1]['f1_gap'])] for m,h in histories.items()])])
    lines.append('## Kết luận mô tả')
    promising=[]
    for m in ('K1','K2','K3'):
        if m not in geom:
            lines.append(f'- {m} không có checkpoint đủ điều kiện để kết luận chính.')
            continue
        r,b=geom[m]['under5pct'],geom['K0']['under5pct']
        lines.append(f'- {m}: Dice dưới 5% thay đổi {100*(r["dice"]-b["dice"]):+.2f} điểm %, '
                     f'FPR thay đổi {100*(r["fpr"]-b["fpr"]):+.2f} điểm %, '
                     f'bỏ sót {int(r["missed"])}/{int(r["components"])} so với {int(b["missed"])} ở K0.')
        if r['dice']>b['dice'] and r['fpr']<=b['fpr'] and r['missed']<b['missed']:
            promising.append(m)
    lines.extend([('Có tín hiệu đồng thời tăng Dice, giảm bỏ sót và không tăng FPR ở nhóm dưới 5%: '+', '.join(promising)+'.') if promising else
                  'Chưa có cấu hình nào đồng thời tăng Dice, giảm bỏ sót và giữ FPR không cao hơn K0 ở nhóm dưới 5%. Đây là mốc mô tả, không phải ngưỡng nghiệm thu đã khóa.',
                  'Số liệu chỉ từ một seed và Validation đã dùng để chọn checkpoint. Không kết luận về độ ổn định giữa seed, tính mới hay Test.'])
    report=REPORT/'G7_1_ABLATION_REPORT.md'
    k3.v3.atomic(report,lambda f:f.write_text('\n\n'.join(lines)+'\n',encoding='utf-8'))
    return report
