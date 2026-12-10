"""Re-evaluation of the ZeroWaste-f test predictions: COCO-style metrics, AP by object size (pycocotools) and
paired bootstrap over the test images (1,000 draws). Run from the repository root, with gt/test_labels.json and
runs/<run>_test/predictions.json. Writes out_full_test_coco.csv, out_size_ap.csv, out_bootstrap.csv, out_extra.json
and two caches (matches.pkl, boot.pkl)."""
import json, glob, pickle, contextlib, io, time
from pathlib import Path
import numpy as np, pandas as pd
from eval_lib import *

gt, sidx, coco_gt = load_gt('gt/test_labels.json')
N = len(sidx)
runs = sorted(Path(p).parent.name.replace('_test', '') for p in glob.glob('runs/*_test/predictions.json'))
runs = [r for r in runs if int(r.rsplit('_s', 1)[1]) <= 2]   # the paper's tables use seeds 0-2 (see analyse_zerowaste_5seeds.py)
def model_of(r): return r.rsplit('_s', 1)[0]

cache = Path('matches.pkl')
M = pickle.load(open(cache, 'rb')) if cache.exists() else {}
for r in runs:
    if r in M: continue
    dt, _ = load_dt(f'runs/{r}_test/predictions.json', sidx)
    M[r] = match_run(gt, dt, N)
    print('matched', r, flush=True)
pickle.dump(M, open(cache, 'wb'))

# ---------- metrics on the full test split ----------
rows = []
for r in runs:
    x = run_metrics(M[r])
    rows.append(dict(run=r, modele=model_of(r), mAP50=x['map50'], mAP50_95=x['map'],
                     **{f'AP50_{OUR[c-1]}': x['ap50'][c] for c in range(1, 5)},
                     **{f'AP50_95_{OUR[c-1]}': x['ap'][c] for c in range(1, 5)}))
full = pd.DataFrame(rows); full.to_csv('out_full_test_coco.csv', index=False)

# ---------- AP by object size (pycocotools) ----------
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
json.dump(coco_gt, open('gt/test_coco_boxes.json', 'w'))
with contextlib.redirect_stdout(io.StringIO()):
    G = COCO('gt/test_coco_boxes.json')
areas = np.array([a['area'] for a in coco_gt['annotations']])
size_counts = dict(small=int((areas < 32**2).sum()), medium=int(((areas >= 32**2) & (areas < 96**2)).sum()), large=int((areas >= 96**2).sum()))
srows = []
for r in runs:
    d = json.load(open(f'runs/{r}_test/predictions.json'))
    dets = [dict(image_id=sidx[str(p['image_id'])], category_id=p['category_id'], bbox=p['bbox'], score=p['score']) for p in d]
    with contextlib.redirect_stdout(io.StringIO()):
        D = G.loadRes(dets); E = COCOeval(G, D, 'bbox'); E.evaluate(); E.accumulate(); E.summarize()
    s = E.stats
    srows.append(dict(run=r, modele=model_of(r), coco_AP=s[0], coco_AP50=s[1], coco_AP75=s[2], AP_small=s[3], AP_medium=s[4], AP_large=s[5]))
    print('coco', r, round(s[0], 4), flush=True)
sizes = pd.DataFrame(srows); sizes.to_csv('out_size_ap.csv', index=False)

# ---------- paired bootstrap ----------
B = 1000
rng = np.random.default_rng(0)
models = ['v8s_vanilla', 'v8s_cbam', 'v8s_cot', 'v8s_cot_bb', 'v8s_cot_p5', 'v8s_cbam_cot', 'v8s_cbam_neck', 'v8s_cbam_neck_cot', 'yolo11s', 'yolov10s']
models = [m for m in models if any(model_of(r) == m for r in runs)]
boot = {m: {'map50': [], 'map': [], 'metal': [], 'rigid': []} for m in models}
t0 = time.time()
for b in range(B):
    counts = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
    per_run = {r: run_metrics(M[r], counts) for r in runs}
    for m in models:
        rs = [r for r in runs if model_of(r) == m]
        boot[m]['map50'].append(np.mean([per_run[r]['map50'] for r in rs]))
        boot[m]['map'].append(np.mean([per_run[r]['map'] for r in rs]))
        boot[m]['metal'].append(np.mean([per_run[r]['ap50'][4] for r in rs]))
        boot[m]['rigid'].append(np.mean([per_run[r]['ap50'][3] for r in rs]))
    if b % 100 == 0:
        print('boot', b, round(time.time() - t0), 's', flush=True)
boot = {m: {k: np.array(v) for k, v in d.items()} for m, d in boot.items()}
pickle.dump(boot, open('boot.pkl', 'wb'))

def ci(a): return np.percentile(a, [2.5, 97.5])
out = []
ref = 'v8s_vanilla'
pt = full.groupby('modele')[['mAP50', 'mAP50_95', 'AP50_metal', 'AP50_rigid_plastic']].mean()
keymap = {'map50': 'mAP50', 'map': 'mAP50_95', 'metal': 'AP50_metal', 'rigid': 'AP50_rigid_plastic'}
for m in models:
    row = dict(modele=m, n_seeds=int((full.modele == m).sum()))
    for k in ['map50', 'map', 'metal', 'rigid']:
        est = pt.loc[m, keymap[k]] * 100
        lo, hi = ci(boot[m][k]) * 100
        row[f'{k}'] = round(est, 1); row[f'{k}_IC95'] = f'[{lo:.1f}, {hi:.1f}]'
        if m != ref:
            dlt = (boot[m][k] - boot[ref][k]) * 100
            dlo, dhi = ci(dlt)
            row[f'{k}_diff_vs_vanilla'] = round(est - pt.loc[ref, keymap[k]] * 100, 1)
            row[f'{k}_diff_IC95'] = f'[{dlo:.1f}, {dhi:.1f}]'
            row[f'{k}_P(diff<=0)'] = round(float((dlt <= 0).mean()), 3)
    out.append(row)
res = pd.DataFrame(out); res.to_csv('out_bootstrap.csv', index=False)
# CoT backbone vs YOLO11s
extra = {}
for k in ['map50', 'map', 'metal', 'rigid']:
    d = (boot['v8s_cot_bb'][k] - boot['yolo11s'][k]) * 100
    extra[k] = dict(diff=round(float((pt.loc['v8s_cot_bb', keymap[k]] - pt.loc['yolo11s', keymap[k]]) * 100), 1),
                    IC95=[round(x, 1) for x in ci(d)], P_le0=round(float((d <= 0).mean()), 3))
json.dump(dict(size_counts=size_counts, cotbb_vs_yolo11s=extra), open('out_extra.json', 'w'), indent=1)
print(res.to_string()); print(json.dumps(extra, indent=1)); print(size_counts)
