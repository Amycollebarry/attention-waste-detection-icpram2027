"""Confusion matrices on the ZeroWaste-f test split (IoU >= 0.5, confidence >= 0.25), per run and averaged over the
seeds of each model. Run from the repository root, with gt/test_labels.json and runs/<run>_test/predictions.json.
Writes out_confusion.csv (saved in results/zerowaste/analysis/ as matrices_confusion.csv) and cm_runs.npy."""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
from eval_lib import load_gt, iou_mat, OUR
gt, sidx, _ = load_gt('gt/test_labels.json'); N=len(sidx)
CONF, IOU = 0.25, 0.5
def gt_img(i):
    b,c=[],[]
    for k in range(1,5):
        g=gt.get((i,k))
        if g is not None: b.append(g); c+= [k-1]*len(g)
    return (np.vstack(b) if b else np.zeros((0,4))), np.array(c,int)
GTI=[gt_img(i) for i in range(N)]
def cm_run(pred_json):
    P={}
    for p in json.load(open(pred_json)):
        if p['score']<CONF: continue
        i=sidx[str(p['image_id'])]; x,y,w,h=p['bbox']
        P.setdefault(i,[]).append([x,y,x+w,y+h,p['category_id']-1])
    M=np.zeros((5,5))  # rows = predicted (0-3 classes, 4 = background/missed), cols = true (0-3, 4 = background/false positive)
    for i in range(N):
        gb,gc=GTI[i]; d=np.array(P.get(i,[]),float).reshape(-1,5)
        mg=np.zeros(len(gb),bool); md=np.zeros(len(d),bool)
        if len(gb) and len(d):
            io=iou_mat(gb,d[:,:4]); pairs=np.argwhere(io>=IOU)
            if len(pairs):
                pairs=pairs[np.argsort(-io[pairs[:,0],pairs[:,1]])]
                for g,k in pairs:
                    if mg[g] or md[k]: continue
                    mg[g]=md[k]=True; M[int(d[k,4]),gc[g]]+=1
        for g in np.where(~mg)[0]: M[4,gc[g]]+=1
        for k in np.where(~md)[0]: M[int(d[k,4]),4]+=1
    return M
runs=sorted(Path(p).parent.name.replace('_test','') for p in glob.glob('runs/*_test/predictions.json'))
runs=[r for r in runs if int(r.rsplit('_s',1)[1])<=2]   # seeds 0-2, as in the paper (Figure 2)
res={r:cm_run(f'runs/{r}_test/predictions.json') for r in runs}
np.save('cm_runs.npy',res,allow_pickle=True)
names=OUR+['background']
rows=[]
for m in sorted(set(r.rsplit('_s',1)[0] for r in runs)):
    A=np.mean([res[r] for r in runs if r.startswith(m+'_s')],axis=0)
    ngt=A[:,:4].sum(0)
    for t in range(4):
        rows.append(dict(modele=m, vraie_classe=names[t], n_gt=round(ngt[t],1),
            **{f'pred_{names[p]}_%':round(100*A[p,t]/ngt[t],1) for p in range(5)}))
    rows.append(dict(modele=m, vraie_classe='FAUX POSITIFS (fond)', n_gt=None, **{f'pred_{names[p]}_%':round(A[p,4],1) for p in range(4)}))
df=pd.DataFrame(rows); df.to_csv('out_confusion.csv',index=False)
pd.set_option('display.width',250)
for m in ['v8s_vanilla','v8s_cot_bb','yolo11s','v8s_cbam','v8s_cbam_neck','v8s_cbam_neck_cot','v8s_cot','v8s_cot_p5','v8s_cbam_cot']:
    print(df[df.modele==m].drop(columns='modele').to_string(index=False)); print()
