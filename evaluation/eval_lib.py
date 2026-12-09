"""COCO-style box evaluation and paired bootstrap over the ZeroWaste-f test images."""
import json
from pathlib import Path
import numpy as np

OUR = ["cardboard", "soft_plastic", "rigid_plastic", "metal"]          # predicted category id = index + 1
IOUS = np.linspace(0.5, 0.95, 10)
RECS = np.linspace(0, 1, 101)
MAXDET = 100  # per image and per class (COCO convention)


def load_gt(labels_json):
    d = json.load(open(labels_json))
    name2our = {c["id"]: OUR.index(c["name"]) + 1 for c in d["categories"]}
    imgs = {im["id"]: im for im in d["images"]}
    stems = sorted(Path(im["file_name"]).stem for im in d["images"])
    sidx = {s: i for i, s in enumerate(stems)}
    gt = {}  # (img_idx, cat) -> array Nx4 (x1,y1,x2,y2)
    coco_anns = []
    for a in d["annotations"]:
        im = imgs[a["image_id"]]
        W, H = im["width"], im["height"]
        x, y, w, h = a["bbox"]
        x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cat = name2our[a["category_id"]]
        i = sidx[Path(im["file_name"]).stem]
        gt.setdefault((i, cat), []).append([x1, y1, x2, y2])
        coco_anns.append(dict(id=len(coco_anns) + 1, image_id=i, category_id=cat,
                              bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0))
    gt = {k: np.array(v, float) for k, v in gt.items()}
    coco_gt = dict(images=[dict(id=i, file_name=s, width=1920, height=1080) for s, i in sidx.items()],
                   annotations=coco_anns, categories=[dict(id=k + 1, name=n) for k, n in enumerate(OUR)])
    return gt, sidx, coco_gt


def load_dt(pred_json, sidx):
    d = json.load(open(pred_json))
    dt = {}
    for p in d:
        i = sidx[str(p["image_id"])]
        x, y, w, h = p["bbox"]
        dt.setdefault((i, p["category_id"]), []).append([x, y, x + w, y + h, p["score"]])
    out = {}
    for k, v in dt.items():
        v = np.array(v, float)
        v = v[np.argsort(-v[:, 4], kind="mergesort")][:MAXDET]
        out[k] = v
    return out, d


def iou_mat(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter)


def match_run(gt, dt, n_img):
    """Returns, for each class: sorted scores, image of each detection, TP matrix [10 x N], number of GT boxes per image."""
    res = {}
    for c in range(1, 5):
        scores, imgs, tps = [], [], []
        ngt = np.zeros(n_img)
        for i in range(n_img):
            g = gt.get((i, c)); d = dt.get((i, c))
            if g is not None:
                ngt[i] = len(g)
            if d is None:
                continue
            tp = np.zeros((len(IOUS), len(d)), bool)
            if g is not None:
                ious = iou_mat(d[:, :4], g)
                for t, thr in enumerate(IOUS):
                    used = np.zeros(len(g), bool)
                    for j in range(len(d)):
                        cand = np.where(~used & (ious[j] >= min(thr, 1 - 1e-10)))[0]
                        if len(cand):
                            m = cand[np.argmax(ious[j, cand])]
                            used[m] = True; tp[t, j] = True
            scores.append(d[:, 4]); imgs.append(np.full(len(d), i)); tps.append(tp)
        s = np.concatenate(scores); im = np.concatenate(imgs); tp = np.concatenate(tps, axis=1)
        o = np.argsort(-s, kind="mergesort")
        res[c] = dict(s=s[o], img=im[o], tp=tp[:, o], ngt=ngt)
    return res


def ap_from(tp, w, npos):
    """COCO 101-point AP for a TP matrix tp [T x N] with weights w [N]."""
    tpc = np.cumsum(tp * w, axis=1); fpc = np.cumsum((~tp) * w, axis=1)
    rec = tpc / npos
    prec = tpc / np.maximum(tpc + fpc, np.finfo(float).eps)
    prec = np.flip(np.maximum.accumulate(np.flip(prec, axis=1), axis=1), axis=1)
    out = np.zeros(tp.shape[0])
    for t in range(tp.shape[0]):
        inds = np.searchsorted(rec[t], RECS, side="left")
        q = np.zeros(len(RECS)); ok = inds < rec.shape[1]
        q[ok] = prec[t, inds[ok]]
        out[t] = q.mean()
    return out  # AP for each IoU threshold


def run_metrics(m, counts=None):
    """mAP50, mAP50-95 and per-class AP50 / AP50-95; counts = multiplicity of each image (bootstrap)."""
    per = {}
    for c, r in m.items():
        w = np.ones(len(r["img"])) if counts is None else counts[r["img"]]
        npos = r["ngt"].sum() if counts is None else (r["ngt"] * counts).sum()
        if npos == 0:
            per[c] = None; continue
        per[c] = ap_from(r["tp"], w, npos)
    valid = [v for v in per.values() if v is not None]
    return dict(map50=np.mean([v[0] for v in valid]), map=np.mean([v.mean() for v in valid]),
                ap50={c: (v[0] if v is not None else np.nan) for c, v in per.items()},
                ap={c: (v.mean() if v is not None else np.nan) for c, v in per.items()})
