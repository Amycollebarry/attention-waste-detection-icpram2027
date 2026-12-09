"""eval_lib_sw.py -- COCO-style box evaluation and paired bootstrap, generic version (N classes).
Same conventions as eval_lib.py (ZeroWaste-f): 101-point AP, 10 IoU thresholds, 100 detections
per image and per class, predicted category = class index + 1.
Additions: two-level bootstrap (seeds, then images) and confusion matrix (IoU >= 0.5, score >= 0.25)."""
import json
import warnings
from pathlib import Path
import numpy as np

IOUS = np.linspace(0.5, 0.95, 10)
RECS = np.linspace(0, 1, 101)
MAXDET = 100


def load_gt(gt_json):
    """Ground truth written by the notebook: category_id = index + 1, file_name = image name as seen by Ultralytics."""
    d = json.load(open(gt_json, encoding="utf-8"))
    names = [c["name"] for c in sorted(d["categories"], key=lambda c: c["id"])]
    stems = sorted(Path(im["file_name"]).stem for im in d["images"])
    sidx = {s: i for i, s in enumerate(stems)}
    by_id = {im["id"]: im for im in d["images"]}
    gt = {}
    for a in d["annotations"]:
        im = by_id[a["image_id"]]
        x, y, w, h = a["bbox"]
        gt.setdefault((sidx[Path(im["file_name"]).stem], a["category_id"]), []).append([x, y, x + w, y + h])
    return {k: np.array(v, float) for k, v in gt.items()}, sidx, names


def _img(sidx, image_id):
    k = str(image_id)
    if k not in sidx:
        raise KeyError(f"image_id {image_id!r} not in the ground truth")
    return sidx[k]


def load_dt(pred_json, sidx):
    dt = {}
    for p in json.load(open(pred_json)):
        x, y, w, h = p["bbox"]
        dt.setdefault((_img(sidx, p["image_id"]), p["category_id"]), []).append([x, y, x + w, y + h, p["score"]])
    out = {}
    for k, v in dt.items():
        v = np.array(v, float)
        out[k] = v[np.argsort(-v[:, 4], kind="mergesort")][:MAXDET]
    return out


def iou_mat(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter)


def match_run(gt, dt, n_img, n_cls):
    """For each class: sorted scores, image of each detection, TP matrix [10 x N], number of GT boxes per image."""
    res = {}
    for c in range(1, n_cls + 1):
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
        if scores:
            s = np.concatenate(scores); im = np.concatenate(imgs); tp = np.concatenate(tps, axis=1)
        else:
            s, im, tp = np.zeros(0), np.zeros(0, int), np.zeros((len(IOUS), 0), bool)
        o = np.argsort(-s, kind="mergesort")
        res[c] = dict(s=s[o], img=im[o].astype(int), tp=tp[:, o], ngt=ngt)
    return res


def ap_from(tp, w, npos):
    """COCO 101-point AP for a TP matrix tp [T x N] with weights w [N] (multiplicity of the images)."""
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
    return out


def run_metrics(m, counts=None):
    """mAP50, mAP50-95 and per-class AP; counts = multiplicity of each image (bootstrap)."""
    per = {}
    for c, r in m.items():
        w = np.ones(len(r["img"])) if counts is None else counts[r["img"]]
        npos = r["ngt"].sum() if counts is None else (r["ngt"] * counts).sum()
        per[c] = ap_from(r["tp"], w, npos) if npos > 0 else None
    valid = [v for v in per.values() if v is not None]
    return dict(map50=np.mean([v[0] for v in valid]), map=np.mean([v.mean() for v in valid]),
                ap50={c: (v[0] if v is not None else np.nan) for c, v in per.items()},
                ap={c: (v.mean() if v is not None else np.nan) for c, v in per.items()})


def bootstrap(M, runs, model_of, models, n_img, n_boot=1000, seed=0):
    """Image draws shared by all models (paired bootstrap).
    'img'  : each model = mean over all its seeds (image-level bootstrap);
    '2niv' : the seeds of each model are resampled as well (two-level bootstrap: training variability)."""
    rng = np.random.default_rng(seed)
    by_model = {m: [r for r in runs if model_of(r) == m] for m in models}
    classes = sorted(next(iter(M.values())).keys())
    keys = ["map50", "map"] + [f"ap50_{c}" for c in classes]
    out = {lvl: {m: {k: np.empty(n_boot) for k in keys} for m in models} for lvl in ("img", "2niv")}
    warnings.simplefilter("ignore", RuntimeWarning)   # class absent from a draw: AP = NaN, ignored
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(float)
        per_run = {}
        for r in runs:
            x = run_metrics(M[r], counts)
            per_run[r] = {"map50": x["map50"], "map": x["map"], **{f"ap50_{c}": x["ap50"][c] for c in classes}}
        for m, rs in by_model.items():
            pick = rng.integers(0, len(rs), len(rs))
            for k in keys:
                vals = np.array([per_run[r][k] for r in rs])
                out["img"][m][k][b] = np.nanmean(vals)
                out["2niv"][m][k][b] = np.nanmean(vals[pick])
    return out, keys


def confusion(gt, pred_json, sidx, n_cls, conf=0.25, iou_thr=0.5):
    """(n+1) x (n+1) matrix: rows = predicted class (last = missed), columns = true class
    (last = background, i.e. false positive). Greedy matching by decreasing IoU, regardless of the class."""
    P = {}
    for p in json.load(open(pred_json)):
        if p["score"] < conf:
            continue
        x, y, w, h = p["bbox"]
        P.setdefault(_img(sidx, p["image_id"]), []).append([x, y, x + w, y + h, p["category_id"] - 1])
    M = np.zeros((n_cls + 1, n_cls + 1))
    for i in range(len(sidx)):
        gb, gc = [], []
        for k in range(1, n_cls + 1):
            g = gt.get((i, k))
            if g is not None:
                gb.append(g); gc += [k - 1] * len(g)
        gb = np.vstack(gb) if gb else np.zeros((0, 4)); gc = np.array(gc, int)
        d = np.array(P.get(i, []), float).reshape(-1, 5)
        mg = np.zeros(len(gb), bool); md = np.zeros(len(d), bool)
        if len(gb) and len(d):
            io = iou_mat(gb, d[:, :4]); pairs = np.argwhere(io >= iou_thr)
            if len(pairs):
                pairs = pairs[np.argsort(-io[pairs[:, 0], pairs[:, 1]], kind="mergesort")]
                for g, k in pairs:
                    if mg[g] or md[k]:
                        continue
                    mg[g] = md[k] = True; M[int(d[k, 4]), gc[g]] += 1
        for g in np.where(~mg)[0]:
            M[n_cls, gc[g]] += 1
        for k in np.where(~md)[0]:
            M[int(d[k, 4]), n_cls] += 1
    return M
