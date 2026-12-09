"""Statistical analysis of the SortWaste transfer test (Section 5.5 and Table 5 of the paper).

Run from the repository root, with:
  gt/gt_sortwaste_test.json                       test ground truth (written by notebooks/train_sortwaste_kaggle.ipynb)
  runs/sw_<model>_s<seed>_test/predictions.json   test predictions of each run (see the release)
  results/sortwaste/resultats_sortwaste_*.csv      Ultralytics test metrics of each run

Writes, in the current folder:
  sortwaste_resume_modeles.csv            mean (and SD over seeds, ddof=1) of the Ultralytics test metrics
  sortwaste_comparaisons_bootstrap.csv    paired differences, 95 % CIs from the image bootstrap ("img")
                                          and the two-level bootstrap, seeds then images ("2niv")
  sortwaste_confusions.csv                share (%) of rigid/soft plastic and metal objects predicted as each
                                          class or missed (IoU >= 0.5, confidence >= 0.25), mean over seeds
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib_sw as ev

MODELS = ["v8s_vanilla", "v8s_cot_bb", "yolo11s"]
LABEL = {"v8s_vanilla": "YOLOv8s", "v8s_cot_bb": "CoT (A)", "yolo11s": "YOLO11s"}
PAIRS = [("v8s_cot_bb", "v8s_vanilla"), ("yolo11s", "v8s_vanilla"), ("v8s_cot_bb", "yolo11s")]
N_BOOT, SEED = 1000, 0


def model_of(run):
    return run.rsplit("_s", 1)[0].replace("sw_", "", 1)


csv = pd.concat([pd.read_csv(p) for p in sorted(glob.glob("results/sortwaste/resultats_sortwaste_*.csv"))],
                ignore_index=True)
pred = {Path(p).parent.name.replace("_test", ""): Path(p) for p in glob.glob("runs/sw_*_test/predictions.json")}
gt, sidx, names = ev.load_gt("gt/gt_sortwaste_test.json")
n_img, n_cls = len(sidx), len(names)
print(f"{len(pred)} runs, {n_img} test images, classes: {names}")

# ---- matching of the predictions, and COCO-style metrics on the full test split
M = {r: ev.match_run(gt, ev.load_dt(p, sidx), n_img, n_cls) for r, p in pred.items()}
full = {r: ev.run_metrics(m) for r, m in M.items()}
runs = sorted(M)
chk = csv.set_index("run")
for r in runs:
    print(f"{r}: COCO-style mAP50 {100 * full[r]['map50']:.1f} (Ultralytics {100 * chk.loc[r, 'test_mAP50']:.1f})")

# ---- per-model summary (Ultralytics test metrics)
rows = []
for m in MODELS:
    s = csv[csv.modele == m]
    row = {"model": LABEL[m], "n_runs": len(s)}
    for c in ["test_mAP50", "test_mAP50_95"] + [f"AP50_{n}" for n in names]:
        row[c + "_mean"] = round(100 * s[c].mean(), 1)
        if c.startswith("test_"):
            row[c + "_sd"] = round(100 * s[c].std(ddof=1), 1)
    rows.append(row)
pd.DataFrame(rows).to_csv("sortwaste_resume_modeles.csv", index=False)

# ---- paired bootstrap on the test images (1,000 draws), image level and two-level
B, keys = ev.bootstrap(M, runs, model_of, MODELS, n_img, n_boot=N_BOOT, seed=SEED)
point = {m: {} for m in MODELS}
for m in MODELS:
    rs = [r for r in runs if model_of(r) == m]
    point[m]["map50"] = np.mean([full[r]["map50"] for r in rs])
    point[m]["map"] = np.mean([full[r]["map"] for r in rs])
    for c in range(1, n_cls + 1):
        point[m][f"ap50_{c}"] = np.nanmean([full[r]["ap50"][c] for r in rs])
kname = {"map50": "mAP50", "map": "mAP50-95", **{f"ap50_{c}": f"AP50 {names[c - 1]}" for c in range(1, n_cls + 1)}}
comp = []
for a, b in PAIRS:
    for k in keys:
        rec = {"comparison": f"{LABEL[a]} - {LABEL[b]}", "metric": kname[k],
               "diff": round(100 * (point[a][k] - point[b][k]), 1)}
        for lvl in ("img", "2niv"):
            lo, hi = np.nanpercentile(100 * (B[lvl][a][k] - B[lvl][b][k]), [2.5, 97.5])
            rec[f"ci_{lvl}_lo"], rec[f"ci_{lvl}_hi"] = round(lo, 1), round(hi, 1)
        comp.append(rec)
pd.DataFrame(comp).to_csv("sortwaste_comparaisons_bootstrap.csv", index=False)

# ---- confusion shares, mean over seeds
i_soft, i_rigid, i_metal = (names.index(n) for n in ("mixed_plastic_soft", "mixed_plastic_rigid", "metal"))
conf_rows = []
for m in MODELS:
    shares = []
    for r in [r for r in runs if model_of(r) == m]:
        C = ev.confusion(gt, pred[r], sidx, n_cls)     # rows: predicted (last = missed), cols: true
        shares.append(C[:, :n_cls] / C[:, :n_cls].sum(0, keepdims=True) * 100)
    S = np.mean(shares, 0)
    conf_rows.append({"model": LABEL[m],
                      "rigid_as_soft": S[i_soft, i_rigid], "rigid_correct": S[i_rigid, i_rigid], "rigid_missed": S[n_cls, i_rigid],
                      "soft_as_rigid": S[i_rigid, i_soft], "soft_correct": S[i_soft, i_soft], "soft_missed": S[n_cls, i_soft],
                      "metal_correct": S[i_metal, i_metal], "metal_missed": S[n_cls, i_metal]})
pd.DataFrame(conf_rows).round(1).to_csv("sortwaste_confusions.csv", index=False)
print("written: sortwaste_resume_modeles.csv, sortwaste_comparaisons_bootstrap.csv, sortwaste_confusions.csv")
