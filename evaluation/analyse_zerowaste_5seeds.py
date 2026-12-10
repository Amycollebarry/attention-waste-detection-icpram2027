"""Five-seed robustness check on ZeroWaste-f (Section 5.1 of the paper).

Run from the repository root, with:
  gt/gt_zerowaste_test.json                     test ground truth (written by notebooks/train_zerowaste_kaggle.ipynb)
  runs/<model>_s<seed>_test/predictions.json    test predictions, seeds 0 to 4 of YOLOv8s, A, D and YOLO11s

Writes, in the current folder:
  zerowaste_reevaluation_coco_5seeds.csv        COCO-style mAP50 and mAP50-95 of each of the 20 runs
  zerowaste_comparaisons_bootstrap_5seeds.csv   paired differences, 95 % CIs from the image bootstrap ("img")
                                                and the two-level bootstrap, seeds then images ("2niv")
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib_sw as ev

MODELS = ["v8s_vanilla", "v8s_cot_bb", "v8s_cbam_neck_cot", "yolo11s"]
PAIRS = [("v8s_cot_bb", "v8s_vanilla"), ("v8s_cbam_neck_cot", "v8s_vanilla"), ("yolo11s", "v8s_vanilla"),
         ("v8s_cot_bb", "yolo11s"), ("v8s_cbam_neck_cot", "yolo11s"), ("v8s_cbam_neck_cot", "v8s_cot_bb")]
SEEDS, N_BOOT, SEED = range(5), 1000, 0


def model_of(run):
    return run.rsplit("_s", 1)[0]


gt, sidx, names = ev.load_gt("gt/gt_zerowaste_test.json")
n_img, n_cls = len(sidx), len(names)
runs = [f"{m}_s{s}" for m in MODELS for s in SEEDS]
M = {r: ev.match_run(gt, ev.load_dt(f"runs/{r}_test/predictions.json", sidx), n_img, n_cls) for r in runs}
full = {r: ev.run_metrics(M[r]) for r in runs}
pd.DataFrame([{"run": r, "model": model_of(r), "seed": int(r.rsplit("_s", 1)[1]),
               "mAP50": round(100 * full[r]["map50"], 2), "mAP50_95": round(100 * full[r]["map"], 2)} for r in runs]
             ).to_csv("zerowaste_reevaluation_coco_5seeds.csv", index=False)

# paired bootstrap on the 929 test images (1,000 draws), image level and two-level (seeds then images)
B, _ = ev.bootstrap(M, runs, model_of, MODELS, n_img, n_boot=N_BOOT, seed=SEED)
point = {m: {k: np.mean([full[r][k] for r in runs if model_of(r) == m]) for k in ("map50", "map")} for m in MODELS}
rows = []
for a, b in PAIRS:
    for k, name in (("map50", "mAP50"), ("map", "mAP50-95")):
        rec = {"comparison": f"{a} - {b}", "metric": name, "seeds": len(SEEDS),
               "diff": round(100 * (point[a][k] - point[b][k]), 2)}
        for lvl in ("img", "2niv"):
            d = 100 * (B[lvl][a][k] - B[lvl][b][k])
            lo, hi = np.percentile(d, [2.5, 97.5])
            rec[f"ci_{lvl}_lo"], rec[f"ci_{lvl}_hi"] = round(lo, 1), round(hi, 1)
        rows.append(rec)
pd.DataFrame(rows).to_csv("zerowaste_comparaisons_bootstrap_5seeds.csv", index=False)
print("written: zerowaste_reevaluation_coco_5seeds.csv, zerowaste_comparaisons_bootstrap_5seeds.csv")
