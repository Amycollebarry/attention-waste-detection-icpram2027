# Attention Modules for Waste Detection (ICPRAM 2027)

Code, training protocol and results of the paper:

> Amy Collé Barry, Chérif Diallo and Zeynab Thiam.
> **Attention Modules for Waste Detection: A Controlled Ablation of CBAM and CoT Blocks in YOLOv8 on ZeroWaste-f.**
> International Conference on Pattern Recognition Applications and Methods (ICPRAM 2027), SciTePress.

The paper measures whether two existing attention modules, CBAM and CoT, improve YOLOv8s on the ZeroWaste-f
benchmark, for which classes, and whether the effect depends on where the module is placed:

- each module is added as a residual branch `y = B(x) + γ·A(B(x))` with `γ = 0` at initialization, so the network
  starts exactly as the COCO-pretrained YOLOv8s;
- all models share one training protocol and three seeds, and are compared with retrained YOLO11s and YOLOv10s;
- uncertainty is estimated with a paired bootstrap over the test images, and with a two-level bootstrap
  (seeds, then images) on SortWaste;
- the best placement is then tested, without any tuning, on a second industrial dataset, SortWaste.

## Main results

ZeroWaste-f, test split (929 images), mean ± standard deviation over three seeds:

| Model | mAP50 (%) | mAP50-95 (%) | Params (M) | GFLOPs |
|---|---|---|---|---|
| YOLOv8s | 39.2 ± 0.5 | 28.0 ± 0.6 | 11.14 | 28.7 |
| YOLOv8s + CoT in the backbone (A) | 41.8 ± 0.4 | 30.4 ± 0.1 | 13.06 | 31.9 |
| YOLOv8s + CBAM and CoT in the neck (D, DSYOLO-Trash configuration) | 41.4 ± 1.8 | 30.3 ± 1.5 | 13.10 | 32.0 |
| YOLO11s | 41.6 ± 0.6 | 30.1 ± 0.3 | 9.43 | 21.7 |

The paper gives all ten models, per-class AP, confusion matrices and confidence intervals.

SortWaste, test split (776 images), same protocol, no tuning:

| Model | mAP50 (%) | mAP50-95 (%) |
|---|---|---|
| YOLOv8s | 47.8 ± 1.9 | 36.2 ± 1.3 |
| YOLOv8s + CoT in the backbone (A) | 48.9 ± 2.3 | 37.4 ± 2.0 |
| YOLO11s | 48.5 ± 1.6 | 36.8 ± 1.4 |

On SortWaste, the gain of A is smaller and not consistent across seeds (two-level 95 % CI of the mAP50 gain:
[−1.8, 3.8]).

## Repository structure

```
attention_modules.py          CBAM, CoT and the zero-initialized residual wrapper; make_trainer(variant)
requirements.txt              pinned Ultralytics version used for every run (8.4.163)
data/prepare_zerowaste.py     ZeroWaste-f COCO annotations -> YOLO labels + data.yaml
notebooks/
  train_zerowaste_kaggle.ipynb  training + test evaluation on ZeroWaste-f (Kaggle, T4 GPU)
  train_sortwaste_kaggle.ipynb  same for SortWaste (downloads the dataset)
evaluation/
  eval_lib.py, eval_lib_sw.py   COCO-style box evaluation and bootstrap (ZeroWaste-f, any COCO ground truth)
  analyse_zerowaste.py          re-evaluation, AP by object size, paired bootstrap (ZeroWaste-f)
  confusion_zerowaste.py        confusion matrices (IoU >= 0.5, confidence >= 0.25)
  attention_contribution.py     relative size of the attention branch, ||γ·A(B(x))|| / ||B(x)||
  analyse_sortwaste.py          SortWaste summary, image-level and two-level bootstrap, confusions
figures/
  fig1_architecture.tex         TikZ body of Figure 1
  fig2_confusion.py             Figure 2 (confusion matrices)
  fig3_qualitative.py           Figure 3 (qualitative examples), images chosen by the rule in fig3_selection.json
results/
  zerowaste/runs/               one CSV per training session, one row per run
  zerowaste/analysis/           outputs of the evaluation scripts on ZeroWaste-f
  sortwaste/                    per-run CSVs and analysis outputs on SortWaste
docs/protocol.md              training protocol, hyperparameters and statistical analysis
```

File and column names in `results/` are partly in French: `resultats` = results, `modele` = model, `statut` = status,
`duree_h` = training time (hours), `derniere_epoch` = last epoch, `vraie_classe` = true class, `couche` = layer,
`IC95` = 95 % confidence interval, `2niv` / `deux_niveaux` = two-level bootstrap, `taille` = object size.

## Installation

```bash
pip install -r requirements.txt   # Ultralytics 8.4.163 (with PyTorch) and the evaluation packages
```

## Datasets

- **ZeroWaste-f** (Bashkirova et al., CVPR 2022): `zerowaste-f-final.zip` on [Zenodo](https://zenodo.org/records/6412647).
  Official splits: 3,002 / 572 / 929 images, four classes (cardboard, soft plastic, rigid plastic, metal).
  `python data/prepare_zerowaste.py --src <zerowaste-f-final> --dst zw_yolo` converts it to the YOLO format.
- **SortWaste** (Inácio et al., 2026): [sortwaste.di.ubi.pt](https://sortwaste.di.ubi.pt). Official splits:
  3,705 / 780 / 776 images, eight classes. The SortWaste notebook downloads it.

Each dataset keeps its own license; they are not redistributed here.

## Training

Both notebooks run on Kaggle with a T4 GPU and Internet enabled. Set `RUN_PLAN` in the configuration cell, then
*Save & Run All*. For ZeroWaste-f, attach the converted dataset (`zw_yolo.zip`) as an input; without it, the
notebook downloads ZeroWaste-f from Zenodo and converts it.

| Key | Model |
|---|---|
| `v8s_vanilla` | YOLOv8s |
| `v8s_cbam` | + CBAM in the backbone (layers 4, 6, 8) |
| `v8s_cot` | + CoT in the neck, before the detection head (layers 15, 18, 21) |
| `v8s_cbam_cot` | + both |
| `v8s_cot_bb` | + CoT in the backbone (layers 4, 6, 8): placement A |
| `v8s_cot_p5` | + CoT after the SPPF (layer 9): placement B |
| `v8s_cbam_neck` | + CBAM in the neck, on the backbone features before fusion: placement C |
| `v8s_cbam_neck_cot` | + CBAM in the neck and CoT before the head: placement D (DSYOLO-Trash) |
| `yolo11s`, `yolov10s` | retrained baselines |

Common protocol: COCO-pretrained weights, 40 epochs, image size 640, batch 16, early stopping with patience 15,
optimizer `auto`, deterministic mode, seeds 0, 1 and 2. Each session writes `resultats_<date>.csv` (one row per
run) and `runs_<date>.zip` (best weights and test predictions).

To use a module in your own training:

```python
from ultralytics import YOLO
from attention_modules import make_trainer

model = YOLO("yolov8s.pt")
model.train(data="data.yaml", trainer=make_trainer("cot_bb"), epochs=40, imgsz=640, batch=16,
            patience=15, seed=0, deterministic=True)
```

## Evaluation and statistics

Run the scripts from the repository root, with:

- `gt/test_labels.json`: the ZeroWaste-f test annotations (the dataset's own COCO `labels.json`);
- `gt/gt_sortwaste_test.json`: the SortWaste test annotations, written by the SortWaste notebook;
- `runs/<run>_test/predictions.json`: the test predictions of each run.

```bash
python evaluation/analyse_zerowaste.py     # COCO-style metrics, AP by size, paired bootstrap (1,000 draws)
python evaluation/confusion_zerowaste.py   # confusion matrices
python evaluation/analyse_sortwaste.py     # SortWaste: summary, image-level and two-level bootstrap, confusions
python figures/fig2_confusion.py results/zerowaste/analysis/matrices_confusion.csv fig2_confusion.pdf
```

The COCO-style evaluation (101-point interpolation, 10 IoU thresholds, 100 detections per image and per class)
reproduces the Ultralytics values within 0.2 mAP points.

## Trained models and predictions

The weights and test predictions of all runs are too large for the repository itself; they will be attached to a
release of this repository.

## License

AGPL-3.0 (see `LICENSE`), because this code builds on [Ultralytics](https://github.com/ultralytics/ultralytics),
which is distributed under AGPL-3.0.

## Citation

```bibtex
@inproceedings{barry2027attention,
  author    = {Barry, Amy Coll{\'e} and Diallo, Ch{\'e}rif and Thiam, Zeynab},
  title     = {Attention Modules for Waste Detection: A Controlled Ablation of {CBAM} and {CoT} Blocks in {YOLOv8} on {ZeroWaste-f}},
  booktitle = {Proceedings of the International Conference on Pattern Recognition Applications and Methods (ICPRAM)},
  publisher = {SciTePress},
  year      = {2027}
}
```

## Acknowledgements

ZeroWaste: Bashkirova et al., *ZeroWaste Dataset: Towards Deformable Object Segmentation in Cluttered Scenes*,
CVPR 2022. SortWaste: Inácio, Proença and Neves, *SortWaste: A Densely Annotated Dataset for Object Detection in
Industrial Waste Sorting*, arXiv:2601.02299, 2026. Detectors and training code: Ultralytics.
