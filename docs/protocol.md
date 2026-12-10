# Training protocol

The protocol is **fixed and identical for every compared model** (YOLOv8s, YOLO11s, YOLOv10s and all the YOLOv8s
variants with attention). Only the model and the seed change from one run to another.

## Dataset

- **Source**: ZeroWaste-f (Bashkirova et al., CVPR 2022), official Zenodo archive
  (`zerowaste-f-final.zip`, md5 `e26e31a58080bca6782dca0e56074c5d`).
- **Splits**: official and unchanged, 3,002 train / 572 val / 929 test images (4,503 in total).
- **Format**: COCO annotations (segmentation) converted to YOLO boxes with `data/prepare_zerowaste.py`
  (bounding box of the polygon when `bbox` is missing).
- **Classes** (fixed order): `0 cardboard`, `1 soft_plastic`, `2 rigid_plastic`, `3 metal`.
- **No class rebalancing**: the training split is used as is, for every model; the validation and test splits are
  untouched.

The SortWaste transfer test uses the same protocol on the official SortWaste splits (3,705 / 780 / 776 images,
8 classes), without any tuning.

## Models and weights

- **Base**: YOLOv8s (`yolov8s.pt`, COCO-pretrained weights, Ultralytics).
- **Baselines**: YOLO11s (`yolo11s.pt`) and YOLOv10s (`yolov10s.pt`, NeurIPS 2024), COCO-pretrained and retrained
  under the same protocol.
- **Attention variants** (`attention_modules.py`):
  - the COCO weights are loaded exactly as for the vanilla model, then C2f blocks are wrapped **at the same index**:
    `y = B(x) + γ·A(B(x))`, with **γ initialized to 0**, so each variant starts identical to the pretrained
    YOLOv8s (checked: output difference = 0);
  - CBAM (Woo et al., 2018), original version with average and max pooling, r = 16, 7×7 spatial kernel;
  - CoT (Li et al., TPAMI 2023), k = 3, with local aggregation by `unfold` and attention weights normalized by a
    softmax over the 3×3 neighbourhood.

| Key | Placement (Ultralytics layer indices) |
|---|---|
| `v8s_cbam` | CBAM on the backbone C2f outputs, layers 4, 6, 8 (P3, P4, P5) |
| `v8s_cot` | CoT on the neck C2f outputs, layers 15, 18, 21, just before the Detect head |
| `v8s_cbam_cot` | both of the above |
| `v8s_cot_bb` (A) | CoT on the backbone C2f outputs, layers 4, 6, 8 (same points as CBAM) |
| `v8s_cot_p5` (B) | a single CoT after SPPF, layer 9 (like the C2PSA block of YOLO11) |
| `v8s_cbam_neck` (C) | CBAM in the neck, on the backbone features just before fusion: lateral inputs of Concat 11 (P4, from layer 6) and Concat 14 (P3, from layer 4), and the SPPF output (layer 9, P5); the internal path of the backbone is unchanged |
| `v8s_cbam_neck_cot` (D) | C + CoT at layers 15, 18, 21: the DSYOLO-Trash configuration (Ma et al., 2024) transposed to YOLOv8s |

Every placement is reported, whatever its result.

## Training hyperparameters

| Parameter | Value |
|---|---|
| Image size (`imgsz`) | 640 px |
| Batch size | 16 |
| Epochs (maximum) | 40 |
| Early stopping (`patience`) | 15 (no improvement of the validation mAP50-95 for 15 epochs) |
| Optimizer | `auto` (Ultralytics selects AdamW, lr0 = 0.00125, momentum = 0.9) |
| Seeds | 0, 1, 2 (one complete run per seed, same hyperparameters); also 3 and 4 for YOLOv8s, A, D and YOLO11s on ZeroWaste-f, and for YOLOv8s, A and YOLO11s on SortWaste |
| Deterministic mode | on |
| Image cache | `disk` |
| Data-loading workers | 4 (no effect on the results) |
| Pretrained weights | COCO, for every model |

## Augmentations

Default Ultralytics augmentations, identical for every model and unchanged:

- Mosaic (turned off for the last 10 epochs, `close_mosaic=10`)
- HSV: h = 0.015, s = 0.7, v = 0.4
- Horizontal flip: p = 0.5 (no vertical flip)
- Translation: 0.1, scale: 0.5
- Albumentations: Blur, MedianBlur, ToGray, CLAHE (p = 0.01 each)

## Hardware and software

- **GPU**: NVIDIA Tesla T4 (Kaggle Notebooks).
- **Framework**: Ultralytics **8.4.163**, pinned in the notebooks (`ULTRA_VERSION`) and in `requirements.txt`.

## Reported metrics

- mAP50 and mAP50-95 (overall and per class); precision and recall are also recorded.
- Number of parameters, GFLOPs and inference latency (ms/image, batch 1), measured on the seed-0 run of each model.
- Always computed **on the test split**, with the best checkpoint (`best.pt`, selected on the validation split).
- Mean ± standard deviation over the seeds of each model.

## Statistical analysis

- The test predictions are re-evaluated with a COCO-style evaluation (101-point interpolation, 10 IoU thresholds,
  100 detections per image and per class), in `evaluation/`.
- 95 % confidence intervals of the differences between models come from a paired bootstrap over the test images
  (1,000 draws, the same draws for every model). For the five-seed comparisons on ZeroWaste-f and on SortWaste, a
  two-level bootstrap (seeds, then images) is also used, so that the intervals reflect training variability.
- Confusion matrices are computed at IoU ≥ 0.5 and confidence ≥ 0.25.
