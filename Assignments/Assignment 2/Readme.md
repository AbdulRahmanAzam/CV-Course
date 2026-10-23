# Assignment 2: UPAR Challenge 2027 (RWS @ WACV 2027)

We entered all 3 tracks of the [UPAR Challenge 2027](https://github.com/speckean/UPAR-Challenge-2027) on Codabench.

## Profile and ranking

- **Codabench username:** `abdulrahmanazam` ([profile](https://www.codabench.org/profiles/user/abdulrahmanazam/))

| Track | Task | Codabench | Metric | Our score | Our rank |
|---|---|---|---|---|---|
| T1 | Pedestrian Attribute Recognition (40 attributes) | [18180](https://www.codabench.org/competitions/18180/) | Challenge_Avg (mA + F1) | _TBD_ | _TBD_ |
| T2 | Attribute-based Person Retrieval | [18196](https://www.codabench.org/competitions/18196/) | mADM | _TBD_ | _TBD_ |
| T3 | 2D Human Pose Estimation | [18273](https://www.codabench.org/competitions/18273/) | COCO keypoint AP | _TBD_ | _TBD_ |

## Techniques

**T1: attribute recognition**
- Backbone: CLIP ViT-B/16 at 256×128 input. We also tried CLIP ViT-L/14 (OpenAI and LAION) ensembles.
- Head: class-token features plus averaged patch features, then a 40-way linear layer.
- Training: weighted BCE with label smoothing, EMA weights, and layer-wise LR decay, on train + val.
- Inference: flip TTA in fp16, which stays under the 300 s limit.
- Calibration: one bias per attribute, tuned on val. Cross-dataset check (tune on 2 datasets, test on the 3rd): 0.872 → 0.885.

**T2: person retrieval**
- Reuses the T1 model.
- Calibrated probabilities are ranked with a likelihood (NLL) distance instead of the baseline L1 distance.
- Val mADM: 0.699 → 0.740.

**T3: pose estimation**
- Model: ViTPose+-Large with the COCO expert folded into the main layers. We also tried ViTPose+-Huge.
- Fine-tuned on UPAR-Pose, including PETA. PETA's pose file mislabels its images as PA100k paths, so we fixed the paths.
- Low-resolution augmentation, flip TTA, DARK decoding, and a per-person confidence score.
- Val AP: 0.689 out of the box → 0.956 after fine-tuning.

## Files

```
code/       final scripts
  par_model.py, par_infer.py, par_metrics.py   T1/T2 model, inference, metrics
  t1_train.py, t12_calib.py                    T1 training + bias/temperature calibration
  t1_run.py, t2_run.py                         Codabench run.py for T1 / T2
  t3_train.py, t3_infer.py, vitpose.py         T3 ViTPose fine-tuning + inference
  t3_run.py                                    Codabench run.py for T3
  pack.py                                      builds and smoke-tests submission zips
  modal_t1.py, setup.sh                        cloud training setup (Modal / Colab)
notebooks/  Kaggle / Colab notebooks used for training and timing tests
RESEARCH.md challenge rules, deadlines and plan
```

## Run

Use a cloud GPU (Kaggle T4×2 / Colab / Modal). The data comes from the official starter kit.

```bash
python code/t1_train.py --data DATA --ann ANN --out out/t1 --arch clip-b16 --trainval
python code/pack.py t1 --weights out/t1/ema.pt --calib out/t1/calib.json
python code/t3_train.py --data T3DATA --anns train_upar_all.json train_peta.json --out out/t3
python code/pack.py t3 --weights out/t3/best.pt
```

Each zip from `pack.py` is uploaded on the track's Codabench **Participate → Submit** page.
