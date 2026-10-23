# UPAR Challenge 2027 (RWS @ WACV 2027) — research brief

Researched 2026-10-20. Sources: Codabench API (competitions 18180/18196/18273), starter kits, UPAR 2024 challenge report, C2T-Net paper.

## Hard deadlines
| What | When | PKT (UTC+5) |
|---|---|---|
| Codabench phase closes (all 3 tracks) | **2026-10-22 12:00 UTC** | **Oct 22, 17:00** |
| Paper (optional, OpenReview, WACV format) | Oct 23 AoE | Oct 24 ~17:00 |
| Code + fact sheet → upar.challenge@gmail.com | Oct 26 AoE | Oct 27 ~17:00 |

- 3 submissions/day/track. **Latest submission counts, not best**, so never end on an experiment.
- Code submission: zip containing `run.py` + `metadata.yaml` + weights. Docker `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime`, no network, A10 24GB GPU.
- Time limit: T1/T2 **300 s** per run (so the model must be fast), T3 **7200 s**.

## Rules that can get you disqualified
- T1/T2: train only on the provided UPAR train/val data (val may be used for training). ImageNet / generic foundation models / VLMs (CLIP, DINOv2, EVA) are OK. **No PAR-trained checkpoints and no external PAR data.**
- T3: pretraining **only on COCO / PoseTrack18**. No other foundation models (so no DINOv2/CLIP backbones). The organizer baseline uses ViTPose+ small.
- Any use of test images is forbidden (pseudo-labels, tuning). Routing by test directory name is forbidden too (T1).
- The top 3 must open-source their code. The top teams must submit training code that reproduces the result.

## Track 1 — Pedestrian Attribute Recognition (40 binary attributes)
- Data: Market1501 + PA100k + PETA. Train 97,669 images, val 33,407. The test domain is unseen (in 2024 it was MEVID).
- Metric: `Challenge_Avg` = harmonic mean of label-based mA and instance F1. Threshold fixed at 0.5. Each dataset is scored separately and then averaged.
- Leaderboard right now (50 entries): #1 0.8021, **#10 = 0.7976**, #20 0.7934. Very tight, so a ~0.800 score is needed to sit in the top 10 by Oct 22.
- What 2024 taught us:
  - Big transformers won: C2T-Net used ViT-L (EVA) + Swin-B, 256×128 input, BCE, flip/crop augmentation.
  - DS used EffNetV2-L with per-attribute heads, balanced label-smoothed loss, SWA and heavy Albumentations. It had the best mA but weak F1.
  - Shared-feature models give better instance F1, while per-attribute balancing gives better mA. The metric needs both.
  - Since the 0.5 threshold is fixed, a per-attribute threshold search on val gets folded into the logits by shifting the bias, which turns it into calibration.

## Track 2 — Attribute-based Person Retrieval
- Same images and attributes. Queries are full 40-bit vectors, and the gallery is ranked per query.
- Metric: **mADM** (an AP-style metric that also credits near-miss attribute matches).
- Leaderboard: top ≈ 0.70, **#10 ≈ 0.665**.
- Lessons: in 2023 and 2024 nobody beat the simple baseline. Overconfident models wreck the ranking, so **calibration matters more than accuracy**. Recommended approach (Specker ICIP 2021): calibrated probabilities with a weighted, distribution-based distance, plus temperature scaling fit on val.
- The T1 model is reused for T2, so one training run serves both tracks.

## Track 3 — 2D Human Pose Estimation (PoseTrack18 17-keypoint format, ears ignored)
- Top-down with GT boxes given. Metric: COCO keypoint AP (OKS), mean over 4 hidden subsets. Per-person score matters.
- Leaderboard: top 0.9082, **#10 ≈ 0.904**, #20 0.897. Ultra-tight.
- Starter: ViTPose+ small exported to TorchScript. Train annotations: `train_upar_all.json` (Market/PA100k/PETA crops).
- Levers: a larger ViTPose (B/L/H COCO checkpoints) fine-tuned on UPAR-Pose, flip test-time augmentation, box padding/scale tuning, a better per-person score (mean of keypoint maxima), and DARK/UDP decoding. The 7200 s limit allows a big model plus TTA.

## Compute reality
- Local GPU: RTX 3050 Laptop, 4 GB. Fine for inference tests, too slow for ViT-L training in 40 h.
- Need: Kaggle (T4×2 / P100, 30 h/week free), Colab, or Modal (credits are limited).

## Plan (priority = expected rank gain per hour)
1. Register all 3 tracks. Download data (gdown Market + PA100k, Dropbox PETA).
2. **T3 first (quickest win):** fine-tune ViTPose-B/L on UPAR-Pose, add flip TTA, submit. Run it on the cloud in parallel with step 3.
3. **T1:** fine-tune a strong ImageNet/CLIP backbone (ConvNeXt-B / EVA02 / CLIP ViT-B/16) at 256×128 on train+val. Use balanced BCE with label smoothing and EMA, then per-attribute bias calibration on held-out val. Keep inference under 300 s (fp16, batch 128).
4. **T2:** reuse the T1 model. Temperature-scale it and use an L1 distance on calibrated probabilities. Tune the distance weighting on the val queries.
5. Keep the last submission of each track = the best validated model.
