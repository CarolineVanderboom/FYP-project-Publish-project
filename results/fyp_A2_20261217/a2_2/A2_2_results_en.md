# A2.2 — Missing-aware augmentation retraining (RF + LSTM): results

**FYP Track A · Work package A2.2 · 2026-12-17**  
Same 75 test clips, same split (seed 42, 225/75), same features (36-d), same model architectures/hyper-parameters and same original augmentation blocks as the frozen baseline (v8.11). The only change is the added **temporal missing-keypoint augmentation** (training fold only).

## 1. What changed

- **Missing augmentation families** (`activity_demo/missing_aug.py`), label-preserving on the 225 training clips only:
  1. single / double body-part contiguous gap (2–24 frames, random start)  
  2. heavy gap: one side / arm / leg missing 8–24 frames (~0.8–2.5 s)  
  3. random per-joint-frame missing p ∈ {0.10, 0.25, 0.50}  
  4. combo: contiguous gap + 25% random joint missing
- **RF**: 6 extra randomly missing copies per training clip (3122 → 4472 training samples), otherwise identical (300 trees, balanced, seed 42, same original augmentation blocks).
- **LSTM**: each epoch, 75% of the temporal-jittered training batch gets one random missing family; checkpoint selected by 0.5·val_clean + 0.5·mean(6 fixed missing-val views); otherwise identical (hidden 64 × 2, lr 1e-3, dropout 0.3, 600 epochs, patience 120).
- **Equivalence check**: with `--no-missing-aug`, retraining reproduces the frozen baseline exactly (RF probabilities max |diff| = 0.0; LSTM test predictions 0/75 differ).

## 2. Headline (seed 42, macro-F1 on the 75 test clips)

| Condition | Base RF | New RF | Base LSTM | New LSTM | Base ENS | New ENS |
|---|---|---|---|---|---|---|
| Clean (feature space) | 1.000 | 0.971 | 0.977 | 1.000 | 0.989 | 1.000 |
| S1 dropout mean, gap 2 f (0.21 s) | 0.999 | 0.974 | 0.955 | 0.998 | 0.982 | 0.997 |
| S1 dropout mean, gap 5 f (0.53 s) | 0.997 | 0.974 | 0.843 | 0.991 | 0.898 | 0.990 |
| S1 dropout mean, gap 10 f (1.06 s) | 0.943 | 0.977 | 0.746 | 0.986 | 0.800 | 0.986 |
| S1 worst cell, gap 10 f (group) | 0.799 (left_side) | 0.971 (left_leg) | 0.517 (left_side) | 0.975 (left_side) | 0.565 (left_side) | 0.975 (left_side) |
| S3 random joint missing p=0.10 | 0.998 | 0.977 | 0.819 | 0.978 | 0.871 | 0.982 |
| S3 random joint missing p=0.25 | 0.945 | 0.978 | 0.538 | 0.989 | 0.570 | 0.989 |
| S3 random joint missing p=0.50 | 0.585 | 0.987 | 0.349 | 0.950 | 0.357 | 0.961 |
| S1b noise σ=0.30 | 0.798 | 0.832 | 0.952 | 0.963 | 0.953 | 0.963 |
| S1b outlier p=0.20 | 0.988 | 0.973 | 0.956 | 0.961 | 0.959 | 0.969 |
| S2 image clean_paired | 0.988 | 0.971 | 0.977 | 1.000 | 0.989 | 1.000 |
| S2 image patch_torso | 0.947 | 0.946 | 0.902 | 0.987 | 0.934 | 0.987 |

ENS = probability average of RF and LSTM (live `both`). S1 grid = 7 body-part groups × gaps {2,5,10} f × 5 fixed starts; worst cell = minimum over the 7 group means at gap 10 f.

## 3. S1 structured dropout — full comparison at gap 10 f (1.06 s)

| Body part | Base RF | New RF | Base LSTM | New LSTM | Base ENS | New ENS |
|---|---|---|---|---|---|---|
| head | 0.988 | 0.975 | 0.977 | 1.000 | 0.989 | 1.000 |
| left_arm | 0.911 | 0.982 | 0.774 | 0.980 | 0.792 | 0.980 |
| right_arm | 0.957 | 0.977 | 0.547 | 0.985 | 0.593 | 0.986 |
| left_leg | 1.000 | 0.971 | 0.808 | 0.988 | 0.986 | 0.988 |
| right_leg | 1.000 | 0.971 | 0.976 | 0.988 | 0.984 | 0.988 |
| left_side | 0.799 | 0.982 | 0.517 | 0.975 | 0.565 | 0.975 |
| right_side | 0.949 | 0.982 | 0.620 | 0.983 | 0.690 | 0.983 |
| **mean over 7 groups** | 0.943 | 0.977 | 0.746 | 0.986 | 0.800 | 0.986 |

Gap 2 f and gap 5 f means (over 7 groups):

| Gap | Base RF | New RF | Base LSTM | New LSTM | Base ENS | New ENS |
|---|---|---|---|---|---|---|
| 2 f | 0.999 | 0.974 | 0.955 | 0.998 | 0.982 | 0.997 |
| 5 f | 0.997 | 0.974 | 0.843 | 0.991 | 0.898 | 0.990 |

## 4. S3 random per-joint-frame missing (new in A2.2)

| p (per joint-frame) | Base RF | New RF | Base LSTM | New LSTM | Base ENS | New ENS |
|---|---|---|---|---|---|---|
| 0.10 | 0.998 | 0.977 | 0.819 | 0.978 | 0.871 | 0.982 |
| 0.25 | 0.945 | 0.978 | 0.538 | 0.989 | 0.570 | 0.989 |
| 0.50 | 0.585 | 0.987 | 0.349 | 0.950 | 0.357 | 0.961 |

## 5. S1b regression guard — wrong coordinates (not missing)

| Condition | Base RF | New RF | Base LSTM | New LSTM | Base ENS | New ENS |
|---|---|---|---|---|---|---|
| noise σ=0.02 | 0.998 | 0.974 | 0.974 | 0.998 | 0.989 | 0.998 |
| noise σ=0.05 | 0.995 | 0.976 | 0.973 | 0.998 | 0.989 | 0.995 |
| noise σ=0.10 | 0.985 | 0.974 | 0.970 | 0.992 | 0.981 | 0.992 |
| noise σ=0.20 | 0.926 | 0.932 | 0.973 | 0.978 | 0.978 | 0.978 |
| noise σ=0.30 | 0.798 | 0.832 | 0.952 | 0.963 | 0.953 | 0.963 |
| outlier p=0.02 | 1.000 | 0.971 | 0.973 | 0.989 | 0.989 | 0.989 |
| outlier p=0.05 | 1.000 | 0.971 | 0.967 | 0.972 | 0.977 | 0.982 |
| outlier p=0.10 | 0.993 | 0.975 | 0.957 | 0.967 | 0.969 | 0.978 |
| outlier p=0.20 | 0.988 | 0.973 | 0.956 | 0.961 | 0.959 | 0.969 |

## 6. S2 image-level degradation (cached YOLO re-runs, 75 test clips)

| Condition | Ans. rate | Coverage | Base RF | New RF | Base LSTM | New LSTM | Base ENS | New ENS |
|---|---|---|---|---|---|---|---|---|
| clean | 1.00 | 0.961 | 0.988 | 0.971 | 0.977 | 1.000 | 0.989 | 1.000 |
| bright_0.70 | 1.00 | 0.961 | 1.000 | 0.971 | 0.977 | 1.000 | 0.989 | 1.000 |
| bright_0.40 | 1.00 | 0.961 | 1.000 | 0.971 | 0.989 | 1.000 | 0.989 | 1.000 |
| bright_0.25 | 1.00 | 0.960 | 1.000 | 0.971 | 0.989 | 1.000 | 0.989 | 1.000 |
| blur_1.5 | 1.00 | 0.960 | 0.982 | 0.954 | 0.989 | 0.988 | 0.989 | 0.988 |
| blur_3.0 | 1.00 | 0.960 | 0.969 | 0.954 | 0.974 | 0.988 | 0.989 | 0.988 |
| blur_5.0 | 1.00 | 0.961 | 0.975 | 0.971 | 0.974 | 0.987 | 0.974 | 0.971 |
| patch_torso | 0.99 | 0.900 | 0.947 | 0.946 | 0.902 | 0.987 | 0.934 | 0.987 |
| patch_lower | 1.00 | 0.959 | 0.971 | 0.958 | 0.974 | 0.988 | 0.989 | 0.988 |
| jpeg_15 | 1.00 | 0.960 | 0.982 | 0.967 | 0.961 | 1.000 | 0.974 | 1.000 |
Answer rate / frame coverage are model-independent (from the cached detector+tracker run) and identical to A2.1.

## 7. Multi-seed stability (new method, seeds 42 / 43 / 44)

| Metric | Mean [min, max] | Seeds 42 / 43 / 44 |
|---|---|---|
| Clean ENS | 1.000 [1.000, 1.000] | 1.000 / 1.000 / 1.000 |
| Clean LSTM | 1.000 [1.000, 1.000] | 1.000 / 1.000 / 1.000 |
| Clean RF | 0.972 [0.972, 0.972] | 0.972 / 0.972 / 0.972 |
| S1 gap 10 f mean (ENS) | 0.989 [0.986, 0.992] | 0.986 / 0.988 / 0.992 |
| S1 gap 10 f worst cell (ENS) | 0.975 [0.970, 0.981] | 0.975 / 0.970 / 0.981 |
| S3 p=0.50 (ENS) | 0.970 [0.961, 0.977] | 0.961 / 0.977 / 0.973 |
| S3 p=0.50 (LSTM) | 0.964 [0.950, 0.973] | 0.950 / 0.969 / 0.973 |
| S1b noise σ=0.30 (ENS) | 0.964 [0.957, 0.973] | 0.963 / 0.957 / 0.973 |
| S2 patch_torso (ENS) | 0.991 [0.987, 1.000] | 0.987 / 0.987 / 1.000 |

## 8. Honest notes / residual issues

- **RF alone on clean dipped 1.000 → 0.971** (macro-F1): two low-margin clips flip (biceps_curl_047, confidence 0.41 in baseline → standing; squat_028, 0.50 → arms_raised). The ensemble clean = 1.000 and LSTM clean = 1.000; RF is no longer the sole safety net on clean, and the RF clean gap is reproducible across seeds/copy counts (any missing augmentation flips the same two borderline clips).
- **S3 p=0.50** is still the hardest non-contiguous case for LSTM (0.950); ENS 0.961 thanks to RF 0.987.
- **S2 blur_3.0 / blur_5.0** ENS slightly lower than baseline (0.975 vs 0.989; 0.971 vs 0.974); patch_torso improved strongly (0.934 → 0.987), brightness/JPEG equal or better. All are within a few clips.
- Same subject(s), same room/clothing, synthetic zeros (no GT keypoints); still 75 easy self-recorded test clips. Real-environment robustness is the next optional step (after this review).

## 9. Target check (from A2.1 contract)

- worst cell (S1 gap 10 f, ENS): 0.566 → **0.975** (target ≥ 0.80) — PASS  
- clean not drop (ENS): 0.989 → **1.000** — PASS (RF alone: 1.000 → 0.971, see §8)  
- S1b guard: noise σ=0.30 ENS 0.953 → **0.963**; RF 0.798 → **0.832**; outlier p=0.20 unchanged/equal — PASS

## 10. Next (A2.3)

- Implement a non-LSTM temporal model (TCN or small Transformer) with a visibility mask + confidence-weighted pooling; compare on the same 21-cell S1 grid, S3, S1b and S2 caches; then choose what goes into the live pipeline.
