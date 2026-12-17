# A2.3 — Non-LSTM temporal models with explicit visibility mask: results

**FYP Track A · Work package A2.3 · 2026-12-17**  
Same 75 test clips, same split (seed 42, 225/75), same 36-d features and same training protocol as A2.2 (base augmentation blocks, temporal jitter, per-epoch missing augmentation p_miss=0.75, early-stopping criterion 0.5·val_clean + 0.5·mean(6 fixed missing views), patience 120, 600 epochs, class-weighted CE, Adam lr 1e-3, seeds 42/43/44). Only the architecture family and the explicit visibility-mask input differ.

## 1. Models (all consume the same 24×36 input)

- **Visibility mask**: per joint j and frame t, mask = (|x|+|y| > 1e-6), since missing joints are zeroed by convention. Mask is appended as 17 extra input channels (36+17=53) and also used for masked mean pooling (frames with all joints missing are excluded); the Transformer additionally receives an all-missing frame as `key_padding_mask`.
- **LSTM+mask** (ablation): A2.2 LSTM (hidden 64 × 2) + mask input + masked pooling; 64134 params (A2.2 LSTM: 59782).
- **TCN+mask**: input projection + 4 residual dilated-conv blocks (kernel 3, dilation 1/2/4/8, receptive field 31 ≥ 24 frames) + masked mean pool; 102662 params.
- **Transformer+mask**: linear projection + learned positional embedding + 2 encoder layers (d_model 64, nhead 4, ffn 128, pre-norm, dropout 0.3) + masked mean pool; 72454 params.

## 2. Single-model comparison (seed 42, macro-F1 on 75 test clips)

| Condition | Base RF | Base LSTM | Base ENS | A2.2 RF | A2.2 LSTM | A2.2 ENS | LSTM+mask | TCN+mask | Transformer+mask |
|---|---|---|---|---|---|---|---|---|---|
| Clean | 1.000 | 0.977 | 0.989 | 0.971 | 1.000 | 1.000 | 1.000 | 1.000 | 0.988 |
| S1 dropout mean, gap 2 f (0.21 s) | 0.999 | 0.955 | 0.982 | 0.974 | 0.998 | 0.997 | 1.000 | 1.000 | 0.987 |
| S1 dropout mean, gap 5 f (0.53 s) | 0.997 | 0.843 | 0.898 | 0.974 | 0.991 | 0.990 | 0.999 | 1.000 | 0.984 |
| S1 dropout mean, gap 10 f (1.06 s) | 0.943 | 0.746 | 0.800 | 0.977 | 0.986 | 0.986 | 0.999 | 0.995 | 0.984 |
| S1 worst cell, gap 10 f (group) | 0.799 (left_side) | 0.517 (left_side) | 0.565 (left_side) | 0.971 (left_leg) | 0.975 (left_side) | 0.975 (left_side) | 0.993 (left_side) | 0.986 (left_arm) | 0.979 (right_side) |
| S3 random joint missing p=0.10 | 0.998 | 0.819 | 0.871 | 0.977 | 0.978 | 0.982 | 0.983 | 0.998 | 0.983 |
| S3 random joint missing p=0.25 | 0.945 | 0.538 | 0.570 | 0.978 | 0.989 | 0.989 | 0.994 | 0.997 | 0.990 |
| S3 random joint missing p=0.50 | 0.585 | 0.349 | 0.357 | 0.987 | 0.950 | 0.961 | 0.965 | 0.960 | 0.978 |
| S1b noise σ=0.30 | 0.798 | 0.952 | 0.953 | 0.832 | 0.963 | 0.963 | 0.977 | 0.970 | 0.810 |
| S1b outlier p=0.20 | 0.988 | 0.956 | 0.959 | 0.973 | 0.961 | 0.969 | 0.977 | 0.975 | 0.801 |
| S2 image clean_paired | 0.988 | 0.977 | 0.989 | 0.971 | 1.000 | 1.000 | 1.000 | 1.000 | 0.988 |
| S2 image patch_torso | 0.947 | 0.902 | 0.934 | 0.946 | 0.987 | 0.987 | 0.988 | 0.989 | 0.964 |
| S2 image blur_5.0 | 0.975 | 0.974 | 0.974 | 0.971 | 0.987 | 0.971 | 1.000 | 1.000 | 0.988 |

## 3. Ensembles (probability average, seed 42)

| Condition | Base ENS (RF+LSTM) | A2.2 ENS | ENS(RF+LSTM) | RF+LSTM_mask | RF+TCN | RF+Transformer | TCN+Transformer | RF+TCN+Transformer |
|---|---|---|---|---|---|---|---|---|
| Clean | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 | 0.988 | 0.988 | 0.988 |
| S1 mean gap 2 f | 0.982 | 0.997 | 0.997 | 1.000 | 1.000 | 0.987 | 0.988 | 0.988 |
| S1 mean gap 5 f | 0.898 | 0.990 | 0.990 | 0.999 | 1.000 | 0.984 | 0.988 | 0.988 |
| S1 mean gap 10 f | 0.800 | 0.986 | 0.986 | 0.998 | 0.996 | 0.984 | 0.986 | 0.986 |
| S1 worst cell gap 10 f (group) | 0.565 (left_side) | 0.975 (left_side) | 0.975 (left_side) | 0.990 (left_side) | 0.986 (left_arm) | 0.979 (right_side) | 0.980 (left_side) | 0.983 (left_side) |
| S3 p=0.10 | 0.871 | 0.982 | 0.982 | 0.992 | 0.998 | 0.983 | 0.988 | 0.988 |
| S3 p=0.25 | 0.570 | 0.989 | 0.989 | 0.991 | 0.997 | 0.990 | 0.993 | 0.993 |
| S3 p=0.50 | 0.357 | 0.961 | 0.961 | 0.972 | 0.978 | 0.980 | 0.977 | 0.980 |
| S1b noise σ=0.30 | 0.953 | 0.963 | 0.963 | 0.977 | 0.970 | 0.810 | 0.923 | 0.907 |
| S2 patch_torso | 0.934 | 0.987 | 0.987 | 1.000 | 0.989 | 0.964 | 0.987 | 0.975 |

## 4. S1 gap 10 f by body part (seed 42)

| Body part | Base ENS | A2.2 ENS | LSTM | LSTM+mask | TCN+mask | Transformer+mask |
|---|---|---|---|---|---|---|
| head | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 | 0.988 |
| left_arm | 0.792 | 0.980 | 0.980 | 0.998 | 0.986 | 0.986 |
| right_arm | 0.593 | 0.986 | 0.985 | 1.000 | 0.988 | 0.986 |
| left_leg | 0.986 | 0.988 | 0.988 | 1.000 | 1.000 | 0.983 |
| right_leg | 0.984 | 0.988 | 0.988 | 1.000 | 1.000 | 0.986 |
| left_side | 0.565 | 0.975 | 0.975 | 0.993 | 0.993 | 0.980 |
| right_side | 0.690 | 0.983 | 0.983 | 1.000 | 1.000 | 0.979 |
| **mean** | 0.800 | 0.986 | 0.986 | 0.999 | 0.995 | 0.984 |

## 5. Multi-seed stability (A2.3 models, seeds 42/43/44)

| Model | Clean | S1 gap10 mean | S1 gap10 worst | S3 p=0.50 | Noise σ=0.3 | Patch torso |
|---|---|---|---|---|---|---|
| RF | 0.972 [0.972, 0.972] | 0.977 [0.975, 0.978] | 0.970 [0.968, 0.972] | 0.986 [0.984, 0.987] | 0.829 | 0.946 |
| LSTM | 1.000 [1.000, 1.000] | 0.988 [0.986, 0.993] | 0.977 [0.973, 0.984] | 0.964 [0.950, 0.973] | 0.966 | 0.991 |
| LSTM+mask | 1.000 [1.000, 1.000] | 0.998 [0.997, 0.999] | 0.993 [0.991, 0.993] | 0.968 [0.965, 0.969] | 0.972 | 0.996 |
| TCN | 1.000 [1.000, 1.000] | 0.996 [0.995, 0.997] | 0.988 [0.986, 0.991] | 0.970 [0.960, 0.981] | 0.964 | 0.996 |
| Transformer | 0.984 [0.975, 0.989] | 0.986 [0.984, 0.987] | 0.980 [0.978, 0.983] | 0.980 [0.978, 0.985] | 0.842 | 0.981 |
| ENS(RF+LSTM) | 1.000 [1.000, 1.000] | 0.989 [0.986, 0.992] | 0.975 [0.970, 0.981] | 0.970 [0.961, 0.977] | 0.964 | 0.991 |
| RF+LSTM_mask | 1.000 [1.000, 1.000] | 0.997 [0.995, 0.998] | 0.989 [0.984, 0.993] | 0.972 [0.969, 0.975] | 0.972 | 1.000 |
| RF+TCN | 1.000 [1.000, 1.000] | 0.997 [0.996, 0.998] | 0.988 [0.986, 0.991] | 0.982 [0.978, 0.986] | 0.962 | 0.996 |
| RF+Transformer | 0.984 [0.975, 0.989] | 0.986 [0.984, 0.987] | 0.980 [0.978, 0.983] | 0.982 [0.978, 0.988] | 0.843 | 0.984 |
| TCN+Transformer | 0.992 [0.989, 1.000] | 0.989 [0.986, 0.993] | 0.984 [0.981, 0.989] | 0.983 [0.977, 0.989] | 0.921 | 0.992 |
| RF+TCN+Transformer | 0.992 [0.989, 1.000] | 0.989 [0.987, 0.992] | 0.984 [0.983, 0.986] | 0.984 [0.980, 0.989] | 0.905 | 0.988 |

## 6. Honest notes

- Best single model on the seed-42 robustness score (mean of S1 gap10 mean, S1 gap10 worst, S3 p=0.50): **LSTM+mask** (0.986); best ensemble: **RF+LSTM_mask** (0.987).
- Mask ablation (LSTM vs LSTM+mask, seed 42): clean 1.000 vs 1.000; S1 gap10 mean 0.986 vs 0.999; S1 worst 0.975 vs 0.993; S3 p=0.50 0.950 vs 0.965.
- **Transformer+mask is not robust to wrong coordinates**: S1b noise σ=0.30 0.810 / outlier p=0.20 0.801 (seed 42; 3-seed noise mean 0.842) vs LSTM+mask 0.977/0.977 and TCN+mask 0.970/0.975. Its clean score is also slightly lower (0.988, 3-seed mean 0.984). The visibility mask annotates missing joints, not noisy/outlier coordinates; this architecture family therefore needs extra coordinate-noise robustness work before adoption.
- Implementation note: A2.3 models were trained on Apple MPS (PyTorch 2.15) with the same protocol; A2.2 models were trained on CPU. Small device-level numeric differences (~0.001–0.005 / one borderline clip) are possible; do not over-read differences below ~0.01.
- Model sizes are the same order of magnitude (LSTM+mask 64134, TCN 102662, Transformer 72454 vs A2.2 LSTM 59782 params); no architecture-specific hyper-parameter tuning was done.
- Same 75 easy self-recorded test clips; synthetic missing (no GT keypoints); real-environment robustness not evaluated (next step after review).

## 7. Next (A2.4)

- Choose the temporal model + fusion rule (with missing-aware weighting) to integrate into the live pipeline; keep frozen v8.11 untouched on `main`.
