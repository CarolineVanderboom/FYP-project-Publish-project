# A2.4 — Selection and integration: missing-adaptive fusion (RF + LSTM+mask)

**FYP Track A · 2026-12-18** · Reviews: `A2_4_review_zh.html` · Same 75-clip test set / same suite as A2.1–A2.3 · seeds 42/43/44

## One-line

Fuse A2.2 missing-augmented RF with A2.3 mask-aware LSTM and make the mixing weight depend on how much of the 24-frame window is missing: `w_rf(m) = 0.5 + 0.5*clip((m-0.30)/(0.50-0.30),0,1)`, `m = 1 - visible joint-frames/(24*17)`. Normal / structured dropout keeps 0.5/0.5; when about half of the joint-frames are gone (m>=0.5) the window is delegated to the per-frame RF. 3-seed mean: clean 1.000, S1 gap10 mean 0.997, worst 0.989, S3 p=.50 0.986 (fixed average 0.972), noise s=.30 0.972, patch_torso 1.000. Across 525 evaluation entries adaptive differs from fixed in only 14 cases (13 higher, 1 lower by 0.0003, rest identical). Integrated as `--model missing` in live_demo/ui_demo (~16 ms/window measured, single seed).

## Candidate comparison (3-seed mean; last row = 3-seed averaged probabilities)

| 方案 | Clean | S1 mean gap10 | S1 worst gap10 | S3 p=.10 | S3 p=.25 | S3 p=.50 | S1b noise σ=.30 | S1b outlier p=.20 | S2 patch_torso | S2 blur_5.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| RF (A2.2) | 0.971 | 0.977 | 0.970 | 0.976 | 0.983 | 0.986 | 0.829 | 0.973 | 0.946 | 0.971 |
| LSTM+mask (A2.3) | 1.000 | 0.998 | 0.993 | 0.989 | 0.994 | 0.968 | 0.972 | 0.974 | 0.996 | 0.995 |
| TCN+mask (A2.3) | 1.000 | 0.996 | 0.988 | 0.996 | 0.997 | 0.970 | 0.964 | 0.954 | 0.996 | 1.000 |
| RF+LSTM+mask 固定 .5 | 1.000 | 0.997 | 0.989 | 0.994 | 0.993 | 0.972 | 0.972 | 0.982 | 1.000 | 1.000 |
| RF+LSTM+mask 自适应 ★ | 1.000 | 0.997 | 0.989 | 0.994 | 0.993 | 0.986 | 0.972 | 0.982 | 1.000 | 1.000 |
| RF+TCN+mask 自适应 | 1.000 | 0.996 | 0.988 | 0.997 | 0.998 | 0.987 | 0.962 | 0.969 | 0.996 | 1.000 |
| RF+LSTM+mask 自适应（3-seed） | 1.000 | 0.999 | 0.993 | 0.997 | 0.995 | 0.988 | 0.971 | 0.987 | 1.000 | 1.000 |

## S3 p=0.50: fixed vs adaptive (per seed)

| seed | RF | LSTM_mask | fixed .5 | adaptive | delta |
|---|---|---|---|---|---|
| seed42 | 0.987 | 0.965 | 0.972 | 0.984 | +0.012 |
| seed43 | 0.987 | 0.969 | 0.969 | 0.987 | +0.018 |
| seed44 | 0.984 | 0.969 | 0.975 | 0.987 | +0.012 |
| 3-seed 平均 | 0.988 | 0.969 | 0.975 | 0.988 | +0.013 |

## Main suite: chosen fusion vs baseline / A2.2 / A2.3

| 条件 | 基线 v8.11 ENS | A2.2 LSTM | A2.3 LSTM+mask | A2.4 融合 seed42 | A2.4 融合 3-seed |
|---|---|---|---|---|---|
| Clean | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 |
| S1 dropout mean · gap 2 f | 0.982 | 0.998 | 1.000 | 1.000 | 1.000 |
| S1 dropout mean · gap 5 f | 0.898 | 0.991 | 0.999 | 0.999 | 0.999 |
| S1 dropout mean · gap 10 f | 0.800 | 0.986 | 0.999 | 0.998 | 0.999 |
| S1 worst cell · gap 10 f | 0.565 (left_side) | 0.975 (left_side) | 0.993 (left_side) | 0.990 (left_side) | 0.993 (left_side) |
| S1b noise σ=0.30 | 0.953 | 0.963 | 0.977 | 0.977 | 0.971 |
| S1b outlier p=0.20 | 0.959 | 0.961 | 0.977 | 0.983 | 0.987 |
| S3 random missing p=0.10 | 0.871 | 0.978 | 0.983 | 0.992 | 0.997 |
| S3 random missing p=0.25 | 0.570 | 0.989 | 0.994 | 0.991 | 0.995 |
| S3 random missing p=0.50 | 0.357 | 0.950 | 0.965 | 0.984 | 0.988 |
| S2 bright_0.25 | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 |
| S2 blur_5.0 | 0.974 | 0.987 | 1.000 | 1.000 | 1.000 |
| S2 patch_torso | 0.934 | 0.987 | 0.988 | 1.000 | 1.000 |
| S2 patch_lower | 0.989 | 0.988 | 1.000 | 1.000 | 1.000 |
| S2 jpeg_15 | 0.974 | 1.000 | 1.000 | 1.000 | 1.000 |

## S1 gap10 by body part (3-seed mean)

| 部位 (gap 10 f) | A2.4 自适应 (3-seed) | LSTM+mask (3-seed) | RF (3-seed) | A2.4 3-seed 平均 |
|---|---|---|---|---|
| head | 1.000 | 1.000 | 0.975 | 1.000 |
| left_arm | 0.996 | 0.997 | 0.982 | 0.998 |
| right_arm | 0.998 | 0.999 | 0.977 | 1.000 |
| left_leg | 1.000 | 1.000 | 0.971 | 1.000 |
| right_leg | 1.000 | 1.000 | 0.971 | 1.000 |
| left_side | 0.989 | 0.993 | 0.979 | 0.993 |
| right_side | 0.998 | 0.998 | 0.982 | 1.000 |

## 300-clip live replay regression (same PersonTracker segmentation)

| predictor | correct / segments | accuracy |
|---|---|---|
| RF frozen | 300/307 | 97.7% |
| LSTM frozen | 300/307 | 97.7% |
| ENS frozen (v8.11) | 302/307 | 98.4% |
| A2.4 missing-adaptive | 305/307 | 99.3% |

## Honest notes / limitations

- The ramp thresholds (0.30/0.50) were chosen after inspecting the same 75-clip suite (S3 p=.50 has m~0.44-0.62; S1/clean m<=0.27), so the S3 p=.50 gain (+0.012..+0.018, ~1 clip/75) is optimistic; consistent sign in all 3 seeds.
- Adaptive weighting only leaves 0.5 when m>0.30: all other cells are bit-identical to the fixed 0.5 average.
- Coordinate errors are not missing values: on outlier p=.20 some seeds the fusion (fixed or adaptive) stays up to 0.024 below RF, because a wrong-but-nonzero keypoint is invisible to the mask.
- 3-seed probability averaging is slightly stronger (S1 worst 0.993, S3 p=.50 0.988, outlier 0.987) but costs ~46 ms/window; deployment default is single seed42 (~16 ms).
- Same subject / same room / self-recorded, synthetic zeroing (no GT keypoints), 75 test clips; real-environment occlusion / scene change not yet tested.
- Models in A2.3 were trained on Apple MPS, A2.2 on CPU; small device-level differences may exist (~1 clip scale). All numbers use the same test set and protocol.

## Reproduction

```bash
cd /Users/zhangyihan/FYP_Confidence_Pose
.venv/bin/python activity_demo/eval_A2_4.py
.venv/bin/python activity_demo/build_A2_4_report.py
.venv/bin/python activity_demo/sim_live_check.py --all --a2-4
```