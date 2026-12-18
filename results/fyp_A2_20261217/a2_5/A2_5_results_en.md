# A2.5 — Environment robustness: lightweight combined pixel degradations

**FYP Track A · 2026-12-18** · Review page: `A2_5_review_zh.html` · Figure: `figures/fig_A2_5_env_degradation.png`

## What was run

Same 75 test clips (seed=42 split) and same detector/feature pipeline as S2 (`eval_image_degradation.py`), but pixel operations are **stacked** before YOLO. The clean baseline is the S2 `clean_paired` cache (same 75-clip traversal). No retraining, no threshold tuning. Evaluated: frozen baseline RF / LSTM / ENS, and the A2.4 missing-adaptive fusion (single seed42, the deployment default).

| condition | ops (in order) |
|---|---|
| dim_blur | brightness x0.50 -> Gaussian blur sigma=2.0 (dim indoor + defocus/dirty lens) |
| dim_noise | brightness x0.45 -> additive Gaussian noise sigma=10 (low light + webcam sensor noise) |
| warm_dim | BGR gains (0.75,0.90,1.12) -> brightness x0.85 (warm lamp cast + slightly dim) |
| lowres_jpeg | 0.5x area downscale -> bilinear upscale -> JPEG q=30 (low-res camera / distance + compression) |
| dim_patch_lower | brightness x0.55 -> gray patch over knees/ankles (S2 patch_lower) -> JPEG q=25 |
| stack_mild | brightness x0.60 -> blur sigma=1.5 -> noise sigma=8 -> JPEG q=30 (four mild ops stacked) |

## Results (75 clips; macro-F1 on answered clips)

| condition | verdict | cov% | kp conf | m% | w_rf | F1 ENS | F1 A2.4 fixed | F1 A2.4 adapt | shift med (sw) | hi-conf>0.5sw% |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 75/75 | 96.1 | 0.925 | 1.8 | 0.500 | 0.989 | 1.000 | 1.000 | 0.000 | 0.0 |
| dim_blur | 75/75 | 96.0 | 0.917 | 2.2 | 0.500 | 0.989 | 1.000 | 1.000 | 0.037 | 2.9 |
| dim_noise | 75/75 | 96.1 | 0.919 | 2.0 | 0.500 | 0.989 | 1.000 | 1.000 | 0.043 | 3.9 |
| warm_dim | 75/75 | 96.1 | 0.923 | 1.9 | 0.500 | 0.989 | 1.000 | 1.000 | 0.027 | 1.4 |
| lowres_jpeg | 75/75 | 96.0 | 0.924 | 1.8 | 0.500 | 0.977 | 1.000 | 1.000 | 0.028 | 2.9 |
| dim_patch_lower | 75/75 | 95.7 | 0.889 | 3.9 | 0.500 | 0.961 | 1.000 | 1.000 | 0.057 | 5.9 |
| stack_mild | 75/75 | 96.1 | 0.919 | 1.9 | 0.500 | 0.989 | 1.000 | 1.000 | 0.058 | 7.9 |

All models, answered-clip macro-F1:

| condition | RF | LSTM | ENS | A24_RF | A24_LSTM_mask | A24_fixed | A24_adaptive |
|---|---|---|---|---|---|---|---|
| clean | 0.988 | 0.977 | 0.989 | 0.971 | 1.000 | 1.000 | 1.000 |
| dim_blur | 0.987 | 0.974 | 0.989 | 0.971 | 1.000 | 1.000 | 1.000 |
| dim_noise | 1.000 | 0.977 | 0.989 | 0.971 | 1.000 | 1.000 | 1.000 |
| warm_dim | 1.000 | 0.977 | 0.989 | 0.985 | 1.000 | 1.000 | 1.000 |
| lowres_jpeg | 0.988 | 0.965 | 0.977 | 0.975 | 1.000 | 1.000 | 1.000 |
| dim_patch_lower | 0.958 | 0.961 | 0.961 | 0.958 | 1.000 | 1.000 | 1.000 |
| stack_mild | 0.971 | 0.961 | 0.989 | 0.958 | 1.000 | 1.000 | 1.000 |

Unanswered-as-error macro-F1 (conservative):

| condition | ENS | A2.4 fixed | A2.4 adaptive |
|---|---|---|---|
| clean | 0.989 | 1.000 | 1.000 |
| dim_blur | 0.989 | 1.000 | 1.000 |
| dim_noise | 0.989 | 1.000 | 1.000 |
| warm_dim | 0.989 | 1.000 | 1.000 |
| lowres_jpeg | 0.977 | 1.000 | 1.000 |
| dim_patch_lower | 0.961 | 1.000 | 1.000 |
| stack_mild | 0.989 | 1.000 | 1.000 |

## Headlines

- Worst frozen ENS condition: **dim_patch_lower** (0.961); clean ENS 0.989.
- A2.4 adaptive is **1.000** (identical to fixed 0.5/0.5) in all 6 conditions.
- Delta A2.4 adaptive − frozen ENS (answered macro-F1): dim+blur +0.011, dim+noise +0.011, warm+dim +0.011, lowres+jpeg +0.023, dim+patch+jpeg +0.039, stack_mild +0.011.
- Delta on unanswered-as-error macro-F1: dim+blur +0.011, dim+noise +0.011, warm+dim +0.011, lowres+jpeg +0.023, dim+patch+jpeg +0.039, stack_mild +0.011.
- Coverage: lowest dim+patch+jpeg 95.7% (clean 96.1%).
- Induced window missing ratio m: mean max 3.9% (dim+patch+jpeg); per-clip max m 0.221; mean w_rf max 0.500 (dim+blur); 0 clips have w_rf > 0.5 (threshold m=0.30).
- **The adaptive branch never engaged** under these mild pixel combos (all w_rf = 0.500; max per-clip m below 0.30). A2.4's 1.000 comes from the missing-augmented retrained members (A2.3 LSTM+mask is 1.000 on every condition) and mask, not from weight switching.
- Compounding: dim_patch_lower ENS 0.961 (wrong clips: biceps_curl_047, squat_021, squat_015); lowres_jpeg ENS 0.977 (wrong: biceps_curl_047, squat_021). Clean ENS is 0.989 (wrong: squat_021).
- High-confidence shift remains: hi-conf>0.5sw up to 7.9% (stack_mild); largest single-clip median shift biceps_curl_047 (lowres_jpeg) = 0.916 sw with m=0.0025 (visible but wrong coordinates).
- S2 single-axis frozen ENS reference (same clean pairing): bright_0.40 0.989, bright_0.25 0.989, blur_3.0 0.989, blur_5.0 0.974, patch_lower 0.989, patch_torso 0.934, jpeg_15 0.974.

## Caveats

- same subject, same room, same clothing: synthetic combined degradations are closer to environment shift but NOT real environment proof
- no ground-truth joint coordinates: shift is vs clean_paired YOLO output on the same frame, not true error
- clean_paired differs from original stored pose_keypoints.csv on 14/75 clips (tracker state across 75-clip traversal); all degraded conditions are paired to clean_paired, not to the stored CSV
- A2.4 weights were calibrated on feature-space missing ratio; image degradation induces partial missing via conf<0.25 zeroing, so m values here are moderate
- Only 6 pre-specified light/moderate combos (not a full combination grid); noise RNG is np.random.default_rng(42) per condition stepped per processed frame, so reproducibility assumes the same clip traversal order.
- Light strengths: coverage stays 95.7-96.1% and verdict 75/75 in every condition; 75 test clips means one clip ~0.01 macro-F1, so 0.977 vs 0.989 is a single clip. These results do not prove robustness under harder or real-world shifts.

## Files

- `activity_demo/eval_env_degradation.py` — condition specs + extraction + evaluation
- `data/cache_<condition>.npz`, `data/env_degradation_eval.json`, `data/env_degradation_clips.csv`
- `A2_5_review_zh.html`, `A2_5_results_en.md`, `a2_5_summary.json`, `a2_5_table.csv`
- `figures/fig_A2_5_env_degradation.{png,pdf}`, `README.md`
