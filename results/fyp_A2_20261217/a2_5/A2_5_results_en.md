# A2.5 — Environment robustness: light + heavy combined pixel degradations

**FYP Track A · 2026-12-18 (light tier) / 2026-12-19 (heavy tier)** · Review page: `A2_5_review_zh.html` · Figure: `figures/fig_A2_5_env_degradation.png`

## What was run

Same 75 test clips (seed=42 split) and same detector/feature pipeline as S2 (`eval_image_degradation.py`), but pixel operations are **stacked** before YOLO. Two pre-specified tiers: 6 light combos (first batch, 2026-12-18) and 7 heavy combos (added 2026-12-19) that push toward the failure boundary. The clean baseline is the S2 `clean_paired` cache (same 75-clip traversal). No retraining, no threshold tuning. Evaluated: frozen baseline RF / LSTM / ENS, and the A2.4 missing-adaptive fusion (single seed42, the deployment default). Heavy specs were smoke-checked on the first 4 test clips only to confirm the pipeline still yields features; they were then frozen without label/accuracy tuning.

| condition | tier | ops (in order) |
|---|---|---|
| dim_blur | light | brightness x0.50 -> Gaussian blur sigma=2.0 (dim indoor + defocus/dirty lens) |
| dim_noise | light | brightness x0.45 -> additive Gaussian noise sigma=10 (low light + webcam sensor noise) |
| warm_dim | light | BGR gains (0.75,0.90,1.12) -> brightness x0.85 (warm lamp cast + slightly dim) |
| lowres_jpeg | light | 0.5x area downscale -> bilinear upscale -> JPEG q=30 (low-res camera / distance + compression) |
| dim_patch_lower | light | brightness x0.55 -> gray patch over knees/ankles (S2 patch_lower) -> JPEG q=25 |
| stack_mild | light | brightness x0.60 -> blur sigma=1.5 -> noise sigma=8 -> JPEG q=30 (four mild ops stacked) |
| stack_heavy | heavy | brightness x0.35 -> blur sigma=3.0 -> noise sigma=18 -> JPEG q=15 -> lowres 0.5x (five ops) |
| dark_blur | heavy | brightness x0.22 -> blur sigma=4.5 -> JPEG q=15 (very dark + strong defocus + heavy compression) |
| noise_lowres | heavy | brightness x0.30 -> noise sigma=28 -> lowres 0.35x -> JPEG q=10 |
| dim_patch_torso | heavy | brightness x0.40 -> gray patch over torso (S2 patch_torso) -> blur sigma=2.0 -> JPEG q=15 |
| heavy_patch_lower | heavy | brightness x0.35 -> patch_lower -> blur sigma=2.0 -> noise sigma=12 -> JPEG q=15 |
| overexposed | heavy | brightness x1.9 -> blur sigma=2.0 -> noise sigma=8 -> JPEG q=25 (overexposure / glare direction) |
| stack_heavy_patch | heavy | brightness x0.35 -> blur sigma=2.5 -> lowres 0.5x -> patch_lower -> JPEG q=15 (heaviest) |

## Results (75 clips; macro-F1 on answered clips)

| condition | tier | verdict | cov% | kp conf | m% | w_rf | F1 ENS | F1 A2.4 fixed | F1 A2.4 adapt | shift med (sw) | hi-conf>0.5sw% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | - | 75/75 | 96.1 | 0.925 | 1.8 | 0.500 | 0.989 | 1.000 | 1.000 | 0.000 | 0.0 |
| dim_blur | light | 75/75 | 96.0 | 0.917 | 2.2 | 0.500 | 0.989 | 1.000 | 1.000 | 0.037 | 2.9 |
| dim_noise | light | 75/75 | 96.1 | 0.919 | 2.0 | 0.500 | 0.989 | 1.000 | 1.000 | 0.043 | 3.9 |
| warm_dim | light | 75/75 | 96.1 | 0.923 | 1.9 | 0.500 | 0.989 | 1.000 | 1.000 | 0.027 | 1.4 |
| lowres_jpeg | light | 75/75 | 96.0 | 0.924 | 1.8 | 0.500 | 0.977 | 1.000 | 1.000 | 0.028 | 2.9 |
| dim_patch_lower | light | 75/75 | 95.7 | 0.889 | 3.9 | 0.500 | 0.961 | 1.000 | 1.000 | 0.057 | 5.9 |
| stack_mild | light | 75/75 | 96.1 | 0.919 | 1.9 | 0.500 | 0.989 | 1.000 | 1.000 | 0.058 | 7.9 |
| stack_heavy | heavy | 75/75 | 93.5 | 0.865 | 2.5 | 0.500 | 0.771 | 0.739 | 0.739 | 0.227 | 19.3 |
| dark_blur | heavy | 58/75 | 48.6 | 0.758 | 4.2 | 0.509 | 0.200 | 0.187 | 0.176 | 0.416 | 32.0 |
| noise_lowres | heavy | 59/75 | 51.1 | 0.827 | 1.4 | 0.500 | 0.527 | 0.515 | 0.515 | 0.292 | 26.1 |
| dim_patch_torso | heavy | 74/75 | 82.9 | 0.799 | 8.5 | 0.528 | 0.734 | 0.866 | 0.866 | 0.182 | 15.0 |
| heavy_patch_lower | heavy | 75/75 | 92.6 | 0.849 | 4.2 | 0.500 | 0.876 | 0.894 | 0.894 | 0.197 | 17.4 |
| overexposed | heavy | 75/75 | 95.9 | 0.914 | 1.8 | 0.500 | 0.960 | 0.988 | 0.988 | 0.081 | 8.5 |
| stack_heavy_patch | heavy | 75/75 | 84.1 | 0.818 | 6.6 | 0.500 | 0.849 | 0.906 | 0.906 | 0.233 | 18.8 |

All models, answered-clip macro-F1:

| condition | tier | RF | LSTM | ENS | A24_RF | A24_LSTM_mask | A24_fixed | A24_adaptive |
|---|---|---|---|---|---|---|---|---|
| clean | - | 0.988 | 0.977 | 0.989 | 0.971 | 1.000 | 1.000 | 1.000 |
| dim_blur | light | 0.987 | 0.974 | 0.989 | 0.971 | 1.000 | 1.000 | 1.000 |
| dim_noise | light | 1.000 | 0.977 | 0.989 | 0.971 | 1.000 | 1.000 | 1.000 |
| warm_dim | light | 1.000 | 0.977 | 0.989 | 0.985 | 1.000 | 1.000 | 1.000 |
| lowres_jpeg | light | 0.988 | 0.965 | 0.977 | 0.975 | 1.000 | 1.000 | 1.000 |
| dim_patch_lower | light | 0.958 | 0.961 | 0.961 | 0.958 | 1.000 | 1.000 | 1.000 |
| stack_mild | light | 0.971 | 0.961 | 0.989 | 0.958 | 1.000 | 1.000 | 1.000 |
| stack_heavy | heavy | 0.891 | 0.751 | 0.771 | 0.935 | 0.703 | 0.739 | 0.739 |
| dark_blur | heavy | 0.262 | 0.213 | 0.200 | 0.344 | 0.187 | 0.187 | 0.176 |
| noise_lowres | heavy | 0.616 | 0.502 | 0.527 | 0.871 | 0.515 | 0.515 | 0.515 |
| dim_patch_torso | heavy | 0.901 | 0.708 | 0.734 | 0.912 | 0.843 | 0.866 | 0.866 |
| heavy_patch_lower | heavy | 0.916 | 0.876 | 0.876 | 0.949 | 0.864 | 0.894 | 0.894 |
| overexposed | heavy | 0.950 | 0.948 | 0.960 | 0.954 | 0.988 | 0.988 | 0.988 |
| stack_heavy_patch | heavy | 0.869 | 0.849 | 0.849 | 0.891 | 0.861 | 0.906 | 0.906 |

Unanswered-as-error macro-F1 (conservative):

| condition | tier | ENS | A2.4 fixed | A2.4 adaptive |
|---|---|---|---|---|
| clean | - | 0.989 | 1.000 | 1.000 |
| dim_blur | light | 0.989 | 1.000 | 1.000 |
| dim_noise | light | 0.989 | 1.000 | 1.000 |
| warm_dim | light | 0.989 | 1.000 | 1.000 |
| lowres_jpeg | light | 0.977 | 1.000 | 1.000 |
| dim_patch_lower | light | 0.961 | 1.000 | 1.000 |
| stack_mild | light | 0.989 | 1.000 | 1.000 |
| stack_heavy | heavy | 0.771 | 0.739 | 0.739 |
| dark_blur | heavy | 0.167 | 0.157 | 0.147 |
| noise_lowres | heavy | 0.465 | 0.462 | 0.462 |
| dim_patch_torso | heavy | 0.729 | 0.862 | 0.862 |
| heavy_patch_lower | heavy | 0.876 | 0.894 | 0.894 |
| overexposed | heavy | 0.960 | 0.988 | 0.988 |
| stack_heavy_patch | heavy | 0.849 | 0.906 | 0.906 |

## Headlines

- Light tier: verdicts dim+blur 75, dim+noise 75, warm+dim 75, lowres+jpeg 75, dim+patch_low+jpeg 75, stack_mild 75; frozen ENS dim+blur 0.989, dim+noise 0.989, warm+dim 0.989, lowres+jpeg 0.977, dim+patch_low+jpeg 0.961, stack_mild 0.989; A2.4 adaptive min 1.000.
- Heavy tier: verdicts stack_heavy 75, dark+blur 58, noise+lowres 59, dim+patch_torso+jpeg 74, heavy_patch_lower 75, overexposed 75, stack_heavy_patch 75; worst frozen ENS dark_blur (0.200 answered / 0.167 unanswered-as-error); A2.4 adaptive min 0.176 (dark_blur).
- Heavy tier A2.4 adaptive vs frozen ENS: better on dim+patch_torso+jpeg +0.133, heavy_patch_lower +0.018, overexposed +0.028, stack_heavy_patch +0.057; worse on stack_heavy -0.032, dark+blur -0.025, noise+lowres -0.012. In the three severe combos the A2.3 LSTM+mask member collapses below the A2.2 RF member (e.g. stack_heavy 0.935 vs 0.703; noise_lowres 0.871 vs 0.515), so the fixed 0.5/0.5 fusion is dragged down while m stays low.
- Heavy-tier member breakdown (A2.4 RF / A2.4 LSTM+mask / frozen ENS / A2.4 adaptive): stack_heavy 0.935/0.703/0.771/0.739; dark+blur 0.344/0.187/0.200/0.176; noise+lowres 0.871/0.515/0.527/0.515; dim+patch_torso+jpeg 0.912/0.843/0.734/0.866; heavy_patch_lower 0.949/0.864/0.876/0.894; overexposed 0.954/0.988/0.960/0.988; stack_heavy_patch 0.891/0.861/0.849/0.906.
- Heavy-tier coverage: stack_heavy 93.5%, dark+blur 48.6%, noise+lowres 51.1%, dim+patch_torso+jpeg 82.9%, heavy_patch_lower 92.6%, overexposed 95.9%, stack_heavy_patch 84.1% (clean 96.1%).
- Delta A2.4 adaptive − frozen ENS (answered macro-F1): dim+blur +0.011, dim+noise +0.011, warm+dim +0.011, lowres+jpeg +0.023, dim+patch_low+jpeg +0.039, stack_mild +0.011, stack_heavy -0.032, dark+blur -0.025, noise+lowres -0.012, dim+patch_torso+jpeg +0.133, heavy_patch_lower +0.018, overexposed +0.028, stack_heavy_patch +0.057.
- Delta on unanswered-as-error macro-F1: dim+blur +0.011, dim+noise +0.011, warm+dim +0.011, lowres+jpeg +0.023, dim+patch_low+jpeg +0.039, stack_mild +0.011, stack_heavy -0.032, dark+blur -0.019, noise+lowres -0.002, dim+patch_torso+jpeg +0.133, heavy_patch_lower +0.018, overexposed +0.028, stack_heavy_patch +0.057.
- Coverage: lowest dark+blur 48.6% (clean 96.1%).
- Induced window missing ratio m: mean max 8.5% (dim+patch_torso+jpeg); per-clip max m 0.588 (dim+patch_torso+jpeg, squat_014); mean w_rf max 0.528 (dim+patch_torso+jpeg); 8 clips have w_rf > 0.5 (threshold m=0.30).
- Adaptive weights engaged only marginally: dim+patch_torso+jpeg 7 clips, dark+blur 1 clip (8 clip-condition rows with w_rf > 0.5; max w_rf 1.000); predictions changed on 1 clip(s) across all 13 conditions: dark+blur shoulder_press_side_001 true=shoulder_press fixed=shoulder_press adaptive=squat (m=0.527, w_rf=1.0). Adaptive vs fixed answered macro-F1 differs on: dark+blur 0.187->0.176; unanswered-as-error differs on: dark+blur.
- Heavy tier frozen ENS: stack_heavy 0.771 (unans 0.771), dark+blur 0.200 (unans 0.167), noise+lowres 0.527 (unans 0.465), dim+patch_torso+jpeg 0.734 (unans 0.729), heavy_patch_lower 0.876 (unans 0.876), overexposed 0.960 (unans 0.960), stack_heavy_patch 0.849 (unans 0.849).
- Compounding (frozen ENS light -> heavy): dim+patch_low+jpeg 0.961 -> heavy_patch_lower 0.876; stack_mild 0.989 -> stack_heavy 0.771; stack_mild 0.989 -> stack_heavy_patch 0.849; lowres+jpeg 0.977 -> noise+lowres 0.527; dim+blur 0.989 -> dark+blur 0.200.
- Clean ENS 0.989 (wrong: squat_021); worst heavy wrong clips: dark+blur -> 41 clips, see clips CSV.
- Heavy errors are systematically biased to one class: dark+blur 28/41 wrong answered clips predicted as biceps_curl (answered 58/75); noise+lowres 14/25 wrong answered clips predicted as biceps_curl (answered 59/75); jumping_jack ENS recall 0.50 / 0 / 0 / 0.50 on stack_heavy / dark_blur / noise_lowres / stack_heavy_patch.
- High-confidence shift remains: hi-conf>0.5sw up to 32.0% (dark+blur); largest single-clip median shift shoulder_press_side_001 (dark_blur) = 15.024 sw with m=0.527 (visible but wrong coordinates).
- S2 single-axis frozen ENS reference (same clean pairing): bright_0.40 0.989, bright_0.25 0.989, blur_3.0 0.989, blur_5.0 0.974, patch_lower 0.989, patch_torso 0.934, jpeg_15 0.974.

## Caveats

- same subject, same room, same clothing: synthetic combined degradations are closer to environment shift but NOT real environment proof
- no ground-truth joint coordinates: shift is vs clean_paired YOLO output on the same frame, not true error
- clean_paired differs from original stored pose_keypoints.csv on 14/75 clips (tracker state across 75-clip traversal); all degraded conditions are paired to clean_paired, not to the stored CSV
- A2.4 weights were calibrated on feature-space missing ratio; heavy image degradation may push m above 0.30 via low-confidence joints, which is exactly the adaptive branch's intended regime
- heavy-tier specs were smoke-checked on the first 4 test clips (only to confirm the YOLO/feature pipeline still produces features and not to tune by label/accuracy) and then frozen; they are synthetic extremes, not calibrated to any real camera
- when heavy conditions drop coverage / answered clips, answered-clip macro-F1 is optimistic; the conservative unanswered-as-error columns must be read together
- Only 13 pre-specified combos (6 light + 7 heavy), not a full combination grid; noise RNG is np.random.default_rng(42) per condition stepped per processed frame, so reproducibility assumes the same clip traversal order.
- Heavy strengths are deliberate stress tests (e.g. brightness x0.22, noise sigma=28) to find failure boundaries, not typical real cameras; 75 test clips means one clip ~0.013 macro-F1, and answered-clip F1 is optimistic when coverage drops.

## Files

- `activity_demo/eval_env_degradation.py` — condition specs (light + heavy) + extraction + evaluation
- `data/cache_<condition>.npz`, `data/env_degradation_eval.json`, `data/env_degradation_clips.csv`
- `A2_5_review_zh.html`, `A2_5_results_en.md`, `a2_5_summary.json`, `a2_5_table.csv`
- `figures/fig_A2_5_env_degradation.{png,pdf}`, `README.md`
