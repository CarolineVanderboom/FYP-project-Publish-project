# A2.1 — Missing-keypoint robustness baseline (frozen)

**FYP Track A · Work package A2 · 2026-12-17**  
Sources: `results/meeting_pack_20261216/data/corruption_eval.json` (feature-space degradation) and `results/image_degradation_20261216/data/image_degradation_eval.json` (image-level degradation). No model was retrained; numbers are frozen from v8.11.

## 0. Why this table exists

Asad's steer for the FYP track: *add some method(s) good for action detection even if some pose points are missing*. Before adding anything, this page fixes the **baseline we must beat** on the held-out 75 clips, under two complementary views of missing keypoints:

- **S1 feature-space structured dropout** — joints are set to zero (= invisible, identical to `features.compute_features` treating `conf < 0.25` as missing) for a contiguous gap; isolates the classifier.
- **S2 image-level occlusion / degradation** — pixels are degraded before YOLO and the detector is re-run; includes detector miss / drift and lower confidence, not only zeroed features.

## 1. Fixed protocol (unchanged for A2.2 / A2.3)

- Data: `activity_demo/data/sequences/activity_data.npz`, 300 self-recorded clips, 24 frames x 36-d features, 6 classes; train/test = 225/75 (stratified random, seed 42; same split as `train.py` / `train_lstm.py`).
- Test per class: standing 8, arms_raised 12, squat 13, biceps_curl 16, shoulder_press 18, jumping_jack 8.
- Models: frozen `rf_model.joblib`, `lstm_model.pt`; ensemble = mean of the two probability vectors (same as live `both`).
- Metrics: accuracy, macro-F1 (6 classes, sklearn macro), per-class recall.
- Gap duration: 1 resampled frame ~ 0.106 s -> 2 / 5 / 10 frames = 0.21 s / 0.53 s / 1.06 s.
- Randomness: 5 fixed start positions per (clip, body part, gap length) for dropout; 5 fixed seeds for noise / outlier; paired across models.

## 2. Clean baselines (the ceiling)

| Evaluation protocol | RF F1 | LSTM F1 | ENS F1 | Answer rate | Frame coverage |
|---|---|---|---|---|---|
| S1 feature-space clean | 1.000 | 0.977 | 0.989 | 1.00 | – |
| S2 image clean_paired (YOLO re-run) | 0.989 | 0.977 | 0.989 | 1.00 | 96.0% |

Note: the small RF difference between the two clean rows (1.000 vs 0.989) is the known snapshot difference described in `image_degradation_eval.json` meta (`clean_paired` re-runs YOLO on the 75 test clips only; 14/75 clips differ slightly because the stored CSV was extracted over all 300 clips with a persistent tracker). All S2 contrasts are paired against `clean_paired`.

## 3. S1 — feature-space structured dropout (macro-F1, mean over 5 start positions)

Cells: RF / LSTM / ENS. Groups: head = nose+eyes+ears; arms = elbow+wrist; legs = knee+ankle; side = arm+leg of that side.

| Body part | gap 2 f (0.21 s) RF / LSTM / ENS | gap 5 f (0.53 s) | gap 10 f (1.06 s) |
|---|---|---|---|
| head | 1.000 / 0.977 / 0.989 | 1.000 / 0.979 / 0.989 | 0.989 / 0.977 / 0.989 |
| left_arm | 1.000 / 0.933 / 0.980 | 0.998 / 0.751 / 0.800 | 0.911 / 0.774 / 0.792 |
| right_arm | 1.000 / 0.947 / 0.969 | 0.990 / 0.685 / 0.773 | 0.957 / 0.547 / 0.593 |
| left_leg | 1.000 / 0.967 / 0.989 | 1.000 / 0.888 / 0.979 | 1.000 / 0.808 / 0.986 |
| right_leg | 1.000 / 0.982 / 0.986 | 1.000 / 0.971 / 0.984 | 1.000 / 0.976 / 0.984 |
| left_side | 1.000 / 0.904 / 0.980 | 1.000 / 0.863 / 0.918 | 0.799 / 0.517 / 0.566 |
| right_side | 0.995 / 0.974 / 0.981 | 0.990 / 0.763 / 0.847 | 0.949 / 0.620 / 0.690 |
| **mean over 7 groups (gap 2 f = 0.21 s)** | 0.999 / 0.955 / 0.982 |  |  |
| **mean over 7 groups (gap 5 f = 0.53 s)** |  | 0.997 / 0.843 / 0.898 |  |
| **mean over 7 groups (gap 10 f = 1.06 s)** |  |  | 0.944 / 0.746 / 0.800 |
| **worst group per gap (macro-F1)** | 0.995 (right_side) / 0.904 (left_side) / 0.969 (right_arm) | 0.990 (right_arm) / 0.685 (right_arm) / 0.773 (right_arm) | 0.799 (left_side) / 0.517 (left_side) / 0.566 (left_side) |

## 4. S1b — coordinate corruption (macro-F1)

Wrong coordinates rather than missing ones: Gaussian noise (sigma in shoulder-width units) and outlier jumps (per joint-frame probability p, 0.5–1.5 shoulder widths). Kept because the same missing-aware model should not get worse here.

| sigma (noise) | RF | LSTM | ENS |
|---|---|---|---|
| 0.02 | 0.998 | 0.974 | 0.989 |
| 0.05 | 0.995 | 0.973 | 0.989 |
| 0.1 | 0.985 | 0.970 | 0.981 |
| 0.2 | 0.926 | 0.973 | 0.978 |
| 0.3 | 0.798 | 0.952 | 0.953 |

| p (outlier) | RF | LSTM | ENS |
|---|---|---|---|
| 0.02 | 1.000 | 0.973 | 0.989 |
| 0.05 | 1.000 | 0.967 | 0.977 |
| 0.1 | 0.993 | 0.957 | 0.969 |
| 0.2 | 0.988 | 0.956 | 0.959 |

## 5. S2 — image-level degradation (75 test clips, YOLO re-run on degraded pixels)

| Condition | RF F1 | LSTM F1 | ENS F1 | Answer rate | Frame cov. | Shift p90 (sw) | Frac > 0.5 sw |
|---|---|---|---|---|---|---|---|
| clean | 0.989 | 0.977 | 0.989 | 1.00 | 96.0% | 0.000 | 0.000 |
| bright_0.70 | 1.000 | 0.977 | 0.989 | 1.00 | 96.1% | 0.061 | 0.009 |
| bright_0.40 | 1.000 | 0.989 | 0.989 | 1.00 | 96.0% | 0.148 | 0.025 |
| bright_0.25 | 1.000 | 0.989 | 0.989 | 1.00 | 96.0% | 0.211 | 0.038 |
| blur_1.5 | 0.982 | 0.989 | 0.989 | 1.00 | 96.0% | 0.164 | 0.029 |
| blur_3.0 | 0.969 | 0.974 | 0.989 | 1.00 | 96.0% | 0.261 | 0.048 |
| blur_5.0 | 0.975 | 0.974 | 0.974 | 1.00 | 96.0% | 0.384 | 0.073 |
| patch_torso | 0.947 | 0.902 | 0.934 | 0.99 | 90.0% | 0.456 | 0.093 |
| patch_lower | 0.971 | 0.974 | 0.989 | 1.00 | 95.9% | 0.349 | 0.074 |
| jpeg_15 | 0.982 | 0.961 | 0.974 | 1.00 | 96.0% | 0.328 | 0.062 |

Conditions: brightness = pixel gain 0.70/0.40/0.25; blur = Gaussian sigma 1.5/3.0/5.0 px; patch_torso = 0.28H grey square on torso; patch_lower = 0.30H grey square on lower body; jpeg_15 = JPEG quality 15. `Shift` = keypoint displacement vs clean on paired frames, in shoulder widths (proxy, not ground-truth error).

## 6. What breaks (the targets for A2)

1. **Whole-side missing for ~0.5–1 s is the failure mode.** gap 1.06 s: ENS 0.566 on left_side (LSTM 0.517, RF 0.799) and ENS 0.690 on right_side (LSTM 0.620, RF 0.949). Even at 0.53 s: ENS 0.918 / 0.847.
2. **Single-arm missing at 0.53–1.06 s**: right_arm ENS 0.773 → 0.593 (LSTM 0.685 → 0.547), left_arm ENS 0.800 → 0.792.
3. **Legs and head are almost free**: legs gap 1.06 s RF 1.000, LSTM 0.808/0.976, ENS 0.984–0.986; head gap 1.06 s ENS 0.989. Missingness is strongly asymmetric — not a single global drop.
4. **Ensemble does not rescue the failures.** Plain probability averaging is *below RF alone* on left_side 1.06 s (0.566 vs 0.799): LSTM's confidently wrong probabilities outvote a correct RF. Missingness-aware fusion is needed, not just averaging.
5. **RF is fragile to distributed coordinate noise** (sigma 0.3 → RF 0.798, standing recall 0.125) while LSTM holds 0.952; outlier p=0.2 costs little (RF 0.988, LSTM 0.956).
6. **Image-level patch on torso is the worst realistic case** (ENS 0.934, LSTM 0.902, coverage 90.0% because 1/75 clip has 0 valid frames, arms_raised recall LSTM 0.50 / ENS 0.67); blur sigma 5 and JPEG q15 cost only ~0.015–0.02; brightness costs ~0.

## 7. Evaluation contract for A2.2 / A2.3 (same test set, same grid)

New candidates must be compared on exactly the same 75 clips and the same conditions:

- **S1 grid (21 cells)**: 7 body-part groups x gaps {2, 5, 10} x 5 start positions, paired — mean and worst-group macro-F1; plus full per-class recall table where a candidate fails.
- **S1b**: noise sigma {0.02 … 0.3}, outlier p {0.02 … 0.2} (regression guard: new model must not be worse than baseline on these).
- **S2 grid (10 conditions)**: reuse the existing cached feature arrays `results/image_degradation_20261216/data/cache_<cond>.npz` (clean, bright_0.70/0.40/0.25, blur_1.5/3.0/5.0, patch_torso, patch_lower, jpeg_15) — no YOLO rerun needed to compare classifiers; report macro-F1, answer rate, frame coverage.
- **New S3 (to be added in A2.2)**: random per-joint missing (each joint-frame independently missing with probability p = 0.10 / 0.25 / 0.50, fixed seeds) + contiguous whole-side gaps with a real visibility mask; this is the training-distribution view the current baseline was never tested on.
- **Rule**: frozen baseline = the numbers in this file; new models are trained on the 225-clip train fold only (no test leakage); same split, same metrics; report accuracy, macro-F1, worst-group macro-F1, and frame coverage. Unanswered verdicts are counted as errors in the `*_unanswered_as_error` column of the JSON.

## 8. Caveats (kept explicit)

- No ground-truth keypoints in `activity_data.npz`: S2 `shift` is displacement vs clean YOLO output, not true error.
- Same subject(s), same room and clothing; synthetic degradation is not real environmental shift.
- Self-recorded clips are easy (clean macro-F1 0.989–1.000); the headroom for improvement is in missingness, not clean accuracy. Penn Action / GT-based joint evaluation belongs to Track B (paper).
- Baseline is frozen at v8.11; UI / demo work (A1, A3) does not change these numbers.
