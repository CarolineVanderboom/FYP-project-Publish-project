# 2D End-to-End Sanity Check Report

**Author:** Yihan Zhang
**Date:** 19 November 2026
**Status:** Sanity check — **NOT a final baseline.**

This report documents a first end-to-end run of the 2D pose pipeline on three UCF-Crime clips, in direct response to the supervisor's instruction to *"first complete [the prototype] with only 2D landmarks"*. It proves the pipeline runs and produces a measurable signal; it does **not** claim generalisation or a tuned result.

---

## 1. Motivation

Per the supervisor's feedback (try 2D first, defer 3D), this check answers two questions:

1. **Does the 2D pipeline run end-to-end?** (video → pose → window → classifier → metrics)
2. **Is there a measurable signal** separating abnormal from normal activity using only 2D keypoints?

It is explicitly **not** a baseline. A baseline requires a proper dataset split, hyperparameter tuning, ID-drift handling, and the main dataset (Weeks 5–8, see §6).

---

## 2. Method

### 2.1 Data
3 UCF-Crime clips, selected from the 5 used in the backend comparison (see `Pose_Backend_Selection_Report.md`). Stealing003 and Shooting001 were dropped (extreme top-down failure / 8 s too short).

| Clip | Duration | Keypoint source | Note |
|---|---|---|---|
| Shoplifting001_x264 | 145 s | YOLO11s-pose | target-domain clip |
| Stealing002_x264 | 117 s | YOLO11s-pose | outdoor, vehicle occlusion |
| Fighting002_x264 | 90 s | YOLO11s-pose | dim, multi-person |

### 2.2 Labels
Binary: **normal** vs **abnormal**. Event bounds were **hand-marked** by the author (frames before `abnormal_start` and after `abnormal_end` = normal; in between = abnormal).

| Clip | abnormal_start (s) | abnormal_end (s) | abnormal duration |
|---|---|---|---|
| Shoplifting001_x264 | 28 | 74 | 46 s |
| Stealing002_x264 | 29 | 72 | 43 s |
| Fighting002_x264 | 4 | 54 | 50 s |

### 2.3 Pipeline
1. **Pose extraction:** YOLO11s-pose (conditional default backend, see selection report §5.1), `frame_skip=2` (effective 15 fps).
2. **Windowing:** per `person_id`, sliding window `seq_len=15` sampled frames (~1 s), `step=5`.
3. **Features:** flatten 13 joints × 2 coords × 15 frames = **390-d**; missing joints encoded as `-1`.
4. **Classifier:** RandomForest (100 trees, `class_weight=balanced`). Chosen as a simple, non-temporal classifier to test whether 2D pose alone carries signal — **not** the proposed BiLSTM.
5. **Split:** leave-one-video-out, 3 folds.

### 2.4 Why RandomForest, not the BiLSTM
The proposed BiLSTM is the final model. For a sanity check, a non-temporal classifier is preferable: it isolates whether the *2D keypoints themselves* carry signal, without conflating it with sequence-model tuning. If RF fails to beat random, the BiLSTM would not either.

---

## 3. Results

### 3.1 Overall (pooled across 3 folds)

| Metric | Value |
|---|---|
| Accuracy | 0.677 |
| **Macro-F1** | **0.596** |
| Recall (normal) | 0.336 |
| Recall (abnormal) | 0.852 |

**Sample size:** 359 windows (normal = 122, abnormal = 237).

### 3.2 Per-fold

| Test video | n_test | Accuracy | Macro-F1 | Recall (normal) | Recall (abnormal) |
|---|---|---|---|---|---|
| Shoplifting001_x264 | 263 | 0.681 | 0.595 | 0.266 | 0.974 |
| Stealing002_x264 | 54 | 0.722 | 0.521 | 1.000 | 0.712 |
| Fighting002_x264 | 42 | 0.595 | 0.589 | 0.909 | 0.484 |

### 3.3 Confusion matrix (pooled, rows = true)

| | pred normal | pred abnormal |
|---|---|---|
| true normal (122) | 41 | 81 |
| true abnormal (237) | 35 | 202 |

---

## 4. Findings

### F1 — Pipeline runs and produces measurable signal
Accuracy 0.677 is well above the 0.50 random baseline and macro-F1 0.596 confirms the signal is not an artefact of class imbalance alone. **This answers both motivation questions affirmatively**: the 2D pipeline is functional and 2D keypoints carry discriminative information for abnormal vs normal activity.

### F2 — Classifier is biased toward abnormal (false-positive heavy)
66% of normal windows (81/122) are misclassified as abnormal. Root cause: the abnormal/normal sample ratio is ~2:1 (237 vs 122), and even with `class_weight=balanced` the classifier leans toward the majority class. **This is a known issue for sanity check — not a bug.** It will be addressed by proper split + class balancing + the velocity-gate confidence handling (see `confidence_aware_method_sketch.md`, Stage 1).

### F3 — Cross-behaviour generalisation is weak
When the model is trained on Shoplifting + Stealing and tested on Fighting, abnormal recall drops to **0.484** (nearly random). This is expected: shoplifting and fighting produce very different 2D motion patterns, and 3 clips cannot span the behaviour space. **This is the strongest argument that this is a sanity check, not a baseline** — generalisation claims require the main dataset and a proper video-level split.

### F4 — Per-fold variance is high
Shoplifting001 (the target-domain clip) shows abnormal recall 0.974 but normal recall 0.266 — the model essentially guesses "abnormal" for most of this video. Stealing002 is the most balanced fold. The variance across folds (±0.2 macro-F1) confirms that 3 clips are insufficient for a stable estimate.

---

## 5. What this proves and what it does NOT

**Proves:**
- The 2D pose pipeline runs end-to-end (pose → window → classifier → metrics).
- 2D keypoints carry a measurable signal for abnormal vs normal activity.
- The supervisor's "first complete with only 2D landmarks" instruction is satisfied as a prototype.

**Does NOT prove:**
- Generalisation. 3 clips, ID drift untreated, hand-marked bounds, single dataset.
- That macro-F1 0.596 is a result worth reporting as a baseline. It is a sanity signal only.
- That RandomForest is the right classifier. It was chosen to isolate 2D-keypoint signal, not as the proposed model.

**Confidence in findings:** moderate for F1 (pipeline functional), low-to-moderate for F2–F4 (sample size too small for stable estimates).

---

## 6. Next steps (Weeks 5–8)

1. **Main dataset selection and protocol** — candidate datasets under evaluation; selection criteria include avoiding extreme top-down angles (see selection report §4, finding 4).
2. **Proper video-level split** — replace leave-one-video-out on 3 clips with a real train/val/test split on the main dataset.
3. **Tracker tuning** — address ID drift (`object_{index}` pseudo-IDs, see selection report §3.2).
4. **Hyperparameter sweep** — `seq_len`, `step`, `frame_skip`, classifier choice.
5. **Velocity-gate confidence handling** (proposal §8.5) — Stage 1 of `confidence_aware_method_sketch.md`, in 2D scope.
6. **Report macro-F1 as a real baseline** — only after items 1–5.

### Explicitly deferred
3D / pseudo-3D handling, Stages 2–3 of the confidence-aware method (bone-length prior, cross-model voting), true LSTM/GRU training, MoveNet benchmarking.

---

## 7. Reproduce

```bash
# 1. Fill benchmark/event_bounds.json with event bounds (seconds) per clip.
# 2. Run:
.venv/bin/python benchmark/sanity_check.py
# 3. Output: results/metrics/sanity_check_results.md (raw metrics)
```

Source script: `benchmark/sanity_check.py`. Raw metrics file: `results/metrics/sanity_check_results.md`.
