# 2D End-to-End Sanity Check Results

**Date:** 19 November 2026  

**Status:** Sanity check, NOT a final baseline.  

**Data:** 3 UCF-Crime clips (Shoplifting001 / Stealing002 / Fighting002), YOLO11s-pose keypoints, frame_skip=2 (effective 15 fps).  

**Windows:** 359 total (seq_len=15 sampled frames ~1s, step=5). normal=122, abnormal=237.  

**Features:** 390-d (=15 frames x 13 joints x 2 coords), missing joints = -1.  

**Classifier:** RandomForest (100 trees, class_weight=balanced).  

**Split:** leave-one-video-out, 3 folds.  

**Event bounds:** hand-marked in event_bounds.json (normal = before/after event, abnormal = during event).


## Overall (pooled across folds)

| Metric | Value |
|---|---|
| Accuracy | 0.677 |
| Macro-F1 | 0.596 |
| Recall (normal) | 0.336 |
| Recall (abnormal) | 0.852 |

## Per-fold

| Test video | n_test | Accuracy | Macro-F1 | Recall(normal) | Recall(abnormal) |
|---|---|---|---|---|---|
| Shoplifting001_x264 | 263 | 0.681 | 0.595 | 0.266 | 0.974 |
| Stealing002_x264 | 54 | 0.722 | 0.521 | 1.000 | 0.712 |
| Fighting002_x264 | 42 | 0.595 | 0.589 | 0.909 | 0.484 |

## Confusion matrix (pooled, rows=true)

| | pred normal | pred abnormal |
|---|---|---|
| true normal | 41 | 81 |
| true abnormal | 35 | 202 |

## What this proves and what it does NOT

- **Proves:** the 2D pipeline runs end-to-end (pose -> window -> classifier -> metrics) and produces a measurable signal on shoplifting-style abnormal vs normal activity.

- **Does NOT prove:** generalisation. 3 clips, ID drift untreated, hand-marked bounds, no hyperparameter tuning, single dataset. macro-F1 here is a sanity signal, not a result.

- **Next (Weeks 5-8):** fix ID drift (tracker tuning), add the main dataset, proper video-level split, tune seq_len, add the velocity-gate confidence handling (see confidence_aware_method_sketch.md), then report macro-F1 as a real baseline.


## Reproduce

```bash
# 1. fill benchmark/event_bounds.json
# 2. run
.venv/bin/python benchmark/sanity_check.py
```
