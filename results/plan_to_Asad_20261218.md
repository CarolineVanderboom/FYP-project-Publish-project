# Short plan — FYP track vs paper track

**To:** Asad
**From:** Yihan Zhang
**Date:** 18 December 2026

Thank you for the clarification. I will now run two tracks in parallel, sharing the same codebase and frozen pipeline:

- **FYP:** follow the project proposal, and add method(s) that keep action detection working when some pose points are missing; plus a simple UI and a multi-person, multi-action real-time demo on the existing pipeline.
- **Paper:** follow Idea 1 — calibrated joint-level reliability from confidence, motion residual and limb consistency, with bounded recovery and abstention, evaluated on Penn Action with Gate A at week 4.

## Track A — FYP (proposal + missing-pose robustness + demo)

| # | Work package | Output | When |
|---|---|---|---|
| A0 | Finalise and submit the interim report (submission 22 Dec, 15:00). No pipeline/model changes before submission. | Submitted interim report | 18–22 Dec |
| A1 | Simple UI on top of the existing `live_demo` pipeline: source selection (camera/video), start/stop, per-person skeleton overlay, current action + confidence, latency counter. Display layer only; no change to detection, features or classifiers. | Runnable UI + 2–3 min screen recording | Late Dec |
| A2 | Missing-pose-robust action detection: (i) missing-aware training augmentation — random joint/frame dropout and occlusion patches, applied only to the training split; (ii) a non-LSTM temporal model (TCN or small Transformer encoder) with visibility masks and confidence-weighted pooling; (iii) evaluation on the 75-clip test fold and the existing controlled-dropout protocol (clean macro-F1 0.989 for the ensemble; 1 s whole-side dropout 0.800). Keep the best configuration and report the ablation. | Method comparison table + ablation + updated baseline under missing keypoints | January |
| A3 | Multi-person, multi-action real-time demo: reuse the existing multi-person live pipeline (already validated on the 10 Dec two-person recording: 54 segments, one action per person, 0 ID switches) and surface it in the UI. | Live demo of two people doing different actions simultaneously | January |
| A4 | Stretch / only if you want it in FYP scope: extra action classes (treadmill, bench press, yoga) and/or IoT integration (edge device or sensor/cloud link). Data collection for new classes is the main cost. | Scoping note first; implementation only after your confirmation | TBD |

## Track B — Paper (Idea 1)

| # | Work package | Output | When |
|---|---|---|---|
| B1 | Penn Action feasibility check: licence and download, 5-class subset (squat, push-up, pull-up, sit-up, jumping-jack), 12-joint mapping from COCO-17, YOLO11s-pose detection rate and confidence distribution, per-class counts. | Short feasibility memo + joint mapping table | Late Dec |
| B2 | Joint-level evaluation with GT: PCK and joint-error AUROC for raw confidence vs calibrated multi-cue reliability on the official split. | Pilot numbers for Gate A | Early Jan |
| B3 | Gate A (week 4): if confidence alone gives AUROC ≥ 0.9 with very few high-confidence errors, the premise fails and we pivot to Idea 4/5; otherwise proceed with the multi-cue reliability score. | Gate A decision memo | Week 4 |
| B4 | If Gate A passes: calibrated reliability (logistic/MLP <10k params + isotonic calibration), bounded short-gap recovery (4–8 frames), reliability-gated abstention; baselines = raw confidence, CCNet-style calibration, interpolation, zero-fill. | Method + experiments for the paper | Jan–Feb |

## What I would like to confirm with you

1. For FYP, is the missing-pose-robust method in A2 the kind of addition you had in mind, or do you want a specific model family (e.g. a graph-based skeleton model)?
2. For IoT: do you mean edge deployment (Jetson/Raspberry Pi), sensor fusion, or cloud/network integration? This affects whether A4 is a literature section or an implementation.
3. Are treadmill / bench press / yoga required for the FYP demo, or stretch goals?
4. For Gate A, what would you count as "very few high-confidence errors" (e.g. high-confidence errors < 10% of all errors)?

## Immediate next step

I will submit the interim report by 22 Dec, then start A1 (UI) and B1 (Penn Action feasibility) in parallel, and report back with the UI recording and the feasibility memo in early January.
