# Interim Comparison of Pose Estimation Backends for a Lightweight Activity-Recognition Pipeline

**Yihan Zhang (20616645)** · BSc CSAI · Supervisor: Dr. Mujtaba Asad  
**Date:** 18 November 2026  
**Status:** Interim evidence — a **conditional 2D default is proposed (§5)**; the 3D stage is deferred and no final accuracy-based selection is made yet

---

## 1. Purpose and scope

Following the supervisor's guidance to gain *hands-on experience on different pose-based models* before choosing one, I built a small adapter layer that lets three pretrained pose estimators run through **one identical interface**, and compared them on the same five surveillance clips.

This document reports **interim evidence only**. In line with the supervisor's instruction ("don't choose one, try YOLO, then MediaPipe, then another, then judge"), the comparison covers three backends before any commitment is made. §5 proposes a **conditional default for the 2D prototype only** — it is a working default, not a final model selection, and will be re-tested after the Weeks 5–6 hands-on comparison. The comparison measures *detection behaviour, self-reported confidence, temporal stability and speed* — **not accuracy**, because no ground-truth landmark annotation exists yet (see §5.3). 3D is explicitly deferred by the supervisor and is not decided here.

This work supports Work Plan **Weeks 3–6** of my proposal: component selection, pose-extraction prototyping, and preprocessing standardisation.

## 2. Experimental protocol

| Item               | Setting                                                                                                                                                    |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data               | 5 clips from UCF-Crime, 320×240 @ 30 fps, real CCTV footage                                                                                                |
| Scenes             | convenience store (target domain); outdoor occlusion by a vehicle; extreme top-down parking-lot view; dim indoor multi-person; heavily compressed 8 s clip |
| Sampling           | `frame_skip = 2` → effective 15 fps; identical frames for all backends                                                                                     |
| Hardware           | MacBook, CPU only, Python 3.14                                                                                                                             |
| Execution          | **Sequential**, not parallel — parallel runs would distort the per-frame timing column                                                                     |
| Backends           | MediaPipe Pose Landmarker (33 pts + visibility), YOLO11s-pose + BoT-SORT (17 pts), RTMPose via `rtmlib` lightweight (17 pts)                               |
| Comparison points  | the 13 COCO keypoints shared by all three (nose / shoulders / elbows / wrists / hips / knees / ankles)                                                     |
| Interface contract | `process_frame(frame) -> [{person_id, keypoints:[{name, x, y, conf}]}]`, coordinates normalised to 0–1                                                     |
| Metrics            | detection rate, wrist confidence, wrist jitter (std of frame-to-frame displacement), spike % (displacement > 3× median), ms/frame                          |

**Why a unified interface:** adding the third backend required ~30 lines of adapter code and one line in the factory; the main loop did not change. This makes the comparison a *single-variable* comparison (only the pose model differs).

## 3. Results

### 3.1 Target-domain scene (Shoplifting001, convenience store)

| Backend                     | Detection rate | Wrist conf | Wrist jitter | Spike % | ms/frame |
| --------------------------- | -------------- | ---------- | ------------ | ------- | -------- |
| YOLO11s-pose (+ BoT-SORT)   | **55.8%**      | **0.665**  | **0.0271**   | 16.0    | 37       |
| RTMPose (lightweight)       | 48.5%          | 0.387      | 0.0364       | 18.8    | 16       |
| MediaPipe (Pose Landmarker) | 28.9%          | 0.346      | 0.0463       | 16.6    | **9**    |

### 3.2 All five scenes (detection rate, %)

| Scene                                 | MediaPipe | RTMPose  | YOLO11s-pose |
| ------------------------------------- | --------- | -------- | ------------ |
| Shoplifting001 — store, target domain | 28.9      | 48.5     | **55.8**     |
| Stealing002 — outdoor, occlusion      | 13.3      | **24.6** | 14.4         |
| Stealing003 — extreme top-down        | 0.0       | **1.1**  | 0.1          |
| Fighting002 — dim, multi-person       | 9.4       | 10.1     | **18.5**     |
| Shooting001 — heavy compression       | 68.3      | 35.7     | **80.2**     |

Full per-scene, per-body-part detail is in `pose_backend_comparison.csv` (92 rows).

## 4. Key findings

1. **The earlier "MediaPipe is the most stable" conclusion was an artefact of the test footage.** On a 1080p close-up clip it reached ~95% detection and the lowest jitter; on 320×240 CCTV it falls to 28.9% and to **0% under an extreme top-down view**. Its detector-and-crop design is built for near-field single-person input, so small persons in a wide shot fail at the detection stage. This is a structural limitation, not a tuning issue.
2. **Confidence and detection rate are coupled and must be reported together.** YOLO is conservative (only emits a person when confident), so its confidence values are inherently high; RTMPose is permissive, so its confidence is inherently low. Comparing `conf` across models without also reporting detection rate would be misleading.
3. **An evaluation-pitfall was found and fixed: empty-scene hallucination.** The RTMPose detector returns a top-1 box even on frames with no person, and the pose model then produces a full skeleton on the background (signature: all 17 keypoint scores uniformly ≈ 0.2). Before filtering, this produced a *false 100% detection rate*, including a full-size hallucinated skeleton on an empty parking-lot frame (verified by overlaying the skeleton on the original frame). I added a mean-keypoint-score gate (threshold 0.3) in the adapter; Stealing003 then dropped from a false 100% to 1.1%, consistent with the other two backends. **Implication for my evaluation plan: detection-rate metrics must be protected against permissive models inflating their own numbers.**
4. **Extreme camera elevation defeats all three backends** (0–1.1%). Camera placement is therefore part of the pipeline specification, not a neutral detail — relevant to my dataset-selection criteria (§8.2 of the proposal).
5. **Speed ranking:** MediaPipe 7–9 ms, RTMPose 16–18 ms, YOLO 36–37 ms (includes BoT-SORT tracking). The 143 ms figure for the 8-second clip is a warm-up artefact over only 126 processed frames and is excluded from speed comparisons.

## 5. Conclusion and staged recommendation

### 5.1 2D phase — actionable now (short term)

Within the supervisor's *"2D landmarks first"* scope, **YOLO11s-pose (+ BoT-SORT) is the recommended default backend for the 2D prototype**, on the evidence currently available:

| Evidence (target-domain clip Shoplifting001) | YOLO11s-pose | RTMPose | MediaPipe |
| ------------------------------------------- | ------------ | ------- | --------- |
| Detection rate                              | **55.8%**    | 48.5%   | 28.9%     |
| Wrist confidence                            | **0.665**    | 0.387   | 0.346     |
| Wrist jitter (lower is better)              | **0.0271**   | 0.0364  | 0.0463    |

It is also the best detector in **3 of the 5** scenes (§3.2) and supplies stable multi-person track IDs out of the box, which the sequence-building stage requires. RTMPose is retained as the fallback (fastest useful alternative at 16 ms/frame). **MediaPipe is not recommended as a standalone 2D backend for CCTV-scale footage**: its detector-and-crop design fails at the detection stage on small or overhead persons (28.9% target domain, 0% extreme top-down), which is a structural limitation rather than a tuning issue (§4, finding 1).

**This is a working default, not a final selection.** Confidence in this recommendation is **low-to-moderate** (see §5.3). It will be re-confirmed after the Weeks 5–6 comparison and after ground-truth checks. The adapter interface is kept precisely so the default can still be swapped without changing the main loop.

### 5.2 3D phase — deferred, no decision taken (medium/long term)

3D is **out of scope for this comparison** and the supervisor has explicitly postponed it. **No 3D backend is selected here.** If a depth cue is later required, the leading *candidate* is a top-down cascade:

> `YOLO11 detection + BoT-SORT tracking` → `per-person crop (with padding)` → `MediaPipe Pose Landmarker (33 landmarks, incl. z and visibility)` → `map crop coordinates back to full frame`

YOLO contributes stable multi-person IDs; MediaPipe contributes denser landmarks plus the extra depth/visibility channels. Three risks must be resolved before this can become a decision:

1. **MediaPipe `z` is pseudo-3D, not metric 3D.** It is a *relative* depth referenced to the hip centre, on roughly the same scale as `x`; it is not a real-world 3D coordinate and cannot substitute for a true 3D pose estimator. If the project requires genuine 3D, the correct route is a 2D→3D lifting model (e.g. VideoPose3D / MotionBERT) or multi-view input — not MediaPipe `z`. This must be clarified against the proposal wording before any 3D commitment.
2. **Cropping does not fix MediaPipe's weakness.** MediaPipe re-runs its own detector on each crop; tight crops truncate limbs (padding + coordinate re-mapping needed), and the low detection rate on small/overhead persons is a detector-stage failure that persists after cropping.
3. **Efficiency cost.** Two inference passes per frame (YOLO + one MediaPipe call per tracked person) move latency from ~37 ms toward ~37 + N×9 ms, which must be reported against the proposal's efficiency metric (§9).

The accurate statement is therefore: **"YOLO + MediaPipe is the leading *candidate* for the deferred 3D stage" — not "a better 3D solution" and not a decided one.** No accuracy, PCK or robustness comparison of any 3D configuration has been run.

### 5.3 Data scope and what this evidence does *not* support

- **Sample:** 5 clips, one dataset (UCF-Crime), 320×240 @ 30 fps, `frame_skip = 2` → 15 fps effective, CPU only, Python 3.14. **Only one clip (Shoplifting001) represents the target convenience-store domain.**
- **Metrics are proxies:** detection rate, self-reported confidence, frame-to-frame jitter, spike rate, latency. **No accuracy, PCK or downstream activity-recognition macro-F1 is reported** — no ground-truth landmark labels exist yet.
- **Confidence is not calibrated across backends** (§4, finding 2); `conf` is only interpretable alongside detection rate.
- **Known confounds:** camera elevation defeats all three backends (§4, finding 4); permissive models can inflate detection rate via empty-scene hallucination (§4, finding 3). Both are dataset/pipeline risks, not model rankings.
- **Conclusion confidence: low-to-moderate.** §5.1 is a direction for the prototype, not an experimental result.

### 5.4 Next steps (aligned with the proposal work plan)

1. **Weeks 3–4** — finalise dataset + gap statement; add more target-domain clips so the 2D default rests on more than one clip.
2. **Weeks 5–6** — run the 2D landmark prototype end-to-end; keep the adapter contract so the default remains swappable.
3. **Weeks 7–8** — video-level split + non-temporal baseline; add ground-truth landmark checks (PCK) and downstream macro-F1 before treating any backend as final.
4. **Explicitly frozen until the 2D prototype is signed off:** 3D / pseudo-3D handling, true LSTM/GRU training, top-down re-extraction, and MoveNet benchmarking. The confidence-aware handling direction is sketched separately in `results/confidence_aware_method_sketch.md` (supports proposal §8.5); only its Stage 1 — a bone-normalised velocity gate — is in scope for the 2D phase, with implementation in Weeks 7–8.

## 6. Reproducibility

```bash
# From the project root, sequential (timing fairness):
for v in Shoplifting001_x264 Stealing002_x264 Stealing003_x264 Fighting002_x264 Shooting001_x264; do
  for b in mediapipe yolo rtmpose; do
    .venv/bin/python benchmark/run_benchmark.py \
      --video data/raw_videos/$v.mp4 --backend $b --frame-skip 2
  done
done
.venv/bin/python benchmark/evaluate.py "benchmark/results/*_x264__*.csv"
```

Code: `src/pose_backends.py`, `benchmark/run_benchmark.py`, `benchmark/evaluate.py`.  
Raw per-frame CSVs and timing logs: `benchmark/results/`.
