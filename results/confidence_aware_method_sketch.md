# Confidence-Aware Keypoint Handling — Method Sketch

**Yihan Zhang (20616645)** · BSc CSAI · Supervisor: Dr. Mujataba Asad  
**Date:** 18 November 2026  
**Status:** Direction sketch only — **not implemented, no results yet**. Supports proposal §8.5 (confidence-aware strategy vs. a baseline); implementation is scheduled for **Weeks 7–8**, after the 2D landmark prototype is signed off. Read together with `results/metrics/Pose_Backend_Selection_Report.md`.

---

## 1. Why this is needed

The backend comparison (`Pose_Backend_Selection_Report.md`, §4) shows two distinct failure modes that raw `conf` cannot separate:

- **F1 — conservative-but-high-conf (YOLO).** YOLO emits a person only when confident, so its reported `conf` is inherently high. A high `conf` therefore does **not** mean the keypoint is correctly placed — it means YOLO decided the person exists. Point-level jitter (wrist σ = 0.0271 in normalised coords on the target clip) and sudden re-localisation during occlusion / ID hand-off still occur *at high conf*.
- **F2 — hallucination (permissive models).** RTMPose returns a top-1 box even on empty frames and a full skeleton on the background (uniform keypoint scores ≈ 0.2); this was caught by a mean-score gate in the adapter, not by `conf`.

**The three mechanisms below target F1 (point localised but wrong/jumpy), not F2 (no person, skeleton fabricated).** F2 is already handled at the adapter level by the mean-score gate; it is out of scope here. Mixing the two would mis-state the problem.

## 2. Scope of this sketch

- **Stage 1 — bone-normalised velocity gate: 2D phase, the only mechanism to be tried now.**
- **Stage 2 — bone-length soft prior: deferred to the 3D phase.**
- **Stage 3 — cross-model disagreement vote: deferred to the 3D phase, aligned with the YOLO+MediaPipe top-down candidate in §5.2 of the selection report.**

All 3D items are postponed per the supervisor's "2D landmarks first" instruction and the selection report §5.2; they are listed here only as the planned continuation, not as current work.

## 3. Stage 1 — bone-normalised velocity gate (2D, now)

### 3.1 Mechanism

For each tracked person and each keypoint *k* with a valid coordinate at frames *t* and *t−1*:

```
disp_t      = || p_k(t) − p_k(t−1) ||            # in normalised [0,1] image coords
bone_scale  = || hip_mid − shoulder_mid ||_t      # torso length, same frame, normalised
v_t         = disp_t / bone_scale                 # bone-normalised displacement
if v_t > τ:  flag keypoint k at frame t as suspect → trigger imputation
```

Normalising by torso length removes the projection-scale dependence: the same physical motion produces different pixel displacements for a near large person and a far small one, but a roughly comparable *fraction-of-torso* displacement.

### 3.2 What this gate catches and does not catch

- **Catches:** large single-frame re-localisation — occlusion recovery, ID hand-off (BoT-SORT re-assigning a track), detector flip between two body parts. These are the dominant "high-conf but wrong" failures in surveillance footage.
- **Does NOT catch:** the high-frequency micro-jitter YOLO exhibits (wrist σ ≈ 0.0271). Micro-jitter is below the gate threshold; it is better handled by a temporal smoothing pass (e.g. moving median / exponential smoothing) applied *after* the gate, not by the gate itself. The two are complementary, not substitutes.

### 3.3 Trigger action (imputation)

Pipeline is offline (recorded video), so a causal one-frame lag is acceptable and a future frame is available:

- **Default:** replace `p_k(t)` with the linear interpolation of `p_k(t−1)` and `p_k(t+1)` (if `t+1` is also valid).
- **Fallback (consecutive triggers):** hold `p_k(t)` = `p_k(t−1)` and mark the segment `[t, t+n]` as *imputed, low-trust* up to a cap *n* (e.g. 3 frames). Beyond the cap the whole keypoint track for that person is flagged unreliable rather than indefinitely extrapolated, so imputed values cannot silently poison a sequence fed to the classifier.

### 3.4 Open questions (to resolve in Weeks 7–8, not now)

1. **Threshold τ.** It must be data-driven, not guessed. Plan: fit the empirical distribution of `v_t` on a clean near-field clip and set τ at a high percentile (e.g. 99th) or at a biomechanical ceiling (max wrist speed ≈ 10 m/s ⇒ ≈ 0.66 torso-lengths per frame at 15 fps; τ ≈ 0.5–1.0 is the plausible range, to be confirmed).
2. **Interaction with the downstream sequence.** Imputed frames must be visible to the BiLSTM as a separate `imputed_mask` channel or as a lower confidence weight, so the model can learn to distrust them — otherwise imputation hides the very signal it should flag.
3. **Per-keypoint vs. per-person.** Wrists and ankles move fast and need a looser τ; shoulders and hips are slow and need a tighter τ. A single global τ is a first cut only.
4. **Evaluation.** The gate itself is a hyper-parameterised module; per proposal §9 it must be reported as an **ablation** (pipeline with vs. without the gate) on macro-F1, not on proxy jitter metrics alone.

## 4. Stage 2 — bone-length soft prior (3D, deferred)

### 4.1 Direction

Bone lengths are constant in 3D, but **their 2D projections are not**: an arm pointing toward the camera projects far shorter than an arm parallel to the image plane. A hard absolute-length threshold therefore mis-classifies legitimate foreshortening as error.

### 4.2 Planned form (sketch only)

- Use **bone-length ratios** (upper-arm : forearm : thigh : shin), which are more stable under viewpoint change than absolute lengths.
- Apply as a **temporal median ± tolerance** per track, i.e. a soft prior that down-weights an outlying bone, not a hard flag that overwrites it.
- **Limit:** most reliable only once a stable per-person median exists (needs a warm-up window); weak for short tracks.

## 5. Stage 3 — cross-model disagreement vote (3D, deferred)

### 5.1 Direction

When both YOLO and MediaPipe detect the **same person** in the same frame, a keypoint where YOLO reports high `conf` but MediaPipe reports low `visibility` is a candidate for YOLO fabrication, and the MediaPipe reading (or imputation) is preferred.

### 5.2 Two non-negotiable preconditions

1. **Both models must have detected the same person.** MediaPipe's detection rate on CCTV-scale footage is 28.9% on the target clip and 0% under extreme top-down (selection report §3.2, finding 1). Where MediaPipe has not detected a person at all, its low `visibility` is the absence of a detection, **not evidence that the keypoint is absent** — it cannot be used to veto YOLO. The vote is keypoint-level and only valid inside the intersection of both models' detections.
2. **This is the top-down cascade.** Running YOLO + per-crop MediaPipe simultaneously is exactly the top-down configuration that the selection report §5.2 lists as the leading 3D *candidate* (with its three stated risks: pseudo-3D `z`, crop re-detection failure on small persons, and the ≈ 37 + N×9 ms efficiency cost). Stage 3 is therefore not an independent add-on; it is the confidence-aware layer *inside* that candidate, and inherits all of its risks and cost.

## 6. Relation to the proposal

- **§8.5:** this sketch is the confidence-aware strategy; the comparison baseline is the same pipeline with the gate disabled (Stage 1 off).
- **§9 metrics:** the gate is evaluated by ablation (with vs. without) on macro-F1 / per-class PR, plus a reliability sub-metric (fraction of imputed frames per track). Proxy jitter metrics are for diagnostics only.
- **§7 (closed-set activity recognition, 3–5 classes):** the gate operates on the pose stream feeding the classifier; it does not change the recognition task definition.

## 7. Status

No code, no threshold values, no results. This document fixes the **direction and the failure-mode boundaries** so that the Weeks 7–8 implementation starts from a stated hypothesis rather than from a vague "use confidence". Stage 1 is the only part in scope for the near term; Stages 2–3 are 3D-phase placeholders and will be revisited if/when the 3D candidate is activated.
