# Multi-person detection — offline re-evaluation (2026-12-15)

> Note: this page is the **synthetic** side-by-side test (two single-person clips stitched).
> The real two-person live recordings are evaluated separately in
> `results/multi_person_live_eval_20261215.md`.

- Pipeline: `activity_demo/live_demo.py` v8.6 (`PersonTracker`), YOLO11s-pose (`model.track`, persist=True), RF+LSTM ensemble.
- Evaluation: `activity_demo/eval_multiperson.py` → `results/metrics/multi_person_eval.json`
- Protocol: two single-person recordings stitched side-by-side (letterbox, no stretch), 2 rounds per scene.
  3 scenes = 232 + 140 + 232 = **604 frames**.

## Summary

| Scene (left / right) | frames | frames with 2 persons | person_ids seen | ID switches | verdicts | correct |
|---|---:|---:|---|---:|---:|---:|
| squat / biceps_curl | 232 | 232 (100%) | 1, 2 | 0 | 3 | 3/3 |
| shoulder_press / jumping_jack | 140 | 138 (98.6%) | 3, 4 | 0 | 3 | 3/3 |
| arms_raised / standing | 232 | 228 (98.3%) | 4, 5, 6 | **1** | 2 | 1/2 |
| **total** | **604** | **598 (99.0%)** | **7 (expect 6)** | **1/3** | **8** | **7/8** |

## What the one failure is

Scene 3, left person (arms_raised):
- pid 5 alive frames 3..37, pid 6 alive frames 40..232 → **2-frame detection dropout (38-39) caused an ID switch**.
- The arms_raised action was therefore split into two partial segments.
- The surviving segment → raw prediction `standing` p=0.443 < CONF_MIN 0.45 → `uncertain`.
- Right person (standing) 1/1 correct; first two scenes unaffected.

## Note on the previously recorded "9/9"

`项目手册.md` listed 双人合成回归 9/9 from v6 (2026-12-03). Re-running the same script at v8.6 gives 8 verdicts / 7 correct, and one ID switch. The 9/9 is stale and has been corrected in the handbook.

## Root cause category

- Not a detector failure: detection was correct in ≥98.3% of frames in every scene.
- It is a **track-ID continuity** failure: a 2-frame dropout is enough for the YOLO tracker to assign a new ID; `live_demo` then treats the new ID as a new person and the in-flight segment is lost.
- This is the known "ID drift" item (§8 待办), now caught in a reproducible regression.

## Possible next step (not implemented, awaiting decision)

Short-window re-identification: when a new `person_id` appears, if it is spatially close to a tracker
that went `missed > 0` within the last K frames (and comparable body scale), reuse the old tracker
instead of creating a new one.
