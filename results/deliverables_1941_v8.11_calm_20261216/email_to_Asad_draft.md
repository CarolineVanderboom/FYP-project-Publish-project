**Subject:** Update: live-camera recordings and offline evaluation of the same live demo (v8.11)

Dear Dr Asad,

Following our discussion about the multi-person demo, I would like to share two sets of results on the same recording, together with the latest evaluation data:

**1. Live-camera recording (real-time recognition)**
- The live demo on 10 Dec (19:41) was recorded directly from the camera: both people in frame, 146.4 s, 12.4 fps.
- In this recording, the skeleton and per-person labels are the real-time recognition output drawn on the camera image.

**2. Retrained model and offline recognition version for the same recording**
- After that demo, I retrained the action models (RF + LSTM ensemble) using only my own 300 self-recorded clips (`activity_data.npz`, recorded before 10 Dec). The 10 Dec screen recording was never added to training or augmentation, so there is no test-set leakage; it is used strictly as a held-out recording for evaluation.
- I then re-ran the same pipeline (YOLO11s-pose + tracking → ghost filtering → per-person state machine → RF + LSTM ensemble) frame by frame on that same recording, producing an offline recognition version for it.
- Results on the scored span (0–132.6 s, 1639 frames):
  - both persons detected in **1608 / 1639 frames (98.1%)**;
  - **2 distinct person IDs, 0 ID switches**;
  - **54 finalized action segments** (29 left-position, 25 right-position), 4 abstentions;
  - over the full clip (1810 frames), both-person coverage reaches **1664 / 1810 (91.9%)** when short-gap display carry-over is included;
  - the individual verdicts were checked against the recording.
- Display note: the offline replay uses a clean black canvas showing only the re-run output. To avoid misleading colour flicker caused by highlighting inferred keypoints, the skeleton is kept uniformly green and a small corner tag marks frames where a landmark was briefly repaired or held. This is display-only; the verdicts and all evaluation numbers are unchanged.

**Files attached**
- `录屏2026-12-10 19.41.00.mov` — original live-camera screen recording;
- `multi_person_replay_1941_calm_v8.11.mp4` — offline re-run of the same recording (final calm-display render);
- `multi_person_live_1941.json` — raw per-frame evaluation data;
- `multi_person_live_eval_20261215.md` and `audit_1941_v8.11_20261215.md` — evaluation summary and audit.

Please let me know if you would like a different clip, a short highlight cut, or any further breakdown of the results.

Best regards,
Yihan Zhang
Student ID: 20616645
BSc Computer Science and Artificial Intelligence
