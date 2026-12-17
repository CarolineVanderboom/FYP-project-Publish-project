#!/usr/bin/env python3
"""2D end-to-end sanity check.

Pipeline: YOLO keypoints (already in benchmark/results/*_yolo11s-pose.csv)
          -> per-person time-ordered windows (seq_len sampled frames)
          -> label each window normal/abnormal using event_bounds.json
          -> RandomForest classifier, leave-one-video-out
          -> accuracy / macro-F1 / per-class recall / confusion matrix

This is a SANITY CHECK, not a final baseline: 3 videos, hand-marked event
bounds, ID drift untreated, no hyperparameter tuning. It only proves the
pipeline runs end-to-end and produces a measurable signal.

Prerequisite: fill benchmark/event_bounds.json with abnormal_start/abnormal_end
(seconds) for each video.

Run:  .venv/bin/python benchmark/sanity_check.py
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             confusion_matrix, classification_report)

ROOT = "/Users/zhangyihan/FYP_Confidence_Pose"
CSV_DIR = os.path.join(ROOT, "benchmark/results")
EVENT_BOUNDS = os.path.join(ROOT, "benchmark/event_bounds.json")
OUT_MD = os.path.join(ROOT, "results/metrics/sanity_check_results.md")
os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)

VIDEOS = ["Shoplifting001_x264", "Stealing002_x264", "Fighting002_x264"]
KP13 = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle"]
SEQ_LEN = 15      # ~1s at effective 15 fps
STEP = 5          # overlap
FPS = 30.0        # original video fps; frame_idx in CSV is the original frame number


def load_bounds():
    b = json.load(open(EVENT_BOUNDS))
    out = {}
    for v in VIDEOS:
        e = b[v]
        s, eend = e["abnormal_start"], e["abnormal_end"]
        if s is None or eend is None:
            out[v] = None
        else:
            out[v] = (float(s), float(eend))
    return out


def label_for_frame(frame_idx, bounds):
    if bounds is None:
        return None
    t = frame_idx / FPS
    s, e = bounds
    return "abnormal" if s <= t <= e else "normal"


def build_windows(video, bounds):
    csv = os.path.join(CSV_DIR, f"{video}__yolo11s-pose.csv")
    df = pd.read_csv(csv)
    df = df[df.kp_name.isin(KP13)]
    windows = []
    for pid, sub in df.groupby("person_id"):
        sub = sub.sort_values("frame_idx")
        per_frame = {}
        for fidx, g in sub.groupby("frame_idx"):
            vec = []
            for kp in KP13:
                row = g[g.kp_name == kp]
                if len(row):
                    vec.extend([float(row.x.iloc[0]), float(row.y.iloc[0])])
                else:
                    vec.extend([-1.0, -1.0])  # missing joint marker
            per_frame[int(fidx)] = vec
        flist = sorted(per_frame.keys())
        for i in range(0, len(flist) - SEQ_LEN + 1, STEP):
            wframes = flist[i:i + SEQ_LEN]
            mid = wframes[len(wframes) // 2]
            lab = label_for_frame(mid, bounds)
            if lab is None:
                continue
            feat = []
            for f in wframes:
                feat.extend(per_frame[f])
            windows.append({
                "video": video, "person_id": int(pid),
                "feat": feat, "label": lab, "mid_frame": mid
            })
    return windows


def main():
    bounds_all = load_bounds()
    missing = [v for v, b in bounds_all.items() if b is None]
    if missing:
        print("ERROR: event_bounds.json has null bounds for: " + ", ".join(missing))
        print("Open benchmark/event_bounds.json, fill abnormal_start/abnormal_end in seconds.")
        return

    all_w = []
    for v in VIDEOS:
        w = build_windows(v, bounds_all[v])
        print(f"{v}: {len(w)} windows")
        all_w.extend(w)
    if not all_w:
        print("No windows built. Check that person tracks have >= %d frames." % SEQ_LEN)
        return

    df = pd.DataFrame(all_w)
    X = np.array(df.feat.tolist())
    y = np.array(df.label)
    videos = np.array(df.video)

    print(f"\nTotal windows: {len(df)}  (normal={sum(y=='normal')}, abnormal={sum(y=='abnormal')})")

    fold_rows = []
    all_y_true, all_y_pred = [], []
    for test_v in VIDEOS:
        tr = videos != test_v
        te = videos == test_v
        if tr.sum() == 0 or te.sum() == 0:
            continue
        clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        yp = clf.predict(X[te])
        all_y_true.extend(y[te]); all_y_pred.extend(yp)
        fold_rows.append({
            "test_video": test_v,
            "n_test": int(te.sum()),
            "accuracy": accuracy_score(y[te], yp),
            "macro_f1": f1_score(y[te], yp, average="macro", labels=["normal", "abnormal"]),
            "recall_normal": recall_score(y[te], yp, pos_label="normal", labels=["normal", "abnormal"]),
            "recall_abnormal": recall_score(y[te], yp, pos_label="abnormal", labels=["normal", "abnormal"]),
        })

    folds = pd.DataFrame(fold_rows)
    overall_acc = accuracy_score(all_y_true, all_y_pred)
    overall_f1 = f1_score(all_y_true, all_y_pred, average="macro", labels=["normal", "abnormal"])
    overall_recall = recall_score(all_y_true, all_y_pred, average=None, labels=["normal", "abnormal"])
    cm = confusion_matrix(all_y_true, all_y_pred, labels=["normal", "abnormal"])

    # write markdown
    L = []
    L.append("# 2D End-to-End Sanity Check Results\n")
    L.append("**Date:** 19 November 2026  \n")
    L.append("**Status:** Sanity check, NOT a final baseline.  \n")
    L.append(f"**Data:** 3 UCF-Crime clips (Shoplifting001 / Stealing002 / Fighting002), "
             f"YOLO11s-pose keypoints, frame_skip=2 (effective 15 fps).  \n")
    L.append(f"**Windows:** {len(df)} total (seq_len={SEQ_LEN} sampled frames ~1s, step={STEP}). "
             f"normal={int(sum(np.array(y)=='normal'))}, abnormal={int(sum(np.array(y)=='abnormal'))}.  \n")
    L.append(f"**Features:** {X.shape[1]}-d (={SEQ_LEN} frames x {len(KP13)} joints x 2 coords), "
             f"missing joints = -1.  \n")
    L.append(f"**Classifier:** RandomForest (100 trees, class_weight=balanced).  \n")
    L.append(f"**Split:** leave-one-video-out, 3 folds.  \n")
    L.append(f"**Event bounds:** hand-marked in event_bounds.json (normal = before/after event, "
             f"abnormal = during event).\n")
    L.append("\n## Overall (pooled across folds)\n")
    L.append(f"| Metric | Value |\n|---|---|")
    L.append(f"| Accuracy | {overall_acc:.3f} |")
    L.append(f"| Macro-F1 | {overall_f1:.3f} |")
    L.append(f"| Recall (normal) | {overall_recall[0]:.3f} |")
    L.append(f"| Recall (abnormal) | {overall_recall[1]:.3f} |")
    L.append("\n## Per-fold\n")
    L.append("| Test video | n_test | Accuracy | Macro-F1 | Recall(normal) | Recall(abnormal) |")
    L.append("|---|---|---|---|---|---|")
    for _, r in folds.iterrows():
        L.append(f"| {r.test_video} | {r.n_test} | {r.accuracy:.3f} | {r.macro_f1:.3f} | {r.recall_normal:.3f} | {r.recall_abnormal:.3f} |")
    L.append("\n## Confusion matrix (pooled, rows=true)\n")
    L.append("| | pred normal | pred abnormal |")
    L.append("|---|---|---|")
    L.append(f"| true normal | {cm[0][0]} | {cm[0][1]} |")
    L.append(f"| true abnormal | {cm[1][0]} | {cm[1][1]} |")
    L.append("\n## What this proves and what it does NOT\n")
    L.append("- **Proves:** the 2D pipeline runs end-to-end (pose -> window -> classifier -> metrics) "
             "and produces a measurable signal on shoplifting-style abnormal vs normal activity.\n")
    L.append("- **Does NOT prove:** generalisation. 3 clips, ID drift untreated, hand-marked bounds, "
             "no hyperparameter tuning, single dataset. macro-F1 here is a sanity signal, not a result.\n")
    L.append("- **Next (Weeks 5-8):** fix ID drift (tracker tuning), add the main dataset, proper "
             "video-level split, tune seq_len, add the velocity-gate confidence handling "
             "(see confidence_aware_method_sketch.md), then report macro-F1 as a real baseline.\n")
    L.append("\n## Reproduce\n")
    L.append("```bash\n# 1. fill benchmark/event_bounds.json\n# 2. run\n.venv/bin/python benchmark/sanity_check.py\n```\n")

    with open(OUT_MD, "w") as f:
        f.write("\n".join(L))
    print(f"\nWritten: {OUT_MD}")
    print(f"Overall: acc={overall_acc:.3f}  macro-F1={overall_f1:.3f}  "
          f"recall(abnormal)={overall_recall[1]:.3f}")


if __name__ == "__main__":
    main()
