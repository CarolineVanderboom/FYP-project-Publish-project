#!/usr/bin/env python3
"""PCK computation: compares YOLO predictions against human-annotated GT.

Run AFTER you have annotated in pck_annotate.html and exported
gt_annotations.json into data/pck_frames/.

Run:  .venv/bin/python benchmark/pck_compute.py
"""
import json, os
import pandas as pd

ROOT = "/Users/zhangyihan/FYP_Confidence_Pose"
FRAMES_DIR = os.path.join(ROOT, "data/pck_frames")
PRED = os.path.join(FRAMES_DIR, "yolo_predictions.json")
GT = os.path.join(FRAMES_DIR, "gt_annotations.json")
OUT_MD = os.path.join(ROOT, "results/metrics/pck_results.md")
os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)

KP13 = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle"]


def dist(a, b):
    return ((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2) ** 0.5


def body_scale(kps):
    """Normalisation scale = shoulder width, fallback hip width, then 0.1."""
    ls, rs = kps.get("left_shoulder"), kps.get("right_shoulder")
    if ls and rs:
        return max(dist(ls, rs), 1e-6)
    lh, rh = kps.get("left_hip"), kps.get("right_hip")
    if lh and rh:
        return max(dist(lh, rh), 1e-6)
    return 0.1


def main():
    if not os.path.exists(GT):
        print(f"ERROR: {GT} not found.")
        print("Open data/pck_frames/pck_annotate.html, annotate, then click 'Export GT JSON'.")
        return
    pred = json.load(open(PRED))
    gt = json.load(open(GT))

    rows = []
    n_invisible = 0
    n_missing_pred = 0
    for stem, g in gt.items():
        if stem not in pred:
            print(f"WARN: {stem} in GT but not in predictions, skipped")
            continue
        pkps = pred[stem]["keypoints"]
        scale = body_scale(pkps)
        for kp in g.get("keypoints", []):
            name = kp["name"]
            if not kp.get("visible", True):
                n_invisible += 1
                continue
            if name not in pkps:
                n_missing_pred += 1
                continue
            d = dist(kp, pkps[name])
            rows.append({"stem": stem, "kp": name, "dist": d, "scale": scale})

    if not rows:
        print("No comparable keypoints. Check that GT and predictions cover the same frames.")
        return

    df = pd.DataFrame(rows)
    # Two normalisations
    df["pck_sw@0.5"] = df["dist"] <= 0.5 * df["scale"]
    df["pck_sw@1.0"] = df["dist"] <= 1.0 * df["scale"]
    df["pck_abs@0.05"] = df["dist"] <= 0.05
    df["pck_abs@0.10"] = df["dist"] <= 0.10

    overall = df[["pck_sw@0.5", "pck_sw@1.0", "pck_abs@0.05", "pck_abs@0.10"]].mean() * 100
    per_kp = df.groupby("kp")[["pck_sw@0.5", "pck_sw@1.0", "pck_abs@0.05", "pck_abs@0.10"]].mean() * 100
    per_video = df.groupby("stem")[["pck_sw@0.5", "pck_abs@0.10"]].mean() * 100

    # write markdown
    lines = []
    lines.append("# PCK Results — YOLO11s-pose vs human ground truth\n")
    lines.append(f"**Date:** 19 November 2026  \n")
    lines.append(f"**Sample:** {len(rows)} keypoints across {df.stem.nunique()} frames "
                 f"({df.kp.nunique()} joint types).  \n")
    lines.append(f"GT joints marked invisible (excluded): {n_invisible}.  \n")
    lines.append(f"Joints missing in YOLO output (excluded): {n_missing_pred}.  \n")
    lines.append(f"Normalisation: `shoulder_width = ||left_shoulder - right_shoulder||` "
                 f"(normalised coords); absolute = raw normalised distance.\n")
    lines.append("\n## Overall PCK\n")
    lines.append("| Metric | PCK (%) |\n|---|---|")
    for m in overall.index:
        lines.append(f"| {m} | {overall[m]:.1f} |")
    lines.append("\n## Per-keypoint PCK\n")
    lines.append("| Keypoint | PCK_sw@0.5 | PCK_sw@1.0 | PCK_abs@0.05 | PCK_abs@0.10 |")
    lines.append("|---|---|---|---|---|")
    for kp, r in per_kp.iterrows():
        lines.append(f"| {kp} | {r['pck_sw@0.5']:.1f} | {r['pck_sw@1.0']:.1f} | {r['pck_abs@0.05']:.1f} | {r['pck_abs@0.10']:.1f} |")
    lines.append("\n## Per-frame (PCK_sw@0.5 / PCK_abs@0.10)\n")
    lines.append("| Frame | PCK_sw@0.5 | PCK_abs@0.10 |")
    lines.append("|---|---|---|")
    for stem, r in per_video.iterrows():
        lines.append(f"| {stem} | {r['pck_sw@0.5']:.1f} | {r['pck_abs@0.10']:.1f} |")
    lines.append("\n## Reading the numbers\n")
    lines.append("- `pck_sw@0.5`: prediction within half a shoulder-width of GT — practical 'correct'.\n")
    lines.append("- `pck_sw@1.0`: within one shoulder-width — loose 'in the right area'.\n")
    lines.append("- `pck_abs@0.10`: within 10% of image diagonal — coarse.\n")
    lines.append("- Wrist/elbow typically lowest (fast-moving, occluded); hips/shoulders highest.\n")

    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"Written: {OUT_MD}")
    print(f"Overall: PCK_sw@0.5={overall['pck_sw@0.5']:.1f}%  PCK_abs@0.10={overall['pck_abs@0.10']:.1f}%")


if __name__ == "__main__":
    main()
