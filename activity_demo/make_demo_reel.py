# -*- coding: utf-8 -*-
"""
make_demo_reel.py —— 把自录 300 条 clips 按类别均匀抽样拼成一条连续评审/演示视频。

用途：给 ui_demo.py 的视频文件输入做稳定、可复现的演示素材
（类别顺序固定：standing → arms_raised → squat → biceps_curl →
shoulder_press → jumping_jack，每类从排序后的 clips 里等间隔取 N 条）。

运行：
  .venv/bin/python activity_demo/make_demo_reel.py --per-class 9 \
      --out results/ui_recordings/demo_reel_6actions.mp4
  .venv/bin/python activity_demo/make_demo_reel.py --per-class 1 \
      --out results/ui_recordings/review_reel.mp4
"""
import argparse
import glob
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW_DIR = os.path.join(HERE, "data", "raw_actions")
CLASSES = ["standing", "arms_raised", "squat", "biceps_curl",
           "shoulder_press", "jumping_jack"]
W, H, FPS = 1280, 720, 30.0


def pick(clips, n):
    """等间隔取 n 条（n=1 取中间那条）。"""
    m = len(clips)
    if n >= m:
        return clips
    if n == 1:
        return [clips[m // 2]]
    idx = [round(i * (m - 1) / (n - 1)) for i in range(n)]
    return [clips[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=9)
    ap.add_argument("--out", default=os.path.join(
        ROOT, "results", "ui_recordings", "demo_reel_6actions.mp4"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (W, H))
    total = 0
    for cls in CLASSES:
        clips = sorted(glob.glob(os.path.join(RAW_DIR, f"{cls}_*.mp4")))
        chosen = pick(clips, args.per_class)
        cls_frames = 0
        for p in chosen:
            cap = cv2.VideoCapture(p)
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if fr.shape[1] != W or fr.shape[0] != H:
                    fr = cv2.resize(fr, (W, H))
                writer.write(fr)
                cls_frames += 1
            cap.release()
        total += cls_frames
        print(f"{cls:15s} {len(chosen):2d} clips  {cls_frames:4d} frames "
              f"({cls_frames / FPS:5.1f} s)")
    writer.release()
    print(f"total {total} frames = {total / FPS:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
