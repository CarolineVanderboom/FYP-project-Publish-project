# -*- coding: utf-8 -*-
"""
make_multiperson_reel.py —— A3 双人双动作并排演示素材生成器（2026-12-19）

用途：给 ui_demo.py 提供一条可复现的"两个人同时做不同动作"的视频文件输入。
做法：把 activity_demo/data/raw_actions/ 里两段单人自录 clip 并排拼成 1280×720
（每人 640×720 竖幅：按该 clip 人物中心横坐标裁切，避免黑边/半身出画），
按场景重复 action clip，使左右两人同场做**不同类别**动作；每个场景末尾
多垫 tail_hold 帧静止（让最后一段在切镜重置前完成停稳终判），场景间硬切
（ui_demo 的切镜检测会重置跟踪，和 A1 演示素材同机制）。

默认场景（左 / 右，均出自 raw_actions 训练/演示库，非真机双人同录）：
  1) squat_001        / biceps_curl_001
  2) jumping_jack_001 / shoulder_press_001
  3) arms_raised_001  / squat_002
每个场景 3 轮（rounds），每轮左右同时播放各自 clip（短的一侧重复末帧补齐）。

用法：
  .venv/bin/python activity_demo/make_multiperson_reel.py \
      --out results/fyp_A3_20261219/A3_multiperson_source.avi \
      --meta results/fyp_A3_20261219/a3_reel_manifest.json
  # 然后用 UI 录制（--model missing 为 A2.6 最终链）：
  .venv/bin/python activity_demo/ui_demo.py --model missing \
      --source results/fyp_A3_20261219/A3_multiperson_source.avi \
      --no-window --record --debug
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW_DIR = os.path.join(HERE, "data", "raw_actions")
YOLO_PATH = os.path.join(ROOT, "yolo11s-pose.pt")

W_OUT, H_OUT = 1280, 720
HALF_W = W_OUT // 2
FPS = 30.0
ROUNDS = 3
TAIL_HOLD = 30          # 场景末尾静止垫帧（≈1s@30fps，够 calm 终判）
DEFAULT_SCENES = [
    ("squat_001", "biceps_curl_001"),
    ("jumping_jack_001", "shoulder_press_001"),
    ("arms_raised_001", "squat_002"),
]


def _to_np(x):
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


def load_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError(f"empty video: {path}")
    return frames


def person_center_x(model, frames, conf=0.4, kpt_conf=0.3):
    """用 YOLO11s-pose 在 1/4、1/2、3/4 帧找人物中心 x（归一化），取中位数。

    直接 model.predict（不用 model.track），避免多个 clip 连续调用时
    跟踪器状态串扰导致漏检；找不到检测时退回画面中心 0.5。
    """
    xs = []
    for i in (len(frames) // 4, len(frames) // 2, 3 * len(frames) // 4):
        r = model.predict(frames[i], verbose=False, conf=conf)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            continue
        box_conf = _to_np(r.boxes.conf).reshape(-1)
        j = int(np.argmax(box_conf))
        xy = _to_np(r.keypoints.xyn)[j]
        kc = _to_np(r.keypoints.conf)[j]
        keep = kc >= kpt_conf
        if int(keep.sum()) >= 5:
            xs.append(float(xy[keep, 0].mean()))
    return float(np.median(xs)) if xs else 0.5


def fit_half(frame, cx):
    """按人物中心 cx（归一化）裁出 640×720 竖幅 panel，不压扁比例。

    原 clip 1280×720（16:9）→ 以人物为中心裁 640 宽（1:1 像素，不缩放），
    人物保持原大小、全身在 panel 内；裁切窗夹在画面内。
    """
    h, w = frame.shape[:2]
    scale = H_OUT / float(h)
    rw = int(round(w * scale))
    if scale != 1.0:
        frame = cv2.resize(frame, (rw, H_OUT), interpolation=cv2.INTER_AREA)
    else:
        frame = frame.copy()
    x0 = int(round(float(cx) * rw - HALF_W / 2.0))
    x0 = max(0, min(rw - HALF_W, x0))
    if rw < HALF_W:
        panel = np.zeros((H_OUT, HALF_W, 3), dtype=np.uint8)
        panel[:, :rw] = frame
        return panel
    return frame[:, x0:x0 + HALF_W].copy()


def clip_action(name):
    return "_".join(name.split("_")[:-1])


def build_reel(out_path, meta_path=None, scenes=None, rounds=ROUNDS,
               tail_hold=TAIL_HOLD, fps=FPS):
    scenes = scenes or DEFAULT_SCENES
    from ultralytics import YOLO
    model = YOLO(YOLO_PATH)

    cache = {}

    def get(name):
        if name not in cache:
            frames = load_frames(os.path.join(RAW_DIR, f"{name}.mp4"))
            cache[name] = (frames, person_center_x(model, frames))
        return cache[name]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fourcc = "FFV1" if out_path.lower().endswith(".avi") else "mp4v"
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), fps,
                         (W_OUT, H_OUT))
    if not vw.isOpened():
        raise RuntimeError(f"VideoWriter failed: {out_path} ({fourcc})")

    manifest = {"source": "activity_demo/make_multiperson_reel.py",
                "fps": fps, "width": W_OUT, "height": H_OUT,
                "rounds": rounds, "tail_hold": tail_hold,
                "scenes": [], "total_frames": 0}
    cursor = 0
    for sidx, (left, right) in enumerate(scenes, 1):
        fl, cl = get(left)
        fr, cr = get(right)
        start = cursor
        for _ in range(rounds):
            n = max(len(fl), len(fr))
            for i in range(n):
                a = fit_half(fl[min(i, len(fl) - 1)], cl)
                b = fit_half(fr[min(i, len(fr) - 1)], cr)
                vw.write(np.hstack([a, b]))
                cursor += 1
        if tail_hold > 0:
            a = fit_half(fl[-1], cl)
            b = fit_half(fr[-1], cr)
            tail = np.hstack([a, b])
            for _ in range(tail_hold):
                vw.write(tail)
                cursor += 1
        manifest["scenes"].append({
            "scene": sidx,
            "left": left, "right": right,
            "truth_left": clip_action(left),
            "truth_right": clip_action(right),
            "left_center_x": round(cl, 3),
            "right_center_x": round(cr, 3),
            "start_frame": start,      # 0-based, [start, end)
            "end_frame": cursor,
            "frames": cursor - start,
        })
        print(f"[场景 {sidx}] 左={left}({clip_action(left)}) "
              f"右={right}({clip_action(right)})  帧 {start}..{cursor - 1} "
              f"({cursor - start} 帧)")
    vw.release()
    manifest["total_frames"] = cursor
    print(f"[完成] {cursor} 帧 = {cursor / fps:.1f}s → {out_path} "
          f"({os.path.getsize(out_path) / 1e6:.1f} MB)")

    if meta_path:
        os.makedirs(os.path.dirname(os.path.abspath(meta_path)), exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"[清单] {meta_path}")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        ROOT, "results", "fyp_A3_20261219", "A3_multiperson_source.avi"))
    ap.add_argument("--meta", default=os.path.join(
        ROOT, "results", "fyp_A3_20261219", "a3_reel_manifest.json"))
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--tail-hold", type=int, default=TAIL_HOLD)
    args = ap.parse_args()
    build_reel(args.out, args.meta, rounds=args.rounds,
               tail_hold=args.tail_hold)


if __name__ == "__main__":
    main()
