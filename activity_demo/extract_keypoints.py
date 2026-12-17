# -*- coding: utf-8 -*-
"""
extract_keypoints.py —— 一个视频 = 一个样本（导师要求的数据格式）

== 这次改了什么（和上一版的本质区别）==
上一版：把一段 10 秒视频按 15 帧滑窗切成 ~20 个样本，每个样本都是
        "举着不动"的静态画面。导师原话：
        "This is a static pose, there is no change. This is not a data set."
这一版：一个 mp4（一次完整动作）= 一个样本，不做滑窗。
        先把动作之外的头尾静止裁掉，再把这段动作均匀重采样成 24 帧。
        24 帧 = 一次动作的完整序列，正好在导师说的"不超过 20~25 帧"之内。

== 数据流的每一步（记住这条链，答辩就靠它）==
mp4 ──逐帧读(skip 2, 30fps→15fps)──> 帧
帧  ──backend.process_frame──> 17 个关键点
17点 ──compute_features──> 36 维特征（1 帧 1 个）
36维序列 ──按运动量裁掉头尾静止──> 只留"正在动"的那一段
那一段 ──均匀重采样──> 固定 24 帧  ← 一个样本 (24, 36)
所有样本 ──堆叠──> (N, 24, 36) = npz 里的 X

== 输出 ==
data/sequences/activity_data.npz      训练用（X, y, groups, classes）
data/sequences/pose_features.csv      36 维特征表（每帧一行，导师要看的 CSV）
data/sequences/pose_keypoints.csv     17 点坐标表（归一化 0~1 的 x, y + conf，每帧一行）
vis/{视频名}_t*.jpg                   骨架画在画面上的截图（质检 + 演示）

== 运行 ==
.venv/bin/python activity_demo/extract_keypoints.py
.venv/bin/python activity_demo/extract_keypoints.py --raw-dir data/raw   # 看旧数据
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)   # 为了 import src.pose_backends
sys.path.insert(0, HERE)   # 为了 import features / vis / actions

from src.pose_backends import make_backend                                    # noqa: E402
from features import compute_features, feature_names, kps_to_array, KPT_NAMES  # noqa: E402
from vis import draw_skeleton                                                 # noqa: E402
from actions import NAMES, label_from_filename                                # noqa: E402

DEFAULT_RAW = os.path.join(HERE, "data", "raw_actions")
OUT_DIR = os.path.join(HERE, "data", "sequences")
OUT_NPZ = os.path.join(OUT_DIR, "activity_data.npz")
OUT_FEAT_CSV = os.path.join(OUT_DIR, "pose_features.csv")
OUT_KPT_CSV = os.path.join(OUT_DIR, "pose_keypoints.csv")
VIS_DIR = os.path.join(HERE, "vis")
MODEL_PATH = os.path.join(ROOT, "yolo11s-pose.pt")

TARGET_LEN = 24    # 每个样本固定 24 帧（导师：一次动作给 LSTM 不超过 20~25 帧）
TARGET_FPS = 15    # 有效采样帧率；按每个视频的真实 fps 自动算 skip，不假设摄像头一定是 30fps
PAD = 2            # 动作段两侧各留 2 帧，别把起手/收手切掉
MIN_FRAMES = 6


def kps_to_list(arr):
    """(17,3) 数组 → [{"name","x","y","conf"}, ...]，给 draw_skeleton 用。"""
    return [{"name": KPT_NAMES[i], "x": float(arr[i, 0]), "y": float(arr[i, 1]),
             "conf": float(arr[i, 2])} for i in range(17)]


def crop_and_resample(F, K, label_name, target_len):
    """裁掉头尾静止 + 重采样到固定帧数。

    F: (n,36) 特征   K: (n,17,3) 关键点
    返回 (Fr, Kr, s, e, note)；s/e 是裁剪后在原序列里的起止下标（闭区间）
    """
    n = len(F)
    v = np.linalg.norm(np.diff(F, axis=0), axis=1)     # 相邻帧运动量
    max_v = float(v.max()) if len(v) else 0.0
    thr = max(0.20 * max_v, 0.03)

    s, e, note = 0, n - 1, "整段"
    # 静止类（standing）不裁：它的信息就是"不动"，裁完就没了
    if label_name != "standing" and max_v > 0:
        hit = np.where(v > thr)[0]
        if len(hit) >= 3:
            s2 = max(0, int(hit[0]) - PAD)
            e2 = min(n - 1, int(hit[-1]) + PAD + 1)
            if e2 - s2 + 1 >= MIN_FRAMES:
                s, e = s2, e2
                note = f"裁掉头尾 {n - (e - s + 1)} 帧"

    Fs, Ks = F[s:e + 1], K[s:e + 1]
    m = len(Fs)

    # 均匀重采样（时间轴线性插值）
    src = np.linspace(0, m - 1, target_len)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, m - 1)
    w = (src - lo)[:, None]
    Fr = (Fs[lo] * (1 - w) + Fs[hi] * w).astype(np.float32)
    w3 = w[:, :, None]
    Kr = (Ks[lo] * (1 - w3) + Ks[hi] * w3).astype(np.float32)
    # 重采样用的源下标（用于回到原视频找截图对应的那一帧）
    return Fr, Kr, s, e, lo, f"{note}，{m}帧→{target_len}帧"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=DEFAULT_RAW, help="视频目录（默认 data/raw_actions）")
    ap.add_argument("--no-csv", action="store_true", help="不导出 CSV（只出 npz）")
    ap.add_argument("--no-vis", action="store_true", help="不存骨架截图")
    args = ap.parse_args()

    raw_dir = args.raw_dir if os.path.isabs(args.raw_dir) else os.path.join(HERE, args.raw_dir)
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(VIS_DIR, exist_ok=True)

    videos = sorted(glob.glob(os.path.join(raw_dir, "*.mp4")) +
                    glob.glob(os.path.join(raw_dir, "*.mov")))
    videos = [v for v in videos if label_from_filename(v)[0] is not None]
    if not videos:
        print(f"[错误] {raw_dir} 里没有合规视频。")
        print("       文件名必须是 {动作名}_{编号}.mp4，可用动作名：")
        print("       " + ", ".join(NAMES))
        return

    print(f"[信息] 找到 {len(videos)} 个视频（一个视频 = 一个样本），加载 YOLO ...")
    backend = make_backend("yolo", model_path=MODEL_PATH)

    X_list, y_list, g_list = [], [], []
    feat_rows, kpt_rows = [], []
    fnames = feature_names()
    n_skip = 0

    for vpath in videos:
        label, label_name = label_from_filename(vpath)
        stem = os.path.splitext(os.path.basename(vpath))[0]

        cap = cv2.VideoCapture(vpath)
        v_fps = cap.get(cv2.CAP_PROP_FPS)
        if not v_fps or v_fps <= 1:
            v_fps = 30.0
        skip = max(1, int(round(v_fps / TARGET_FPS)))   # 真实帧率 → skip，保证有效 ≈15fps
        feats, kparrs, kept_frames = [], [], []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % skip != 0:
                continue
            people = backend.process_frame(frame)
            if not people:
                continue                       # 这帧没人，丢掉（不补齐：宁缺勿错）
            f = compute_features(people[0]["keypoints"])
            if f is None:
                continue
            feats.append(f)
            kparrs.append(kps_to_array(people[0]["keypoints"]))   # (17,3)
            # 存半分辨率帧给截图用（不存全图，省内存）
            kept_frames.append(cv2.resize(frame, None, fx=0.5, fy=0.5))
        cap.release()

        if len(feats) < MIN_FRAMES:
            print(f"[跳过] {stem}: 有效帧只有 {len(feats)}（人太小/太靠边/挡太多）")
            n_skip += 1
            continue

        F = np.stack(feats)
        K = np.stack(kparrs)
        Fr, Kr, s, e, lo, note = crop_and_resample(F, K, label_name, TARGET_LEN)

        X_list.append(Fr)
        y_list.append(label)
        g_list.append(stem)

        # ---- CSV 行（导师要"pose 存成 CSV"）----
        for t in range(TARGET_LEN):
            feat_rows.append([stem, label, label_name, t] + [f"{v:.6f}" for v in Fr[t]])
            row = [stem, label, label_name, t]
            for i in range(17):
                row += [f"{Kr[t, i, 0]:.6f}", f"{Kr[t, i, 1]:.6f}", f"{Kr[t, i, 2]:.4f}"]
            kpt_rows.append(row)

        # ---- 骨架截图：从动作段里挑头/中/尾三帧，画在同一帧画面上 ----
        if not args.no_vis:
            for j in (0, TARGET_LEN // 2, TARGET_LEN - 1):
                src_i = s + int(lo[j])             # 回到原序列下标
                if src_i >= len(kept_frames):
                    src_i = len(kept_frames) - 1
                vis = draw_skeleton(kept_frames[src_i], kps_to_list(Kr[j]))
                cv2.putText(vis, f"{label_name} [{stem}] t={j}/{TARGET_LEN - 1}",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(VIS_DIR, f"{stem}_t{j:02d}.jpg"), vis)

        print(f"[提点] {stem:<24s} {label_name:<15s} {note}  (源 {v_fps:.0f}fps, skip {skip})")

    if not X_list:
        print("[错误] 没有可用样本。看 vis/ 里有没有截图：没有说明视频里根本没检测到人。")
        return

    X = np.stack(X_list)                 # (N, 24, 36)
    y = np.array(y_list, dtype=np.int64)
    g = np.array(g_list)
    np.savez(OUT_NPZ, X=X, y=y, groups=g, classes=np.array(NAMES))

    print(f"\n[完成] {len(y)} 个样本（每个 = 一次完整动作）→ {OUT_NPZ}")
    print(f"  X.shape = {X.shape}   (样本, 帧, 特征)")
    for i, n in enumerate(NAMES):
        c = int((y == i).sum())
        if c:
            print(f"  {n:<16s} {c:>3d}")
    missing = [NAMES[i] for i in range(len(NAMES)) if int((y == i).sum()) == 0]
    if missing:
        print(f"  [缺类] 还没有数据：{', '.join(missing)}（能训，但模型永远认不出它们）")
    if n_skip:
        print(f"  [跳过] {n_skip} 个视频没出样本，建议检查那些视频")

    if not args.no_csv:
        with open(OUT_FEAT_CSV, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample", "label", "action", "frame"] + fnames)
            w.writerows(feat_rows)
        with open(OUT_KPT_CSV, "w", newline="") as f:
            w = csv.writer(f)
            head = ["sample", "label", "action", "frame"]
            for n in KPT_NAMES:
                head += [f"{n}_x", f"{n}_y", f"{n}_conf"]
            w.writerow(head)
            w.writerows(kpt_rows)
        print(f"  CSV 特征表 → {OUT_FEAT_CSV}（{len(feat_rows)} 行）")
        print(f"  CSV 骨架表 → {OUT_KPT_CSV}（{len(kpt_rows)} 行）")

    print(f"  骨架截图 → {VIS_DIR}")
    print("\n下一步：.venv/bin/python activity_demo/train.py  然后  train_lstm.py")


if __name__ == "__main__":
    main()
