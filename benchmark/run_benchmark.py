# -*- coding: utf-8 -*-
"""
run_benchmark.py —— 用指定 backend 跑一个视频，产出统一格式的关键点 CSV

用法（在项目根目录 FYP_Confidence_Pose 下执行）：
    .venv/bin/python benchmark/run_benchmark.py --backend mediapipe
    .venv/bin/python benchmark/run_benchmark.py --backend yolo

产出两个文件（在 benchmark/results/ 下）：
    <视频名>__<模型名>.csv        关键点数据（长格式，见下）
    <视频名>__<模型名>.timing.csv 每帧耗时（算速度用）

== 长格式 CSV：一行 = 一个关键点 ==
    video_name, frame_idx, person_id, model, kp_name, x, y, conf
例：
    test_video, 0, 7, yolo11s-pose, nose, 0.51, 0.20, 0.98
    test_video, 0, 7, yolo11s-pose, left_shoulder, 0.44, 0.35, 0.95

为什么用长格式而不是导师那种 34 列宽格式：
不同模型点数不同（17 vs 33），宽格式列数对不齐没法合并。
长格式随便几个模型的结果都能 cat 到一起，pandas 分析也最省事。
（以后喂 LSTM 时再透视回宽格式，一行代码的事。）
"""

import argparse
import csv
import os
import sys
import time

import cv2

# 让脚本既能从项目根目录跑，也能从 benchmark/ 目录跑
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pose_backends import make_backend  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="data/raw_videos/test_video.MOV",
                   help="输入视频路径")
    p.add_argument("--backend", required=True,
                   choices=["mediapipe", "yolo", "rtmpose", "movenet"],
                   help="用哪个姿态模型")
    p.add_argument("--out-dir", default="benchmark/results",
                   help="输出目录")
    p.add_argument("--frame-skip", type=int, default=1,
                   help="每几帧取 1 帧。对比实验统一用 1（不丢数据，公平）")
    p.add_argument("--num-poses", type=int, default=3,
                   help="MediaPipe 一帧最多检测几个人（YOLO 忽略此参数）")
    p.add_argument("--yolo-model", default="yolo11s-pose.pt")
    p.add_argument("--rtm-mode", default="lightweight",
                   help="RTMPose 档位: lightweight / balanced / performance")
    p.add_argument("--movenet-model", default="models/movenet_lightning.onnx",
                   help="MoveNet ONNX 文件路径（见 benchmark/MOVENET_SETUP.md）")
    p.add_argument("--movenet-scale", default="0-1", choices=["0-1", "0-255"],
                   help="MoveNet 输入缩放方式；首帧体检报警就换另一个试")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(args.video))[0]

    # ---- 建 backend（工厂按名字分发，主循环不关心具体模型）----
    if args.backend == "mediapipe":
        backend = make_backend("mediapipe",
                               model_path="pose_landmarker.task",
                               num_poses=args.num_poses)
    elif args.backend == "rtmpose":
        backend = make_backend("rtmpose", mode=args.rtm_mode)
    elif args.backend == "movenet":
        backend = make_backend("movenet",
                               model_path=args.movenet_model,
                               input_scale=args.movenet_scale)
    else:
        backend = make_backend("yolo", model_path=args.yolo_model)

    out_csv = os.path.join(args.out_dir, f"{video_name}__{backend.name}.csv")
    out_time = os.path.join(args.out_dir,
                            f"{video_name}__{backend.name}.timing.csv")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"打不开视频: {args.video}")

    n_processed = 0     # 真正处理的帧数
    n_detected = 0      # 至少检出一个人的帧数
    f_csv = open(out_csv, "w", newline="")
    w_csv = csv.writer(f_csv)
    w_csv.writerow(["video_name", "frame_idx", "person_id",
                    "model", "kp_name", "x", "y", "conf"])

    f_time = open(out_time, "w", newline="")
    w_time = csv.writer(f_time)
    w_time.writerow(["frame_idx", "ms", "n_persons"])

    frame_count = 0
    while True:
        ok, frame = cap.read()           # 读一帧（你学过的第一块）
        if not ok:
            break                        # 视频结束
        frame_count += 1
        if frame_count % args.frame_skip != 0:
            continue                     # 跳帧（对比实验默认不跳）

        t0 = time.perf_counter()
        people = backend.process_frame(frame)     # ← 接口合同的全部用法就这一行
        ms = (time.perf_counter() - t0) * 1000

        n_processed += 1
        if people:
            n_detected += 1

        for person in people:            # 拍扁写行（长格式）
            for kp in person["keypoints"]:
                w_csv.writerow([video_name, frame_count, person["person_id"],
                                backend.name, kp["name"],
                                round(kp["x"], 5), round(kp["y"], 5),
                                round(kp["conf"], 4)])
        w_time.writerow([frame_count, round(ms, 1), len(people)])

        if n_processed % 100 == 0:
            print(f"  已处理 {n_processed} 帧...")

    cap.release()
    f_csv.close()
    f_time.close()

    # ---- 打个小结（正式对比表由 evaluate.py 出）----
    import numpy as np
    times = np.loadtxt(out_time, delimiter=",", skiprows=1, usecols=1)
    print(f"""
[{backend.name}] 完成
  处理帧数:   {n_processed}
  检出帧数:   {n_detected}  (检出率 {n_detected / max(n_processed, 1) * 100:.1f}%)
  平均耗时:   {times.mean():.1f} ms/帧  (约 {1000 / times.mean():.1f} fps)
  数据落盘:   {out_csv}
""")


if __name__ == "__main__":
    main()
