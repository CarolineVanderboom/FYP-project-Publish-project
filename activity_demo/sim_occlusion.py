# -*- coding: utf-8 -*-
"""
sim_occlusion.py —— 任务1探底实验：关键点缺失（腿出画）时识别退化多少

== 背景 ==
2026-12-03 组会导师任务1：项目主要目的是 detect the action, even if
some landmarks are missing。现状：上肢类做过"腿置零"训练增强，腿出画
照常识别；squat / jumping_jack 的判别全在腿上，腿出画 → 特征置零 →
落到 uncertain（被 HARD_CONF_MIN=0.55 拦住，不硬猜）。

== 这个脚本做什么（只探底，不改主线代码）==
把 raw_actions 视频每帧【底部裁掉 X%】模拟"站太近、下半身出画"，
重跑 YOLO → 同一份 PersonTracker 切段 → 三模型判定，输出：
  1. 各裁剪档位下每类的识别率（squat/jj 掉多少、上肢类应基本不掉）
  2. 裁剪后膝/踝/髋的 conf 统计 —— 髋是否仍然高置信
     （决定"躯干代理特征"路线有没有地基：髋可见 = 蹲深信号还在）
  3. raw 判定（不加 HARD_CONF_MIN 门控）—— 模型"想判什么"，
     区分"模型其实判对了但被门槛拦" vs "模型真的瞎了"

== 用法 ==
  .venv/bin/python activity_demo/sim_occlusion.py squat jumping_jack
  .venv/bin/python activity_demo/sim_occlusion.py --crops 0.2 0.3 0.4 --n 8
  .venv/bin/python activity_demo/sim_occlusion.py --all
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend            # noqa: E402
from actions import NAMES, label_from_filename        # noqa: E402
from live_demo import (PersonTracker, resample_predict,
                       CONF_MIN, HARD_CONF_MIN)       # noqa: E402
from features import IDX                              # noqa: E402

RAW = os.path.join(HERE, "data", "raw_actions")
YOLO_PATH = os.path.join(ROOT, "yolo11s-pose.pt")
MODEL_DIR = os.path.join(HERE, "models")

# 要监控 conf 的关键点（探底核心问题：腿出画后谁还活着）
WATCH_KPTS = ["left_hip", "right_hip", "left_knee", "right_knee",
              "left_ankle", "right_ankle"]


def _noop_predict(w):
    return 0, 0.0


def collect_segments(vpath, backend, crop_frac, conf_log, crop_after=0):
    """与 sim_live_check.collect_segments 同构，区别：
    1. 每帧先裁掉底部 crop_frac（模拟腿出画）；crop_after>0 时只从
       第 crop_after 帧才开始裁——模拟"先全身入镜站好、之后才腿出画"，
       这才是推理端 hold 补全能发挥的路径（腿有历史可 hold）
    2. 顺手记录每特征帧的膝/踝/髋 conf（探底数据）"""
    segs = []

    def sink(pid, F, verdict, raw_idx, prob, ankle_bad, merged):
        segs.append({"F": F, "merged": merged, "ankle_bad": ankle_bad})

    tr = PersonTracker(0, _noop_predict, 24, list(NAMES), sink)
    cap = cv2.VideoCapture(vpath)
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if crop_frac > 0 and frame_idx > crop_after:
            h = frame.shape[0]
            frame = frame[: int(h * (1.0 - crop_frac)), :]
        people = backend.process_frame(frame)
        if not people:
            tr.hard_reset()
            tr.missed += 1
            continue
        tr.missed = 0
        person = max(people, key=lambda p: float(
            np.mean([k.get("conf", 0.0) for k in p["keypoints"]])))
        # 探底：记录膝/踝/髋 conf（只记特征帧，与状态机口径一致）
        if frame_idx % 2 == 0:
            kconf = {k["name"]: k.get("conf", 0.0) for k in person["keypoints"]}
            conf_log.append({k: float(kconf.get(k, 0.0)) for k in WATCH_KPTS})
        tr.feed(frame_idx, person["keypoints"])
    cap.release()
    tr.flush()
    return segs


def load_predictors():
    import joblib
    import torch
    from train_lstm import LSTMClassifier

    clf = joblib.load(os.path.join(MODEL_DIR, "rf_model.joblib"))
    ckpt = torch.load(os.path.join(MODEL_DIR, "lstm_model.pt"),
                      map_location="cpu", weights_only=False)
    net = LSTMClassifier(input_dim=ckpt["input_dim"], hidden=ckpt["hidden"],
                         num_classes=ckpt.get("num_classes", 6),
                         num_layers=ckpt.get("num_layers", 1))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    def ens(w):
        p1 = clf.predict_proba(w.reshape(1, -1))[0]
        with torch.no_grad():
            x = torch.from_numpy(w.astype(np.float32)).unsqueeze(0)
            p2 = torch.softmax(net(x), dim=1)[0].numpy()
        p = (p1 + p2) / 2.0
        return int(p.argmax()), float(p.max())

    return ens


def hip_signal(seg):
    """段内髋相对肩中点的 y 变化幅度（蹲下时躯干前倾、髋相对肩变浅）。
    返回 (Δhip_y, 段中点 hip_y)：Δ大 = 有蹲的形状信号。"""
    F = seg["F"]
    hip_y = (F[:, IDX["left_hip"] * 2 + 1] + F[:, IDX["right_hip"] * 2 + 1]) / 2.0
    return float(hip_y.max() - hip_y.min()), float(np.median(hip_y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="*", default=None)
    ap.add_argument("--crops", nargs="*", type=float,
                    default=[0.0, 0.20, 0.30, 0.40])
    ap.add_argument("--n", type=int, default=8, help="每类抽前 n 个视频")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--crop-after", type=int, default=0,
                    help="从第几帧之后才开始裁剪（模拟先入镜后腿出画，"
                         "走推理端 hold 补全路径；0 = 全程裁剪）")
    args = ap.parse_args()

    labels = args.labels or ([l for l in NAMES] if args.all else
                             ["squat", "jumping_jack", "biceps_curl"])
    predict = load_predictors()
    backend = make_backend("yolo", model_path=YOLO_PATH)

    print(f"[探底] 类别: {labels}")
    print(f"[探底] 底部裁剪档位: {args.crops}（0 = 原帧基线），"
          f"crop_after={args.crop_after}（>0 = 先入镜后出画，走 hold 补全）")
    t0 = time.time()

    # results[crop][label] = {"ok": n, "total": n, "rows": [...]}
    results = {c: {} for c in args.crops}
    for crop in args.crops:
        for label in labels:
            vids = sorted(glob.glob(os.path.join(RAW, f"{label}_*.mp4")))[: args.n]
            ok = 0
            rows = []
            for vp in vids:
                stem = os.path.splitext(os.path.basename(vp))[0]
                conf_log = []
                segs = collect_segments(vp, backend, crop, conf_log)
                for s in segs:
                    r = resample_predict(s["F"], predict, 24)
                    if r is None:
                        continue
                    idx, prob = r
                    conf_min = CONF_MIN if not s["ankle_bad"] else max(CONF_MIN, HARD_CONF_MIN)
                    verdict = NAMES[idx] if prob >= conf_min else "uncertain"
                    good = verdict == label
                    ok += int(good)
                    rows.append({
                        "stem": stem, "verdict": verdict, "raw": NAMES[idx],
                        "prob": round(float(prob), 3),
                        "ankle_bad": bool(s["ankle_bad"]),
                        "seg_len": int(len(s["F"])),
                        "hip_d": round(hip_signal(s)[0], 2),
                    })
            # 该 (crop, label) 下膝/踝/髋的可见率（conf>=0.25 的帧占比）
            if conf_log:
                cl = {k: [row[k] for row in conf_log] for k in WATCH_KPTS}
                vis = {k: round(float(np.mean([c >= 0.25 for c in v])), 2)
                       for k, v in cl.items()}
                mean_c = {k: round(float(np.mean(v)), 2) for k, v in cl.items()}
            else:
                vis, mean_c = {}, {}
            results[crop][label] = {"ok": ok, "total": len(rows),
                                    "rows": rows, "vis": vis, "conf": mean_c}

    # ---- 打印报告 ----
    print(f"\n[探底] 跑完 {time.time() - t0:.0f}s。识别率汇总（ens，含门控）：")
    header = f"{'crop':>5s}  " + "  ".join(f"{l[:12]:>14s}" for l in labels)
    print(header)
    for crop in args.crops:
        cells = []
        for l in labels:
            r = results[crop][l]
            cells.append(f"{r['ok']:>3d}/{r['total']:<3d}({r['vis'].get('left_hip', 0):.0%}hip)"
                         if r["total"] else "  n/a")
        print(f"{crop:>5.2f}  " + "  ".join(f"{c:>14s}" for c in cells))

    print("\n[探底] 关键点可见率（conf>=0.25 的特征帧占比）& 平均 conf：")
    for crop in args.crops:
        for l in labels:
            r = results[crop][l]
            if not r["total"]:
                continue
            v, m = r["vis"], r["conf"]
            print(f"  crop={crop:.2f} {l[:14]:<15s} 髋vis={v.get('left_hip', 0):.0%}/"
                  f"{v.get('right_hip', 0):.0%} 膝vis={v.get('left_knee', 0):.0%}/"
                  f"{v.get('right_knee', 0):.0%} 踝vis={v.get('left_ankle', 0):.0%}/"
                  f"{v.get('right_ankle', 0):.0%} | 髋conf={m.get('left_hip', 0):.2f} "
                  f"膝conf={m.get('left_knee', 0):.2f}")

    print("\n[探底] 逐段明细（crop>0 且判错的段 + 全部 squat/jj 段）：")
    for crop in args.crops:
        for l in labels:
            for row in results[crop][l]["rows"]:
                interesting = (crop > 0 and row["verdict"] != l) or \
                              (l in ("squat", "jumping_jack") and crop > 0)
                if not interesting:
                    continue
                print(f"  crop={crop:.2f} {row['stem']:<22s} 判定={row['verdict']:<12s} "
                      f"raw={row['raw']:<14s} p={row['prob']:.2f} "
                      f"踝差={row['ankle_bad']} 段长={row['seg_len']} "
                      f"髋Δy={row['hip_d']}")

    # 存 JSON 供后续分析/写周报
    out = os.path.join(HERE, "results", "occlusion_probe.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    slim = {str(c): {l: {k: v for k, v in d.items() if k != "rows"} | {"rows": d["rows"]}
                     for l, d in lv.items()} for c, lv in results.items()}
    with open(out, "w") as f:
        json.dump(slim, f, indent=1, default=str)
    print(f"\n[保存] {out}")


if __name__ == "__main__":
    main()
