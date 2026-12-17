# -*- coding: utf-8 -*-
"""
sim_distance.py —— 模拟"站远"对肩推识别的影响（诊断脚本）

把训练录像降采样（人变小 = 等效站远），跑与 live_demo 同构的状态机。
预期：人变小 → YOLO 腿部关键点噪声相对肩宽放大 → 特征抖动 → 误判。

用法：.venv/bin/python activity_demo/sim_distance.py shoulder_press 0.5
"""
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend      # noqa: E402
import sim_live_check as S                      # noqa: E402

RAW = os.path.join(HERE, "data", "raw_actions")
TMP = "/tmp/dist_test"


def downscale_video(src, scale):
    os.makedirs(TMP, exist_ok=True)
    out = os.path.join(TMP, f"ds_{scale}_{os.path.basename(src)}")
    cap = cv2.VideoCapture(src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * scale)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * scale)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        vw.write(cv2.resize(f, (w, h)))
        n += 1
    cap.release()
    vw.release()
    return out, n


def leg_conf_stats(vpath, backend):
    """统计视频中腿/腕关键点 conf 分布（诊断距离对检测质量的影响）。"""
    cap = cv2.VideoCapture(vpath)
    kn, an, wr = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        people = backend.process_frame(frame)
        if people:
            kconf = {k["name"]: k.get("conf", 0.0) for k in people[0]["keypoints"]}
            kn.append(min(kconf.get("left_knee", 0), kconf.get("right_knee", 0)))
            an.append(min(kconf.get("left_ankle", 0), kconf.get("right_ankle", 0)))
            wr.append(min(kconf.get("left_wrist", 0), kconf.get("right_wrist", 0)))
    cap.release()
    return (np.percentile(kn, 10), np.percentile(an, 10),
            np.percentile(kn, 50), np.percentile(an, 50),
            np.percentile(wr, 10))


def main():
    label = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in S.NAMES else "shoulder_press"
    scales = [float(a) for a in sys.argv[2:] if a.replace(".", "").isdigit()] or [1.0, 0.5, 0.35]
    preds = S.load_predictors()
    backend = make_backend("yolo", model_path=os.path.join(ROOT, "yolo11s-pose.pt"))
    vids = sorted(glob.glob(os.path.join(RAW, f"{label}_*.mp4")))[:12]
    print(f"[实验] {label} × {len(vids)} 个视频 × 缩放 {scales}", flush=True)

    for scale in scales:
        tot = ok_n = 0
        fails = []
        legstats = []
        for vp in vids:
            stem = os.path.splitext(os.path.basename(vp))[0]
            dvp, nframes = downscale_video(vp, scale)
            ls = leg_conf_stats(dvp, backend) if stem.endswith(("001", "010", "020")) else None
            if ls:
                legstats.append(ls)
            segs = S.collect_segments(dvp, backend)
            for s in segs:
                r = S.resample_predict(s["F"], preds["ens"])
                if r is None:
                    continue
                idx, prob = r
                conf_min = S.CONF_MIN if not s["ankle_bad"] else max(S.CONF_MIN, S.HARD_CONF_MIN)
                verdict = S.NAMES[idx] if prob >= conf_min else "uncertain"
                tot += 1
                if verdict == label:
                    ok_n += 1
                else:
                    fails.append(f"{stem}->{verdict}(raw={S.NAMES[idx]},p={prob:.2f})")
            os.remove(dvp)
        kn10 = np.mean([l[0] for l in legstats])
        an10 = np.mean([l[1] for l in legstats])
        kn50 = np.mean([l[2] for l in legstats])
        an50 = np.mean([l[3] for l in legstats])
        print(f"\n---- 缩放 {scale:.2f} (等效站远 {1/scale:.1f}x) ----")
        print(f"  腿conf: 膝p10={kn10:.2f} p50={kn50:.2f}  踝p10={an10:.2f} p50={an50:.2f}"
              f"  (训练集 p10≈0.93+)")
        print(f"  融合模型正确率: {ok_n}/{tot}")
        for f in fails[:12]:
            print(f"    FAIL {f}")


if __name__ == "__main__":
    main()
