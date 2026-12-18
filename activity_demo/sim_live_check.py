# -*- coding: utf-8 -*-
"""
sim_live_check.py —— 离线复现 live_demo 的误判（诊断/回归脚本，不进主线）

把录好的 mp4 当作摄像头帧流，逐帧喂进 live_demo 的【同一个】
PersonTracker 类（2026-12-03 多人重构后，状态机本体只此一份，
模拟器直接 import——同构性从"逐行照抄"升级为"同一份代码"）。
一次 YOLO 处理同时评估 RF / LSTM / 融合三个模型（切段与模型无关）。

用法：
  .venv/bin/python activity_demo/sim_live_check.py squat shoulder_press
  .venv/bin/python activity_demo/sim_live_check.py --all
  .venv/bin/python activity_demo/sim_live_check.py --all --a2-4   # 额外评测 A2.4 缺失融合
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

from src.pose_backends import make_backend            # noqa: E402
from actions import NAMES, label_from_filename        # noqa: E402
from live_demo import (PersonTracker,                 # noqa: E402
                       resample_predict, ended_standing,
                       CONF_MIN, HARD_CONF_MIN)

MODEL_DIR = os.path.join(HERE, "models")
YOLO_PATH = os.path.join(ROOT, "yolo11s-pose.pt")
RAW = os.path.join(HERE, "data", "raw_actions")

# 兼容旧诊断脚本的引用（sim_alternating 引用过 S.MERGE_GATE）。
# PersonTracker 化后合并门控内嵌在类里，此开关不再有 A/B 效果；
# 需要做合并 A/B 实验时用 _backup 里的旧版脚本。
MERGE_GATE = True


def load_predictors(include_a2_4=False):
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

    def rf(w):
        p = clf.predict_proba(w.reshape(1, -1))[0]
        return int(p.argmax()), float(p.max())

    def lstm(w):
        with torch.no_grad():
            x = torch.from_numpy(w.astype(np.float32)).unsqueeze(0)
            p = torch.softmax(net(x), dim=1)[0].numpy()
        return int(p.argmax()), float(p.max())

    def ens(w):
        p1 = clf.predict_proba(w.reshape(1, -1))[0]
        with torch.no_grad():
            x = torch.from_numpy(w.astype(np.float32)).unsqueeze(0)
            p2 = torch.softmax(net(x), dim=1)[0].numpy()
        p = (p1 + p2) / 2.0
        return int(p.argmax()), float(p.max())

    preds = {"rf": rf, "lstm": lstm, "ens": ens}
    if include_a2_4:
        # A2.4：RF(A2.2) + LSTM+mask(A2.3) 缺失自适应加权（--a2-4 可选）
        from fusion_missing import load_missing_aware_predictor
        pred, _ = load_missing_aware_predictor()
        preds["a2_4"] = pred
    return preds


def _noop_predict(w):
    """切段阶段不需要模型：给 PersonTracker 一个空预测器，
    段的边界/合并/门控全部由状态机自己决定。"""
    return 0, 0.0


def collect_segments(vpath, backend):
    """跑 live_demo 同款 PersonTracker（模型无关切段）。

    返回段列表：{"F": (T,36), "merged": bool, "ankle_bad": bool}。
    """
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
        people = backend.process_frame(frame)
        if not people:
            tr.hard_reset()
            tr.missed += 1
            continue
        tr.missed = 0
        # 单人录像也可能偶发检出 2 个"人"（背景误检），取置信度最高的
        person = max(people, key=lambda p: float(
            np.mean([k.get("conf", 0.0) for k in p["keypoints"]])))
        tr.feed(frame_idx, person["keypoints"])
    cap.release()
    tr.flush()          # 录像结尾强制终判未完的段（旧版同款兜底）
    return segs


def main():
    # --dir <path>：评测任意数据目录（默认 data/raw_actions）。
    # 用途：unseen subject 评测——FRIEND=1 record.py 录的朋友数据存
    # data/raw_actions_friend/，.venv/bin/python sim_live_check.py --all
    # --dir data/raw_actions_friend 即出"新人物准确率"表（训练集不含此人）。
    raw_dir = RAW
    argv_rest = list(sys.argv[1:])
    if "--dir" in argv_rest:
        i = argv_rest.index("--dir")
        if i + 1 < len(argv_rest):
            raw_dir = os.path.join(HERE, argv_rest[i + 1])
        del argv_rest[i:i + 2]
    include_a2_4 = "--a2-4" in argv_rest
    if include_a2_4:
        argv_rest.remove("--a2-4")
    if "--all" in argv_rest or not argv_rest:
        labels = NAMES
    else:
        labels = [a for a in argv_rest if a in NAMES] or ["squat", "shoulder_press"]
    preds = load_predictors(include_a2_4=include_a2_4)
    backend = make_backend("yolo", model_path=YOLO_PATH)
    print(f"[配置] 状态机 = live_demo.PersonTracker（同一份代码）；数据目录 = {raw_dir}",
          flush=True)

    results = {m: {} for m in preds}
    for label in labels:
        vids = sorted(glob.glob(os.path.join(raw_dir, f"{label}_*.mp4")))
        for vp in vids:
            stem = os.path.splitext(os.path.basename(vp))[0]
            segs = collect_segments(vp, backend)
            for mname, predict in preds.items():
                evs = []
                for s in segs:
                    r = resample_predict(s["F"], predict, 24)
                    if r is None:
                        continue
                    idx, prob = r
                    conf_min = CONF_MIN if not s["ankle_bad"] else max(CONF_MIN, HARD_CONF_MIN)
                    verdict = NAMES[idx] if prob >= conf_min else "uncertain"
                    evs.append({"final": verdict, "raw": NAMES[idx], "prob": prob,
                                "seg_len": len(s["F"]), "merged": s["merged"],
                                "ankle_bad": s["ankle_bad"]})
                results[mname][stem] = (label, evs)

    for mname in preds:
        print(f"\n=========== 模型: {mname.upper()} ===========")
        total = bad = 0
        for label in labels:
            wrong = 0
            vids = [stem for stem, (lab, _) in results[mname].items() if lab == label]
            for stem, (lab, evs) in results[mname].items():
                if lab != label:
                    continue
                for ev in evs:
                    total += 1
                    mark = "OK " if ev["final"] == label else "BAD"
                    if ev["final"] != label:
                        wrong += 1
                        bad += 1
                    print(f"[{mark}] {stem:<24s} 判定={ev['final']:<14s} "
                          f"(raw={ev['raw']}, p={ev['prob']:.2f}, "
                          f"段长={ev['seg_len']}, 合并={ev['merged']}, "
                          f"踝差={ev['ankle_bad']})")
            print(f"---- {label}: {len(vids) - wrong}/{len(vids)} 正确 ----")
        print(f"==== {mname} 总计: {total - bad}/{total} ====")


if __name__ == "__main__":
    main()
