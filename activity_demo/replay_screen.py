# -*- coding: utf-8 -*-
"""
replay_screen.py —— 现场录屏同构回放（诊断 2026-12-07 导师现场翻车）

输入不是训练录像，而是【屏幕录像】（.mov，3024x1964@56.3fps）：
屏幕里嵌着 live_demo 窗口（摄像头画面 + 渲染过的骨架/文字）。
做法：裁出 live 窗口内容区 → 降采样到 ~14fps（现场实际处理帧率 13fps）
→ backend.process_frame → 同一份 PersonTracker（多人、真 person_id）
→ 每个终判段落盘分析。

为什么敢这么做：关键点是归一化坐标，裁剪不改变窗口内人的相对几何；
YOLO 对叠加的骨架线/文字足够鲁棒（会引入轻微噪声，但足以诊断
类别判定 / conf 水位 / ID 行为 / 补全行为这些大问题）。

用法：
  .venv/bin/python activity_demo/replay_screen.py <录屏.mov> [--stride 4]
"""
import argparse
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend            # noqa: E402
from actions import NAMES                             # noqa: E402
from live_demo import (PersonTracker, resample_predict,   # noqa: E402
                       arm_rel, ARM_ACTS, ARMS_TRIP_MIN)

YOLO_PATH = os.path.join(ROOT, "yolo11s-pose.pt")
MODEL_DIR = os.path.join(HERE, "models")

# live 窗口内容区（网格标定：x 0~2400, y ~100~1450，2400x1350=16:9 ✓）
WIN = (0, 90, 2400, 1450)

KPT_NAMES = ["left_ankle", "right_ankle", "left_knee", "right_knee",
             "left_hip", "right_hip", "left_wrist", "right_wrist",
             "left_shoulder", "right_shoulder"]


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

    out = {"rf": rf, "lstm": lstm, "ens": ens}
    # v8.10：上半身专用头（腿不可见输入域；文件缺失时为 None → 调用方回退）
    try:
        from live_demo import load_upper_predictor
        out["upper"] = load_upper_predictor()
    except Exception as exc:                        # noqa: BLE001
        print(f"[warn] 上半身专用头加载失败，回退 v8.9 行为: {exc}")
        out["upper"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--stride", type=int, default=4,
                    help="录屏采样步长（56.3/4≈14fps ≈ 现场 13fps）")
    ap.add_argument("--win", type=int, nargs=4, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="live 窗口裁剪框；默认旧录屏标定值。新录屏布局不同时"
                         "用帧差法标定后传入，如 --win 0 132 2425 1569")
    args = ap.parse_args()

    preds = load_predictors()
    backend = make_backend("yolo", model_path=YOLO_PATH)

    segs = []            # 终判段记录
    per_frame = []       # 每采样帧每人关键点 conf 快照
    id_events = []       # ID 生死事件
    trackers = {}

    def sink(pid, F, verdict, raw_idx, prob, ankle_bad, merged):
        segs.append({"pid": pid, "F": F, "verdict": verdict, "raw": raw_idx,
                     "prob": float(prob), "ankle_bad": bool(ankle_bad),
                     "merged": bool(merged), "fill_cnt": trackers[pid].fill_cnt,
                     "guard": trackers[pid].guard_reason,
                     "dup": trackers[pid].announced_dup,
                     "reason": trackers[pid].last_final_reason,
                     "wtrip": trackers[pid].last_wtrip,
                     "t_end": t})   # 段结束时刻（原始肩y判据窗口用）

    cap = cv2.VideoCapture(args.video)
    rec_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_idx = 0        # 采样帧号（喂给 PersonTracker 的）
    raw_idx = 0
    x0, y0, x1, y1 = args.win if args.win else WIN
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_idx += 1
        if raw_idx % args.stride != 0:
            continue
        frame_idx += 1
        t = raw_idx / rec_fps
        crop = frame[y0:y1, x0:x1]
        people = backend.process_frame(crop)
        # 与 live_demo 同款幽灵过滤（同构复现）
        from live_demo import GHOST_CONF_MIN, mean_kpt_conf, is_ghost
        people = [p for p in people if not is_ghost(p["keypoints"])]

        if not people:
            for tr in trackers.values():
                tr.hard_reset()
                tr.missed += 1
            for pid in [p for p, tr in trackers.items()
                        if tr.missed > PersonTracker.MAX_MISSED]:
                id_events.append((t, f"P{pid} 销号(连续丢失)"))
                del trackers[pid]
            continue

        seen = set()
        for person in people:
            pid = person["person_id"]
            if pid not in trackers:
                trackers[pid] = PersonTracker(pid, preds["ens"], 24,
                                               list(NAMES), sink,
                                               upper_predict=preds.get("upper"))
                id_events.append((t, f"P{pid} 出现 (画面 {len(people)} 人)"))
            tr = trackers[pid]
            tr.missed = 0
            seen.add(pid)
            tr.feed(frame_idx, person["keypoints"])

            kc = {k["name"]: float(k.get("conf", 0.0))
                  for k in person["keypoints"]}
            # 原始肩中心 y（0~1 画面坐标，不经肩宽归一、不经 hold 补全）
            # ——"人在 y 轴上动没动"的正确测量位：蹲=绝对下移再回，坐姿=不动
            sh_y = [float(k["y"]) for k in person["keypoints"]
                    if "shoulder" in k["name"]]
            wrel = arm_rel(person["keypoints"])
            per_frame.append({"t": t, "pid": pid,
                              "shcy": (sum(sh_y) / len(sh_y)) if sh_y else np.nan,
                              "wrel_l": wrel[0] if wrel else np.nan,
                              "wrel_r": wrel[1] if wrel else np.nan,
                              **{n: kc.get(n, 0.0) for n in KPT_NAMES}})
        for pid in [p for p in trackers if p not in seen]:
            trackers[pid].missed += 1
            if trackers[pid].missed > PersonTracker.MAX_MISSED:
                id_events.append((t, f"P{pid} 销号(遮挡超时)"))
                del trackers[pid]
    cap.release()
    for pid, tr in list(trackers.items()):
        tr.flush()

    # ---------- 汇总输出 ----------
    print(f"\n===== 终判段（共 {len(segs)} 个）=====")
    for i, s in enumerate(segs):
        verdict = s["verdict"]
        if isinstance(verdict, tuple) and isinstance(verdict[0], int):
            vtxt = f"{NAMES[verdict[0]]}({verdict[1]:.2f})"
        else:
            vtxt = f"uncertain({s['prob']:.2f})"
        fill = s["fill_cnt"]
        guard = f" [护栏:{s['guard']}]" if s.get("guard") else ""
        wt = s.get("wtrip")
        wtxt = f" 腕行程={wt:.2f}" if wt is not None else " 腕行程=--"
        dup = " 重复播报" if s.get("dup") else ""
        print(f"  #{i:>2d} P{s['pid']} @{s['t_end']:>5.1f}s "
              f"判={vtxt:<22s} raw={NAMES[s['raw']]:<14s} "
              f"p={s['prob']:.2f} 段长={len(s['F'])} "
              f"踝差={s['ankle_bad']} 补全={fill} 合并={s['merged']}"
              f"{wtxt} 结束={s.get('reason')}{dup}{guard}")
        # 各模型对同一段的独立判定
        for mname in ("rf", "lstm", "ens"):
            r = resample_predict(s["F"], preds[mname], 24)
            if r is not None:
                print(f"        {mname:>4s}: {NAMES[r[0]]:<14s} p={r[1]:.2f}")

    print(f"\n===== ID 事件（共 {len(id_events)} 个）=====")
    for t, ev in id_events:
        print(f"  t={t:6.1f}s  {ev}")

    print("\n===== 每人关键点 conf 统计（采样帧均值 / P10）=====")
    by_pid = defaultdict(list)
    for row in per_frame:
        by_pid[row["pid"]].append(row)
    for pid, rows in sorted(by_pid.items()):
        arr = {n: np.array([r[n] for r in rows]) for n in KPT_NAMES}
        parts = []
        for n in KPT_NAMES:
            m, lo = arr[n].mean(), np.percentile(arr[n], 10)
            parts.append(f"{n.replace('left_','L').replace('right_','R')[:9]}={m:.2f}/{lo:.2f}")
        dur = rows[-1]["t"] - rows[0]["t"]
        print(f"  P{pid} ({len(rows)}帧, {rows[0]['t']:.0f}s~{rows[-1]['t']:.0f}s, {dur:.0f}s)")
        print(f"     {'  '.join(parts)}")

    print(f"\n===== 每段特征诊断（腿列 26:34 是否被钉死 + 髋轨迹）=====")
    for i, s in enumerate(segs):
        F = s["F"]
        legs = F[:, 26:34]
        leg_std = legs.std(axis=0)
        hip_y = F[:, [23, 25]]          # L/R hip 的 y 特征
        print(f"  #{i:>2d} P{s['pid']} 判={NAMES[s['raw']]:<14s} "
              f"腿列std={np.round(leg_std, 3).tolist()} "
              f"髋y范围 L[{hip_y[:,0].min():.2f},{hip_y[:,0].max():.2f}] "
              f"R[{hip_y[:,1].min():.2f},{hip_y[:,1].max():.2f}] "
              f"补全={s['fill_cnt']} 段长={len(F)}")

    # ---- 原始肩中心 y 行程判据（坐姿 vs 真蹲的区分实验）----
    # 窗口 = 段结束时刻往前 dur_est 秒（特征帧率 ~6fps 的粗估），
    # 行程用 P90-P10（抗单帧飞点）。
    print("\n===== 每段【原始肩中心 y 行程】（画面 0~1 坐标，蹲=大 坐/站=小）=====")
    for i, s in enumerate(segs):
        dur_est = max(2.0, len(s["F"]) / 6.0)
        lo_t, hi_t = s["t_end"] - dur_est - 0.5, s["t_end"] + 0.3
        w = [r for r in per_frame
             if r["pid"] == s["pid"] and lo_t <= r["t"] <= hi_t]
        ys = np.array([r["shcy"] for r in w])
        if len(ys) >= 5:
            y_rng = float(np.percentile(ys, 90) - np.percentile(ys, 10))
            y_med = float(np.median(ys))
        else:
            y_rng, y_med = float("nan"), float("nan")
        tag = "  <-- 判 squat/jj 且行程小：判据应拦截" \
            if (NAMES[s["raw"]] in ("squat", "jumping_jack") and
                y_rng == y_rng and y_rng < 0.03) else ""
        print(f"  #{i:>2d} P{s['pid']} 判={NAMES[s['raw']]:<14s} "
              f"p={s['prob']:.2f} 窗口{len(ys):>3d}帧 "
              f"肩y中位={y_med:.3f} 行程P90-P10={y_rng:.3f}{tag}")

    # ---- 上肢运动判据：腕-肩竖直相对量行程（v8.6 护栏的标定依据）----
    print("\n===== 每段【腕-肩竖直相对量 行程】(体尺单位；弯举/肩推应大、坐/站应≈0)=====")
    for i, s in enumerate(segs):
        wt = s.get("wtrip")
        if wt is None:
            print(f"  #{i:>2d} P{s['pid']} 判={NAMES[s['raw']]:<14s} 腕行程=--（样本不足，判据跳过）")
            continue
        tag = ""
        if NAMES[s["raw"]] in ARM_ACTS and wt < ARMS_TRIP_MIN:
            tag = "  <-- 判上肢动作但腕几乎没动：判据应拦截"
        print(f"  #{i:>2d} P{s['pid']} 判={NAMES[s['raw']]:<14s} "
              f"p={s['prob']:.2f} 腕行程P90-P10={wt:.3f}{tag}")

    dup_n = sum(1 for s in segs if s.get("dup"))
    print(f"\n===== 重复播报抑制（v8.6）=====")
    print(f"  被抑制的重复终判 {dup_n} / {len(segs)} = "
          f"{dup_n / max(len(segs), 1) * 100:.0f}%   "
          f"去重后播报数 ≈ {len(segs) - dup_n}")

    # 落盘原始数据供后续深挖
    out = os.path.join(HERE, "results", "replay_screen.npz")
    np.savez_compressed(out,
                        seg_F=np.array([s["F"] for s in segs], dtype=object),
                        seg_pid=np.array([s["pid"] for s in segs]),
                        seg_raw=np.array([NAMES[s["raw"]] for s in segs]),
                        seg_prob=np.array([s["prob"] for s in segs]),
                        seg_verdict=np.array([str(s["verdict"]) for s in segs]),
                        seg_ankle_bad=np.array([s["ankle_bad"] for s in segs]),
                        seg_merged=np.array([s["merged"] for s in segs]),
                        seg_fill=np.array([s["fill_cnt"] for s in segs]),
                        seg_t_end=np.array([s["t_end"] for s in segs]),
                        seg_dup=np.array([bool(s.get("dup")) for s in segs]),
                        seg_reason=np.array([str(s.get("reason")) for s in segs]),
                        seg_wtrip=np.array([np.nan if s.get("wtrip") is None
                                            else s["wtrip"] for s in segs]),
                        pf_t=np.array([r["t"] for r in per_frame]),
                        pf_pid=np.array([r["pid"] for r in per_frame]),
                        pf_shcy=np.array([r["shcy"] for r in per_frame]),
                        pf_wrel_l=np.array([r["wrel_l"] for r in per_frame]),
                        pf_wrel_r=np.array([r["wrel_r"] for r in per_frame]),
                        **{f"pf_{n}": np.array([r[n] for r in per_frame])
                           for n in KPT_NAMES})
    print(f"\n[落盘] {out}")


if __name__ == "__main__":
    main()
