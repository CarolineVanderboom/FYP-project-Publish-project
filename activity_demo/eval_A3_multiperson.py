# -*- coding: utf-8 -*-
"""
eval_A3_multiperson.py —— A3 双人多动作演示素材的离线核对（2026-12-19）

输入：make_multiperson_reel.py 生成的合成双人视频 + manifest；
      主循环与 ui_demo.py / live_demo.py 同构（同一 YOLO backend、幽灵过滤、
      PersonCarry、KeypointGuard、PersonTracker、切镜阈值 CUT_DIFF、
      --model missing 的 A2.6 门控融合），只去掉绘制/窗口。
统计：
  ① 每帧检出人数（2/1/0）与 PersonCarry 接力帧
  ② 每个场景内左右两侧的 person_id 稳定度（切镜重置前后分开看）
  ③ 每个终判段：归属侧（按 pid 平均 x）、真值、预测、置信度、段长、
     护栏/重复播报标记；汇总正确率（整体 / 按场景 / 按侧）
  ④ 画质门控是否误触发（干净合成输入应 0 帧；q_prob 最大值）

用法：
  .venv/bin/python activity_demo/eval_A3_multiperson.py \
      --source results/fyp_A3_20261219/A3_multiperson_source.avi \
      --meta results/fyp_A3_20261219/a3_reel_manifest.json \
      --json results/fyp_A3_20261219/a3_eval.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend                       # noqa: E402
from live_demo import (MAX_PERSONS, YOLO_PATH, KeypointGuard,     # noqa: E402
                       PersonCarry, PersonTracker, is_ghost,
                       load_classes, load_predictor, load_upper_predictor,
                       mean_kpt_conf, UPPER_HEAD)
from quality_gate_live import OnlineQualityGate                  # noqa: E402
from ui_demo import CUT_DIFF                                     # noqa: E402


def _verdict_name(verdict, names):
    if isinstance(verdict, tuple) and len(verdict) >= 1:
        first = verdict[0]
        if isinstance(first, str):
            return first
        if isinstance(first, (int, np.integer)):
            i = int(first)
            return names[i] if i < len(names) else f"class{i}"
    if isinstance(verdict, str):
        return verdict
    return str(verdict)


def evaluate(source, meta_path, model="missing", no_gate=False):
    meta = json.load(open(meta_path, "r", encoding="utf-8"))
    scenes = meta["scenes"]

    def scene_at(fi0):
        for s in scenes:
            if s["start_frame"] <= fi0 < s["end_frame"]:
                return s
        return scenes[-1]

    classes, seq_len = load_classes(model)
    names = classes + [f"class{i}" for i in range(len(classes), 32)]
    gate = None
    if model == "missing" and not no_gate:
        gate = OnlineQualityGate()
    predict, model_name = load_predictor(model, len(classes), gate=gate)
    gate_impl = getattr(predict, "_gate_impl", None)
    upper_predict = load_upper_predictor() if UPPER_HEAD else None
    backend = make_backend("yolo", model_path=YOLO_PATH)

    cap = cv2.VideoCapture(source)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or meta.get("fps", 30.0))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    kp_guard = KeypointGuard()
    carry = PersonCarry()
    trackers = {}
    frame_idx = 0
    prev_thumb = None
    fi0 = 0

    cur_scene = scenes[0]
    pid_cx = defaultdict(list)       # pid -> [cx, ...]（本场景内）
    segs = []
    frame_log = []                   # per frame: fi0, scene, n_det, n_carry
    cut_events = []
    gate_low_frames = 0
    gate_q_max = 0.0

    def reset_state():
        nonlocal kp_guard, carry, trackers, frame_idx
        kp_guard = KeypointGuard()
        carry = PersonCarry()
        trackers = {}
        frame_idx = 0
        pid_cx.clear()
        if gate is not None:
            gate.reset()

    def sink(pid, F, verdict, raw_idx, prob, ankle_bad, merged):
        side = "L" if float(np.mean(pid_cx[pid])) < 0.5 else "R"
        truth = cur_scene["truth_left"] if side == "L" else cur_scene["truth_right"]
        vname = _verdict_name(verdict, names)
        tr = trackers.get(pid)
        segs.append({
            "scene": cur_scene["scene"],
            "frame0": fi0,
            "t": round(fi0 / fps, 2),
            "pid": int(pid),
            "side": side,
            "truth": truth,
            "pred": vname,
            "ok": bool(vname == truth),
            "prob": round(float(prob), 4),
            "raw": names[int(raw_idx)] if int(raw_idx) < len(names) else str(raw_idx),
            "seg_len": int(len(F)),
            "ankle_bad": bool(ankle_bad),
            "merged": bool(merged),
            "guard": tr.guard_reason if tr is not None else None,
            "reason": tr.last_final_reason if tr is not None else None,
            "dup": bool(tr.announced_dup) if tr is not None else False,
            "conf_low": bool(tr.conf_low) if tr is not None else False,
        })

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # 说明：fi0 是 0-based 全局帧号；当前帧用 fi0（循环开始前为 0）
        cur_scene = scene_at(fi0)
        frame_idx += 1

        # 视频文件模式切镜检测（与 ui_demo.py 相同：64x36 灰度缩略图帧差；
        # 顺序也一致：先 frame_idx+=1，再判切镜并重置为 1）
        thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                           (64, 36)).astype(np.float32)
        if prev_thumb is not None and float(
                np.mean(np.abs(thumb - prev_thumb))) > CUT_DIFF:
            cut_events.append({"frame0": fi0, "t": round(fi0 / fps, 2),
                               "to_scene": cur_scene["scene"]})
            reset_state()
            frame_idx = 1
        prev_thumb = thumb

        if gate is not None:
            gate.push_frame(frame)
            if gate.low:
                gate_low_frames += 1
            if gate.q_prob is not None:
                gate_q_max = max(gate_q_max, float(gate.q_prob))

        people = backend.process_frame(frame)
        people = [p for p in people if not is_ghost(p["keypoints"])]
        if len(people) > MAX_PERSONS:
            people = sorted(people, key=lambda p: mean_kpt_conf(p["keypoints"]),
                            reverse=True)[:MAX_PERSONS]
        people, carried = carry.update(people, set(trackers))
        n_det = len(people)
        n_carry = len(carried)
        det_info = []

        if not people and not carried:
            for tr in trackers.values():
                tr.hard_reset()
                tr.missed += 1
            for pid in [p for p, t in trackers.items()
                        if t.missed > PersonTracker.MAX_MISSED]:
                del trackers[pid]
        else:
            seen = set()
            for person in people:
                pid = person["person_id"]
                if pid not in trackers:
                    trackers[pid] = PersonTracker(
                        pid, predict, seq_len, names,
                        sink, upper_predict=upper_predict)
                tr = trackers[pid]
                tr.missed = 0
                seen.add(pid)
                pid_cx[pid].append(float(np.mean(
                    [k["x"] for k in person["keypoints"]])))
                det_info.append({"pid": int(pid),
                                 "cx": round(pid_cx[pid][-1], 3)})
                kps_fed, _held = kp_guard.apply(
                    pid, person["keypoints"],
                    aspect=frame.shape[1] / max(1, frame.shape[0]))
                c0 = gate_impl.calls if gate_impl is not None else -1
                tr.feed(frame_idx, kps_fed)
                if gate_impl is not None:
                    if gate_impl.calls != c0:
                        tr.conf_low = bool(gate_impl.last
                                           and gate_impl.last["conf_low"])
                    elif tr.guard_reason in ("routed-upper-head",
                                             "routed-upper"):
                        tr.conf_low = False
            for pid in [p for p in trackers if p not in seen]:
                trackers[pid].missed += 1
                if trackers[pid].missed > PersonTracker.MAX_MISSED:
                    del trackers[pid]

        frame_log.append({"frame0": fi0, "scene": cur_scene["scene"],
                          "n_det": n_det, "n_carry": n_carry,
                          "det": det_info})
        fi0 += 1
    cap.release()

    # ---------------- 汇总 ----------------
    # ① 每场景检出/接力/ID 稳定度
    per_scene = []
    for s in scenes:
        sid = s["scene"]
        fr = [x for x in frame_log if x["scene"] == sid]
        hist = Counter(min(x["n_det"], 2) for x in fr)
        carry_frames = sum(1 for x in fr if x["n_carry"] > 0)
        # 恰 2 人帧按 cx 排左右，各自统计 pid 连续段（段内 ID 稳定度）
        side_seq = {"L": [], "R": []}
        for x in fr:
            if x["n_det"] == 2:
                d = sorted(x["det"], key=lambda z: z["cx"])
                side_seq["L"].append(d[0]["pid"])
                side_seq["R"].append(d[1]["pid"])

        def _runs(seq):
            out = []
            for p in seq:
                if not out or out[-1]["pid"] != p:
                    out.append({"pid": p, "n": 1})
                else:
                    out[-1]["n"] += 1
            return out

        side_runs = {k: _runs(v) for k, v in side_seq.items()}
        per_scene.append({
            "scene": sid,
            "left": s["left"], "right": s["right"],
            "truth_left": s["truth_left"], "truth_right": s["truth_right"],
            "frames": s["frames"],
            "det_hist": {str(k): int(hist.get(k, 0)) for k in (0, 1, 2)},
            "carry_frames": int(carry_frames),
            "two_person_frames": len(side_seq["L"]),
            "side_runs": side_runs,
            "side_switches": {k: max(0, len(v) - 1)
                              for k, v in side_runs.items()},
        })

    # ② 终判段汇总
    per_scene_segs = {s["scene"]: [] for s in scenes}
    for rec in segs:
        per_scene_segs[rec["scene"]].append(rec)
    for ps in per_scene:
        rs = per_scene_segs[ps["scene"]]
        ps["segments"] = rs
        ps["n_seg"] = len(rs)
        ps["n_ok"] = sum(1 for r in rs if r["ok"])
        ps["n_left_ok"] = sum(1 for r in rs if r["side"] == "L" and r["ok"])
        ps["n_left"] = sum(1 for r in rs if r["side"] == "L")
        ps["n_right_ok"] = sum(1 for r in rs if r["side"] == "R" and r["ok"])
        ps["n_right"] = sum(1 for r in rs if r["side"] == "R")
        ps["preds_left"] = [r["pred"] for r in rs if r["side"] == "L"]
        ps["preds_right"] = [r["pred"] for r in rs if r["side"] == "R"]
        ps["probs"] = [r["prob"] for r in rs]

    n_ok = sum(1 for r in segs if r["ok"])
    n_tot = len(segs)
    n_dup = sum(1 for r in segs if r["dup"])
    unfinalized = [int(pid) for pid, tr in trackers.items() if getattr(tr, "seg", None)]
    summary = {
        "source": os.path.basename(source),
        "model": model_name,
        "gate_enabled": bool(gate is not None),
        "fps": round(fps, 2),
        "total_frames": total,
        "duration_s": round(total / fps, 1),
        "n_scenes": len(scenes),
        "cut_events": cut_events,
        "n_det": len(frame_log),
        "n_seg": n_tot,
        "n_ok": n_ok,
        "accuracy": round(n_ok / n_tot, 4) if n_tot else None,
        "n_dup": n_dup,
        "unfinalized_pids_at_end": unfinalized,
        "gate_low_frames": int(gate_low_frames),
        "gate_q_prob_max": round(float(gate_q_max), 4),
        "per_scene": per_scene,
    }
    return summary


def print_summary(r):
    print(f"\n===== A3 UI 双人双动作演示核对：{r['source']} =====")
    print(f"模型 {r['model']} | gate={r['gate_enabled']} | "
          f"{r['total_frames']} 帧 / {r['duration_s']}s @ {r['fps']}fps | "
          f"切镜重置 {len(r['cut_events'])} 次: {[c['frame0'] for c in r['cut_events']]}")
    print(f"门控：low 帧 {r['gate_low_frames']}，q_prob 最大 {r['gate_q_prob_max']}")
    for ps in r["per_scene"]:
        dh = ps["det_hist"]
        print(f"\n-- 场景 {ps['scene']}: 左={ps['truth_left']} / 右={ps['truth_right']}"
              f"（{ps['frames']} 帧）")
        print(f"   检出 2/1/0 人: {dh['2']}/{dh['1']}/{dh['0']}；"
              f"接力帧 {ps['carry_frames']}；左右 ID 切换 L/R="
              f"{ps['side_switches']['L']}/{ps['side_switches']['R']} "
              f"(runs L={ps['side_runs']['L']}, R={ps['side_runs']['R']})")
        print(f"   终判 {ps['n_ok']}/{ps['n_seg']} 正确"
              f"（左 {ps['n_left_ok']}/{ps['n_left']}，右 {ps['n_right_ok']}/{ps['n_right']}）")
        for rec in ps["segments"]:
            mark = "OK " if rec["ok"] else "BAD"
            print(f"     [{mark}] @{rec['t']:5.2f}s P{rec['pid']}({rec['side']}) "
                  f"{rec['pred']} {rec['prob']*100:.0f}% "
                  f"(raw={rec['raw']}, F={rec['seg_len']}, "
                  f"guard={rec['guard']}, dup={rec['dup']}, "
                  f"conf_low={rec['conf_low']})")
    print(f"\n===== 总计：终判 {r['n_ok']}/{r['n_seg']} 正确"
          f"（{r['accuracy']*100:.1f}%），重复播报 {r['n_dup']}，"
          f"结尾未终判 {r['unfinalized_pids_at_end']} =====")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--model", default="missing",
                    choices=["missing", "both", "rf", "lstm"])
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    r = evaluate(args.source, args.meta, model=args.model,
                 no_gate=args.no_gate)
    print_summary(r)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        print("saved:", args.json)


if __name__ == "__main__":
    main()
