# -*- coding: utf-8 -*-
"""
eval_A4_real_occlusion.py —— A4：12-10 真实录屏上的「缺失/遮挡/半身/贴镜头」验证

== 为什么有这个脚本 ==
A2.2–A2.6 的缺失鲁棒性全部是在 75 条自录 test clip 的「受控合成 缺失」
（随机丢关节/丢帧/遮挡块/裁剪）上验证的；12-10 晚真机双人录屏里存在
**真实的** 遮挡、半身、贴镜头、手臂扫过等缺失形态，但此前只做过
"v8.10→v8.11 护栏/显示修复"的审计（results/audit_1941_v8.11_20261215.md），
没有把「缺失感知链（A2.4/A2.6，--model missing）」与「冻结基线（v8.11，
RF+LSTM 平均，both）」在同一批真实帧上逐段对账。

本脚本做的事（与 eval_multiperson_live.py 同一条管线，只多两样东西）：
  1. 同一帧只跑一次 YOLO/幽灵过滤/KeypointGuard/PersonCarry，然后把
     同一份 kps_fed 同时喂给两个独立的 PersonTracker：
       - baseline = 冻结 v8.11 `both`（RF+LSTM 平均 + 上半身专用头）
       - missing  = 当前默认 `--model missing`（A2.6：A2.4 缺失自适应融合
                    + 画质门控路由 + 双警示；门控这些录屏上不触发）
     两个 tracker 的检测/跟踪/切段/护栏输入完全相同 → 差异只来自模型。
  2. 逐帧记录每个人（YOLO raw keypoints，补全前）的可见性画像：
     17 点中 conf<0.25 的点数（特征层置零门槛）/ 肩、髋、腕、膝、踝的
     最低 conf / KeypointGuard 是否顶替。
  3. 每个终判段落盘：verdict/raw/prob/len/reason/guard/dup + 段内
     特征窗口的缺失率 m（全段 & 均匀重采样 24 帧）+ 各部位可见率
     + missing 模型最终一次预测的诊断（m / w_route / conf_low / 成员）。

用法：
  .venv/bin/python activity_demo/eval_A4_real_occlusion.py \
      "/Users/zhangyihan/Desktop/录屏2026-12-10 19.41.00.mov" \
      --tag 1941 --json results/fyp_A4_20261219/a4_eval_1941.json
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend                      # noqa: E402
from actions import NAMES                                       # noqa: E402
import live_demo                                                # noqa: E402
from live_demo import (PersonTracker, GHOST_CONF_MIN, MAX_PERSONS,
                       mean_kpt_conf, is_ghost, KeypointGuard,
                       PersonCarry, load_predictor)              # noqa: E402
from replay_screen import load_predictors, YOLO_PATH            # noqa: E402
from features import KPT_NAMES                                  # noqa: E402

WIN_1210 = (0, 66, 3024, 1964)
N_JOINTS = 17


def kp_profile(kps):
    """YOLO raw keypoints（补全前）→ 紧凑可见性画像。

    vis_n  : conf>=0.25 的点数（特征层 min_conf 门槛；不足的点特征置零）
    mask   : 低置信(<0.25) 点的 17-bit 位图（bit=KPT_NAMES 顺序）
    ss/hs/ws/ks/as : 左右肩 / 左右髋 / 左右腕 / 左右膝 / 左右踝 的最低 conf
              （肩<0.30 整帧特征作废；髋<0.30 无躯干兜底；腕<0.30 腕门控）
    mc     : 17 点平均 conf
    """
    c = {q["name"]: float(q.get("conf", 0.0)) for q in kps}
    mask = 0
    for j, n in enumerate(KPT_NAMES):
        if c.get(n, 0.0) < 0.25:
            mask |= (1 << j)
    def mn(a, b):
        return round(min(c.get(a, 0.0), c.get(b, 0.0)), 3)
    return {
        "v": int(N_JOINTS - bin(mask).count("1")),
        "m": int(mask),
        "mc": round(float(np.mean(list(c.values()))) if c else 0.0, 3),
        "ss": mn("left_shoulder", "right_shoulder"),
        "hs": mn("left_hip", "right_hip"),
        "ws": mn("left_wrist", "right_wrist"),
        "ks": mn("left_knee", "right_knee"),
        "as": mn("left_ankle", "right_ankle"),
    }


def mask_names(mask):
    return [KPT_NAMES[j] for j in range(N_JOINTS) if mask & (1 << j)]


def resample24(F):
    m = len(F)
    if m < 2:
        return F.astype(np.float32)
    src = np.linspace(0, m - 1, 24)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, m - 1)
    w = (src - lo)[:, None]
    return (F[lo] * (1 - w) + F[hi] * w).astype(np.float32)


def seg_stats(F):
    """段特征 F (T,36) → 缺失/可见性指标（模型实际看到的 0 坐标）。"""
    F = np.asarray(F, dtype=np.float32)
    T = len(F)
    xy = F[:, :2 * N_JOINTS].reshape(T, N_JOINTS, 2)
    vis = (np.abs(xy).sum(-1) > 1e-6)          # (T,17)
    jr = vis.mean(axis=0)                       # 每关节可见率
    m_full = float(1.0 - vis.mean())
    F24 = resample24(F)
    xy24 = F24[:, :2 * N_JOINTS].reshape(-1, N_JOINTS, 2)
    vis24 = (np.abs(xy24).sum(-1) > 1e-6)
    m24 = float(1.0 - vis24.mean())
    def grp(idxs):
        return round(float(jr[list(idxs)].mean()), 3)
    return {
        "T": int(T),
        "m_full": round(m_full, 4),
        "m24": round(m24, 4),
        "vis_upper": grp([5, 6, 7, 8, 9, 10]),          # 肩肘腕
        "vis_anchor": grp([5, 6, 11, 12]),              # 肩+髋
        "vis_wrist": grp([9, 10]),
        "vis_lower": grp([11, 12, 13, 14, 15, 16]),     # 髋膝踝
        "vis_head": grp([0, 1, 2, 3, 4]),
        "vis_per_joint": [round(float(x), 3) for x in jr],
    }


def episodes_from_frames(frames, fps=12.5, min_len=1, gap_frames=2):
    """逐帧 raw 可见性 → 每个 pid 的「不完整」连续片段（0 缺失帧跳过）。

    片段判据（任一）：
      - 有任意点 conf<0.25（v<17）
      - 肩/髋/腕最低 conf < 0.30（特征/补全/门控门槛）
    """
    gap_s = gap_frames / max(fps, 1e-6)
    by_pid = defaultdict(list)
    for fr in frames:
        for pid_s, p in fr["p"].items():
            by_pid[int(pid_s)].append((fr["t"], fr["f"], p))
    out = {}
    for pid, seq in by_pid.items():
        runs = []
        cur = None
        last_t = None
        for t, f, p in seq:
            bad = []
            if p["v"] < N_JOINTS:
                bad.append("low25")
            if p["ss"] < 0.30:
                bad.append("shoulder<0.30")
            if p["hs"] < 0.30:
                bad.append("hip<0.30")
            if p["ws"] < 0.30:
                bad.append("wrist<0.30")
            if bad:
                if cur is None:
                    cur = {"t0": t, "t1": t, "f0": f, "f1": f, "n": 0,
                           "min_v": p["v"], "low_names": set(), "flags": set()}
                cur["t1"] = t; cur["f1"] = f; cur["n"] += 1
                cur["min_v"] = min(cur["min_v"], p["v"])
                for n in mask_names(p["m"]):
                    cur["low_names"].add(n)
                cur["flags"].update(bad)
                last_t = t
            else:
                if cur is not None and (t - last_t) > gap_s:
                    runs.append(cur); cur = None
        if cur is not None:
            runs.append(cur)
        out[str(pid)] = [{
            "t0": round(x["t0"], 1), "t1": round(x["t1"], 1),
            "frames": int(x["n"]), "min_vis": int(x["min_v"]),
            "low_names": sorted(x["low_names"]),
            "flags": sorted(x["flags"]),
        } for x in runs if x["n"] >= min_len]
    return out


def run(video, win, stride, tag, out_json, frame_skip=None, gate_enabled=True):
    cap = cv2.VideoCapture(video)
    rec_fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_skip is None:
        frame_skip = 2 if rec_fps >= 20 else 1
    live_demo.FRAME_SKIP = int(frame_skip)

    # ---- 预测器 ----
    base_preds = load_predictors()             # 冻结 v8.11: rf/lstm/ens + upper
    gate = None
    gate_msg = ""
    if gate_enabled:
        try:
            from quality_gate_live import OnlineQualityGate
            gate = OnlineQualityGate()
            gate_msg = f"q_prob threshold={gate.monitor.threshold:.3f}"
        except Exception as e:                 # noqa: BLE001
            gate_msg = f"gate unavailable: {e}; fallback A2.4"
            gate = None
    miss_predict, miss_name = load_predictor("missing", len(NAMES), gate=gate)
    gate_impl = getattr(miss_predict, "_gate_impl", None)
    # 每个 pid 的 missing 预测包装：记录最近一次调用诊断（= gate_impl.last）
    last_diag = {}
    def wrap_miss(pid):
        def f(w, _pid=pid):
            out = miss_predict(w)
            if gate_impl is not None and gate_impl.last is not None:
                last_diag[_pid] = dict(gate_impl.last)
            return out
        return f

    backend = make_backend("yolo", model_path=YOLO_PATH)
    guard = KeypointGuard()
    carry = PersonCarry()

    models = ("both", "missing")
    trackers = {m: {} for m in models}
    segs = {m: [] for m in models}
    calls = {"both": 0, "missing": 0}

    def make_sink(model):
        def sink(pid, F, verdict, raw_idx_, prob, ankle_bad, merged):
            tr = trackers[model][pid]
            if isinstance(verdict, tuple) and isinstance(verdict[0], int):
                vname = NAMES[verdict[0]] if verdict[0] < len(NAMES) else str(verdict[0])
            else:
                vname = "uncertain"
            rec = {
                "pid": int(pid),
                "model": model,
                "t_end": round(t_now[0], 2),
                "verdict": vname,
                "raw": NAMES[raw_idx_] if isinstance(raw_idx_, int)
                       and raw_idx_ < len(NAMES) else str(raw_idx_),
                "prob": round(float(prob), 4),
                "seg_len": int(len(F)),
                "reason": tr.last_final_reason,
                "guard": tr.guard_reason,
                "dup": bool(tr.announced_dup),
                "merged": bool(merged),
                "ankle_bad": bool(ankle_bad),
                "diag": None,
            }
            rec.update(seg_stats(F))
            if model == "missing":
                d = last_diag.get(pid)
                if d is not None:
                    rec["diag"] = {
                        "pred": NAMES[int(d["pred"])] if d["pred"] < len(NAMES) else str(d["pred"]),
                        "top": round(float(d["top"]), 4),
                        "margin": round(float(d["margin"]), 4),
                        "conf_low": bool(d["conf_low"]),
                        "agree": bool(d["agree"]),
                        "pred_rf": NAMES[int(d["pred_rf"])] if d["pred_rf"] < len(NAMES) else str(d["pred_rf"]),
                        "pred_lm": NAMES[int(d["pred_lm"])] if d["pred_lm"] < len(NAMES) else str(d["pred_lm"]),
                        "w_route": round(float(d["w_route"]), 4),
                        "m": round(float(d["m"]), 4),
                        "q_prob": round(float(d["q_prob"]), 4) if d["q_prob"] is not None else None,
                        "gate_low": bool(d["gate_low"]),
                    }
            segs[model].append(rec)
        return sink

    sinks = {m: make_sink(m) for m in models}
    t_now = [0.0]

    frame_stats = []
    carry_frames = 0
    gate_lows = 0
    gate_qmax = 0.0
    n_frames = 0

    x0, y0, x1, y1 = win
    aspect = (x1 - x0) / max(1.0, float(y1 - y0))
    raw_idx = 0
    frame_idx = 0
    t0 = time.time()

    def active_pids():
        return set(trackers["both"]) | set(trackers["missing"])

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_idx += 1
        if raw_idx % stride != 0:
            continue
        crop = frame[y0:y1, x0:x1]
        t_now[0] = raw_idx / rec_fps
        n_frames += 1
        frame_idx += 1
        if gate is not None:
            gate.push_frame(crop)
            if gate.q_prob is not None:
                gate_qmax = max(gate_qmax, float(gate.q_prob))
            if gate.low:
                gate_lows += 1

        people = backend.process_frame(crop)
        people = [p for p in people if not is_ghost(p["keypoints"])]
        if len(people) > MAX_PERSONS:
            people = sorted(people, key=lambda p: mean_kpt_conf(p["keypoints"]),
                            reverse=True)[:MAX_PERSONS]
        people, carried = carry.update(people, active_pids())

        if not people and not carried:
            for m in models:
                for tr in trackers[m].values():
                    tr.hard_reset(); tr.missed += 1
                for pid in [p for p, tr in trackers[m].items()
                            if tr.missed > PersonTracker.MAX_MISSED]:
                    del trackers[m][pid]
            frame_stats.append({"t": round(t_now[0], 2), "f": raw_idx,
                                "n": 0, "c": [], "p": {}})
            continue

        seen = set()
        held_map = {}
        for person in people:
            pid = person["person_id"]
            seen.add(pid)
            kps_fed, held = guard.apply(pid, person["keypoints"], aspect)
            held_map[pid] = held
            for m in models:
                if pid not in trackers[m]:
                    pred = base_preds["ens"] if m == "both" else wrap_miss(pid)
                    trackers[m][pid] = PersonTracker(
                        pid, pred, 24, list(NAMES), sinks[m],
                        upper_predict=base_preds.get("upper"))
                tr = trackers[m][pid]
                tr.missed = 0
                tr.feed(frame_idx, kps_fed)
        for m in models:
            for pid in [p for p in trackers[m] if p not in seen]:
                trackers[m][pid].missed += 1
                if trackers[m][pid].missed > PersonTracker.MAX_MISSED:
                    del trackers[m][pid]

        carry_frames += len(carried)
        pstats = {}
        for person in people:
            pid = person["person_id"]
            prof = kp_profile(person["keypoints"])
            kps = person["keypoints"]
            xs = [k["x"] for k in kps]; ys = [k["y"] for k in kps]
            prof["cx"] = round(float(np.mean(xs)), 3)
            prof["cy"] = round(float(np.mean(ys)), 3)
            prof["g"] = 1 if held_map.get(pid) else 0
            pstats[str(pid)] = prof
        frame_stats.append({
            "t": round(t_now[0], 2), "f": raw_idx, "n": len(people),
            "c": [int(pid) for pid, _, _ in carried],
            "p": pstats,
        })

    cap.release()
    for m in models:
        for tr in trackers[m].values():
            tr.flush()
    elapsed = time.time() - t0

    # ---- 汇总 ----
    eps = episodes_from_frames(frame_stats, fps=rec_fps / max(1, stride))
    summ = {
        "elapsed_s": round(elapsed, 1),
        "n_frames": n_frames,
        "seg_counts": {m: len(segs[m]) for m in models},
        "seg_counts_uniq": {m: sum(1 for x in segs[m] if not x["dup"]) for m in models},
        "verdict_hist": {m: dict(sorted(_hist([x["verdict"] for x in segs[m] if not x["dup"]]).items()))
                         for m in models},
        "guard_hist": {m: dict(sorted(_hist([str(x["guard"]) for x in segs[m] if not x["dup"]]).items()))
                       for m in models},
        "gate": {"enabled": gate is not None, "note": gate_msg,
                 "low_frames": int(gate_lows), "max_q_prob": round(gate_qmax, 5)},
        "carry_pid_frames": int(carry_frames),
        "kp_repaired_frames": int(guard.n_held),
        "episodes": eps,
        "episode_counts": {k: len(v) for k, v in eps.items()},
        "n_held_frames": int(sum(1 for fr in frame_stats for p in fr["p"].values() if p["g"])),
    }

    report = {
        "tag": tag,
        "video": os.path.basename(video),
        "rec_fps": round(rec_fps, 2),
        "frame_skip": int(frame_skip),
        "stride": int(stride),
        "raw_frames": total_raw,
        "duration_s": round(total_raw / rec_fps, 1),
        "models": {"both": "RF+LSTM(v8.11 frozen)+upper_head",
                   "missing": miss_name},
        "summary": summ,
        "segments": {m: segs[m] for m in models},
        "frame_stats": frame_stats,
    }
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return report


def _hist(xs):
    out = defaultdict(int)
    for x in xs:
        out[x] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--win", type=int, nargs=4, default=list(WIN_1210))
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tag", default="live")
    ap.add_argument("--json", default=None)
    ap.add_argument("--frame-skip", type=int, default=None)
    ap.add_argument("--no-gate", action="store_true")
    args = ap.parse_args()
    out = args.json or os.path.join(
        ROOT, "results", "fyp_A4_20261219", f"a4_eval_{args.tag}.json")
    r = run(args.video, tuple(args.win), args.stride, args.tag, out,
            frame_skip=args.frame_skip, gate_enabled=not args.no_gate)
    s = r["summary"]
    print(f"[done] {args.tag}  {s['elapsed_s']}s  frames={s['n_frames']}")
    for m in ("both", "missing"):
        print(f"  {m}: segs={s['seg_counts'][m]} uniq={s['seg_counts_uniq'][m]} "
              f"verdict={s['verdict_hist'][m]}")
        print(f"    guard={s['guard_hist'][m]}")
    print(f"  gate: {s['gate']}")
    print(f"  carry_pid_frames={s['carry_pid_frames']} "
          f"kp_repaired_frames={s['kp_repaired_frames']} "
          f"held_frames={s['n_held_frames']}")
    print(f"  episodes per pid: {s['episode_counts']}")
    print(f"[json] {out}")


if __name__ == "__main__":
    main()
