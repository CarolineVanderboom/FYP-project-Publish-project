# -*- coding: utf-8 -*-
"""
eval_multiperson_live.py —— 真机双人录屏的「多人检测 / 跟踪 / 判定」离线评测

背景（2026-12-15）：
  导师要 multi-person detection 的结果。我们之前只有「合成双人」（两段单人视频
  左右拼），而现场真实双人测试是有的：12/10 晚的 live demo 录屏（两人同框、
  persons: 2）。本脚本把那份录屏按当前管线（v8.6）离线重放，量化：
    ① 检测：每帧检出几个人（真是 2 人）→ 2 人全检出率 / 漏检 / 多检出(幽灵)
    ② 跟踪：画面左侧那个人 / 右侧那个人 各自被分到几个 person_id → ID 切换次数
    ③ 判定：每个人独立终判了什么动作（证明互不串扰）

同构性：与 live_demo.py / replay_screen.py 同一份 YoloPoseBackend、同一套幽灵
过滤（GHOST_CONF_MIN）、同一份 PersonTracker、同一个 CONF_MIN。仅多了统计。

用法：
  .venv/bin/python activity_demo/eval_multiperson_live.py \
      <录屏.mov> [--win 0 66 3024 1964] [--stride 1] [--tag 1941]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend                     # noqa: E402
from actions import NAMES                                      # noqa: E402
import live_demo                                                # noqa: E402
from live_demo import (PersonTracker, resample_predict,        # noqa: E402
                       GHOST_CONF_MIN, MAX_PERSONS, mean_kpt_conf,
                       CONF_MIN, is_ghost, KeypointGuard, PersonCarry)
from replay_screen import load_predictors, YOLO_PATH           # noqa: E402

# 12/10 19:32 / 19:41 两段录屏：live 窗口满宽，顶部 0~65 行是黑边，HUD 在窗口内
WIN_1210 = (0, 66, 3024, 1964)


def _side_of(cx):
    return "L" if cx < 0.5 else "R"


def evaluate(video, win, stride, tag, out_dir, frame_skip=None):
    cap = cv2.VideoCapture(video)
    rec_fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # v8.9 离线回放时间基准对齐：live 摄像头 30 fps + FRAME_SKIP=2 → 15 特征帧/秒。
    # 12/10 录屏只有 ~12.4 fps：若照搬 skip=2 → 6.2 特征帧/秒，所有按"特征帧
    # 计数"的窗口（MAX_SEG 150 = 24 s、CALM_N 8 = 1.3 s、MERGE_GAP 14 …）都被
    # 拉长 ~2.4 倍，且相邻特征帧间隔 0.16 s（live 0.067 s）→ 帧间位移/运动量
    # 也被放大 → 段吞并 2~4 个动作、播报滞后十几秒。回放按录制 fps 选 skip，
    # 让特征帧率 ≈ live 的 15 Hz（12.4 fps → skip=1 → 12.4 Hz）。
    if frame_skip is None:
        frame_skip = 2 if rec_fps >= 20 else 1
    live_demo.FRAME_SKIP = int(frame_skip)
    preds = load_predictors()
    backend = make_backend("yolo", model_path=YOLO_PATH)
    guard = KeypointGuard()
    carry = PersonCarry()        # v8.11 漏检接力（只用于覆盖统计/显示）

    x0, y0, x1, y1 = win
    aspect = (x1 - x0) / max(1.0, float(y1 - y0))
    segs = []
    frames = []          # 每个采样帧：t, n_det, [(pid, cx, cy, mconf)]
    trackers = {}
    id_events = []       # (t, event)
    raw_idx = 0
    frame_idx = 0
    t = 0.0

    def sink(pid, F, verdict, raw_idx_, prob, ankle_bad, merged):
        if isinstance(verdict, tuple) and isinstance(verdict[0], int):
            vname = NAMES[verdict[0]] if verdict[0] < len(NAMES) else str(verdict[0])
        else:
            vname = "uncertain"
        segs.append({
            "pid": pid, "t_end": t,
            "verdict": vname,
            "verdict_prob": float(prob),
            "raw": NAMES[raw_idx_] if raw_idx_ < len(NAMES) else str(raw_idx_),
            "prob": float(prob),
            "seg_len": len(F),
            "reason": trackers[pid].last_final_reason,
            "guard": trackers[pid].guard_reason,
            "dup": bool(trackers[pid].announced_dup),
        })

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_idx += 1
        if raw_idx % stride != 0:
            continue
        frame_idx += 1
        t = raw_idx / rec_fps
        crop = frame[y0:y1, x0:x1]
        people = backend.process_frame(crop)
        # 幽灵过滤（与 live 同口径）；v8.11：漏检由 PersonCarry 接力（仅显示/覆盖统计）
        people = [p for p in people if not is_ghost(p["keypoints"])]
        if len(people) > MAX_PERSONS:
            people = sorted(people,
                            key=lambda p: mean_kpt_conf(p["keypoints"]),
                            reverse=True)[:MAX_PERSONS]
        people, carried = carry.update(people, set(trackers))

        if not people and not carried:
            for tr in trackers.values():
                tr.hard_reset()
                tr.missed += 1
            for pid in [p for p, tr in trackers.items()
                        if tr.missed > PersonTracker.MAX_MISSED]:
                id_events.append((round(t, 1), f"P{pid} 销号(连续丢失)"))
                del trackers[pid]
            frames.append({"t": t, "n": 0, "det": []})
            continue

        seen = set()
        det_info = []
        for person in people:
            pid = person["person_id"]
            if pid not in trackers:
                trackers[pid] = PersonTracker(pid, preds["ens"], 24,
                                              list(NAMES), sink,
                                              upper_predict=preds.get("upper"))
                id_events.append((round(t, 1), f"P{pid} 出现"))
            tr = trackers[pid]
            tr.missed = 0
            seen.add(pid)
            kps_fed, _held = guard.apply(pid, person["keypoints"], aspect)
            tr.feed(frame_idx, kps_fed)
            xs = [k["x"] for k in person["keypoints"]]
            ys = [k["y"] for k in person["keypoints"]]
            det_info.append({
                "pid": int(pid),
                "cx": float(np.mean(xs)), "cy": float(np.mean(ys)),
                "mconf": float(mean_kpt_conf(person["keypoints"])),
            })
        for pid in [p for p in trackers if p not in seen]:
            trackers[pid].missed += 1
            if trackers[pid].missed > PersonTracker.MAX_MISSED:
                id_events.append((round(t, 1), f"P{pid} 销号(遮挡超时)"))
                del trackers[pid]
        frames.append({"t": t, "n": len(people), "det": det_info,
                       "carry": [int(pid) for pid, _, _ in carried]})

    cap.release()
    for tr in trackers.values():
        tr.flush()

    # ---------------- 统计 ----------------
    n_frames = len(frames)
    det_hist = defaultdict(int)
    covered_hist = defaultdict(int)
    carry_frames = 0
    for f in frames:
        det_hist[min(f["n"], 3)] += 1
        nc = len(f.get("carry", []))
        covered_hist[min(f["n"] + nc, 3)] += 1
        carry_frames += nc

    # pid 画像
    pid_stat = defaultdict(lambda: {"n": 0, "t0": None, "t1": None,
                                    "cx_sum": 0.0, "conf_sum": 0.0})
    for f in frames:
        for d in f["det"]:
            s = pid_stat[d["pid"]]
            s["n"] += 1
            s["t0"] = f["t"] if s["t0"] is None else min(s["t0"], f["t"])
            s["t1"] = f["t"] if s["t1"] is None else max(s["t1"], f["t"])
            s["cx_sum"] += d["cx"]
            s["conf_sum"] += d["mconf"]
    pids = {}
    for pid, s in sorted(pid_stat.items()):
        pids[pid] = {
            "frames": s["n"],
            "t0": round(s["t0"], 1), "t1": round(s["t1"], 1),
            "cx_mean": round(s["cx_sum"] / s["n"], 3),
            "side": _side_of(s["cx_sum"] / s["n"]),
            "mconf": round(s["conf_sum"] / s["n"], 3),
        }

    # 左右位 ID 切换：只看"恰好 2 人"的帧，按 cx 排左/右
    side_seq = {"L": [], "R": []}
    for f in frames:
        if f["n"] == 2:
            d = sorted(f["det"], key=lambda x: x["cx"])
            side_seq["L"].append((f["t"], d[0]["pid"]))
            side_seq["R"].append((f["t"], d[1]["pid"]))

    def runs(seq):
        out = []
        cur = None
        for t_, pid in seq:
            if cur is None or pid != cur["pid"]:
                cur = {"pid": pid, "t0": t_, "t1": t_, "n": 1}
                out.append(cur)
            else:
                cur["t1"] = t_
                cur["n"] += 1
        return out

    side_runs = {s: [{"pid": r["pid"], "t0": round(r["t0"], 1),
                      "t1": round(r["t1"], 1), "n": r["n"]}
                     for r in runs(side_seq[s])] for s in ("L", "R")}
    side_switches = {s: max(0, len(side_runs[s]) - 1) for s in ("L", "R")}

    # 每个 pid 的判定段（side 由该 pid 的平均 cx 决定）
    def pid_side(pid):
        return pids.get(pid, {}).get("side", "?")

    seg_by_side = {"L": [], "R": [], "?": []}
    for i, s in enumerate(segs):
        sd = pid_side(s["pid"])
        seg_by_side.setdefault(sd, []).append({
            "idx": i, "pid": s["pid"], "t": round(s["t_end"], 1),
            "pidx": s["verdict"] if isinstance(s["verdict"], str)
                    else (s["verdict"][0] if s["verdict"] else "uncertain"),
            "raw": s["raw"], "prob": round(s["prob"], 3),
            "len": s["seg_len"], "reason": s["reason"],
            "guard": s["guard"], "dup": s["dup"],
        })

    # 检出不足 2 人的连续片段（合并相邻空档）
    low_runs = []
    cur = None
    for f in frames:
        if f["n"] < 2:
            if cur is None:
                cur = {"t0": f["t"], "t1": f["t"], "n": 1, "min": f["n"]}
            else:
                cur["t1"] = f["t"]; cur["n"] += 1
                cur["min"] = min(cur["min"], f["n"])
        else:
            if cur is not None:
                low_runs.append(cur); cur = None
    if cur is not None:
        low_runs.append(cur)
    low_runs = [{"t0": round(x["t0"], 1), "t1": round(x["t1"], 1),
                 "frames": x["n"], "min_persons": x["min"]} for x in low_runs]

    # 去重后的播报数 / 每侧动作段
    def uniq(ss):
        return [x for x in ss if not x["dup"]]

    report = {
        "video": os.path.basename(video),
        "tag": tag,
        "rec_fps": round(rec_fps, 2),
        "frame_skip": int(frame_skip),
        "raw_frames": total_raw,
        "sampled_frames": n_frames,
        "stride": stride,
        "duration_s": round(total_raw / rec_fps, 1),
        "det_hist": {str(k): v for k, v in sorted(det_hist.items())},
        "det_hist_pct": {str(k): round(100.0 * v / max(n_frames, 1), 1)
                         for k, v in sorted(det_hist.items())},
        # v8.11：det_hist = 真实检出（含已知 pid 放宽后的幽灵过滤）；
        # covered_hist = 检出 ∪ 短暂接力（PersonCarry 显示保持，上限 CARRY_MAX 帧）
        "covered_hist": {str(k): v for k, v in sorted(covered_hist.items())},
        "covered_hist_pct": {str(k): round(100.0 * v / max(n_frames, 1), 1)
                             for k, v in sorted(covered_hist.items())},
        "carry_pid_frames": int(carry_frames),
        "n_pids": len(pids),
        "kp_repaired_frames": int(guard.n_held),
        "pids": {str(k): v for k, v in pids.items()},
        "side_runs": {k: v for k, v in side_runs.items()},
        "side_switches": side_switches,
        "id_events": id_events,
        "frame_n": [[round(f["t"], 2), f["n"]] for f in frames],
        "low_runs": low_runs,
        "segs_total": len(segs),
        "segs_by_side": {k: v for k, v in seg_by_side.items()},
        "segs_by_side_uniq": {k: uniq(v) for k, v in seg_by_side.items()},
    }
    return report


def print_report(r):
    print(f"\n========== {r['tag']}  {r['video']}  ==========")
    print(f"时长 {r['duration_s']}s | 录屏 {r['rec_fps']}fps | stride {r['stride']} "
          f"| 处理 {r['sampled_frames']} 帧")
    print("\n--- ① 每帧检出人数（真值：画面里 2 人）---")
    for k in sorted(r["det_hist"], key=int):
        print(f"  {k} 人: {r['det_hist'][k]:4d} 帧 "
              f"({r['det_hist_pct'][k]:.1f}%)")
    if "covered_hist" in r:
        print("  [含漏检接力 covered_hist] " + "  ".join(
            f"{k}人:{v}({r['covered_hist_pct'][k]:.1f}%)"
            for k, v in sorted(r["covered_hist"].items(), key=lambda x: int(x[0]))))
    print("\n--- ② 每个 person_id ---")
    for pid, v in r["pids"].items():
        print(f"  P{pid:<3s} {v['side']} 位  {v['frames']:4d} 帧  "
              f"{v['t0']:>5.1f}~{v['t1']:>5.1f}s  "
              f"cx={v['cx_mean']:.2f} mean_conf={v['mconf']:.2f}")
    print("\n--- ③ 左/右位置的 ID 连续性（只看恰好 2 人的帧）---")
    for s in ("L", "R"):
        print(f"  {s} 位: 切了 {r['side_switches'][s]} 次 → {len(r['side_runs'][s])} 段")
        for run in r["side_runs"][s]:
            print(f"     P{run['pid']}  {run['t0']:>5.1f}~{run['t1']:>5.1f}s "
                  f"({run['n']} 帧)")
    print("\n--- ④ 判定段（按人分）---")
    for s in ("L", "R", "?"):
        ss = r["segs_by_side"].get(s, [])
        if not ss:
            continue
        u = r["segs_by_side_uniq"].get(s, [])
        print(f"  [{s} 位] 终判 {len(ss)} 段 / 去重后 {len(u)} 段")
        for x in ss:
            dup = " 重复" if x["dup"] else ""
            g = f" 护栏={x['guard']}" if x["guard"] else ""
            print(f"    @{x['t']:>5.1f}s P{x['pid']} 判={x['pidx']:<12s} "
                  f"raw={x['raw']:<12s} p={x['prob']:.2f} 长={x['len']} "
                  f"{x['reason']}{dup}{g}")
    print(f"\n--- 人数不足 2 的连续片段（真值 2 人同框）---")
    for x in r["low_runs"]:
        print(f"  {x['t0']:>5.1f}~{x['t1']:>5.1f}s  {x['frames']} 帧  最低 {x['min_persons']} 人")
    print("\n--- ID 事件 ---")
    for t_, ev in r["id_events"]:
        print(f"  t={t_:>6.1f}s  {ev}")
    print(f"\n[人数汇总] 恰 2 人帧占 {r['det_hist'].get('2',0)}/{r['sampled_frames']}"
          f" = {r['det_hist_pct'].get('2',0)}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--win", type=int, nargs=4, default=list(WIN_1210))
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tag", default="live")
    ap.add_argument("--json", default=None)
    ap.add_argument("--frame-skip", type=int, default=None,
                    help="回放特征帧采样步长；默认按录制 fps 自动（>=20fps→2，否则 1）")
    args = ap.parse_args()

    r = evaluate(args.video, tuple(args.win), args.stride, args.tag,
                 os.path.join(ROOT, "results", "metrics"),
                 frame_skip=args.frame_skip)
    print_report(r)
    out = args.json or os.path.join(ROOT, "results", "metrics",
                                    f"multi_person_live_{args.tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
    print(f"\n[落盘] {out}")


if __name__ == "__main__":
    main()
