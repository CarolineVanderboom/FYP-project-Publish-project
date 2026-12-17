# -*- coding: utf-8 -*-
"""
eval_multiperson.py —— 多人检测/跟踪 + 各自识别的离线评测（2026-12-15）

和 sim_multiperson.py 的区别：
  - sim_multiperson 只打印"判定正确数"，把 ID 问题藏在了后面；
  - 本脚本把【检测/跟踪】本身也量化：每帧检出人数、ID 数、ID 切换、
    每个 ID 的存活区间与空洞，再叠加每人的判定。

用法：
  .venv/bin/python activity_demo/eval_multiperson.py
  .venv/bin/python activity_demo/eval_multiperson.py --json results/metrics/multi_person_eval.json
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend          # noqa: E402
from live_demo import PersonTracker, MAX_PERSONS     # noqa: E402
from actions import NAMES                            # noqa: E402
import sim_live_check as S                           # noqa: E402
import sim_multiperson as M                          # noqa: E402

PAIRS = [
    ("squat_001", "biceps_curl_001"),
    ("shoulder_press_001", "jumping_jack_001"),
    ("arms_raised_001", "standing_005"),
]


def eval_pair(va, vb, backend, predict, seq_len=24):
    truth = {"L": "_".join(va.split("_")[:-1]),
             "R": "_".join(vb.split("_")[:-1])}
    vp = M.make_two_person(va, vb)

    # 单遍扫描：检测统计 + tracker 判定，共用同一批 pid（两遍会因
    # YOLO 跟踪器状态跨视频递进而导致 pid 对不上）
    n_frames = 0
    per_frame = []          # [(frame_idx, [pid, ...])]
    pid_span = {}           # pid -> {first,last,n,cx_sum,cy_sum}
    verdicts = {}
    trackers = {}
    cap = cv2.VideoCapture(vp)
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        n_frames += 1
        people = backend.process_frame(frame)
        pids = [int(p["person_id"]) for p in people]
        per_frame.append((n_frames, pids))
        for person in people:
            pid = int(person["person_id"])
            kps = person["keypoints"]
            cx = float(np.mean([k["x"] for k in kps]))
            cy = float(np.mean([k["y"] for k in kps]))
            if pid not in pid_span:
                pid_span[pid] = {"first": n_frames, "last": n_frames,
                                 "n": 0, "cx_sum": 0.0}
            d = pid_span[pid]
            d["first"] = min(d["first"], n_frames)
            d["last"] = max(d["last"], n_frames)
            d["n"] += 1
            d["cx_sum"] += cx

        if not people:
            for tr in trackers.values():
                tr.hard_reset()
                tr.missed += 1
            continue
        if len(people) > MAX_PERSONS:
            people = sorted(
                people,
                key=lambda p: float(np.mean([k.get("conf", 0.0)
                                             for k in p["keypoints"]])),
                reverse=True)[:MAX_PERSONS]
        seen = set()
        for person in people:
            pid = int(person["person_id"])
            if pid not in trackers:
                def _mk(pid_):
                    def sink(p_, F, last_pred, raw_idx, prob, ankle_bad, merged):
                        if isinstance(last_pred[0], str):
                            v = last_pred[0]
                        else:
                            v = NAMES[last_pred[0]] if last_pred[0] < len(NAMES) \
                                else f"class{last_pred[0]}"
                        verdicts.setdefault(pid_, []).append(
                            {"final": v,
                             "raw": NAMES[raw_idx] if raw_idx < len(NAMES) else str(raw_idx),
                             "p": round(float(prob), 3),
                             "seg_len": int(len(F)),
                             "ankle_bad": bool(ankle_bad)})
                    return sink
                trackers[pid] = PersonTracker(pid, predict, seq_len,
                                              list(NAMES), _mk(pid))
            tr = trackers[pid]
            tr.missed = 0
            seen.add(pid)
            tr.feed(frame_idx, person["keypoints"])
        for pid in list(trackers):
            if pid not in seen:
                trackers[pid].missed += 1
                if trackers[pid].missed > PersonTracker.MAX_MISSED:
                    del trackers[pid]
    cap.release()
    for tr in trackers.values():
        tr.flush()

    det_hist = {0: 0, 1: 0, 2: 0}
    for _, pids in per_frame:
        det_hist[min(len(pids), 2)] = det_hist.get(min(len(pids), 2), 0) + 1

    pids_info = []
    for pid, d in sorted(pid_span.items()):
        cx = d["cx_sum"] / d["n"]
        side = "L" if cx < 0.5 else "R"
        fr = [f for f, ps in per_frame if pid in ps]
        gaps = []
        prev = fr[0]
        for f in fr[1:]:
            if f - prev > 1:
                gaps.append([prev + 1, f - 1])
            prev = f
        pids_info.append({
            "pid": pid, "side": side, "frames": d["n"],
            "first": d["first"], "last": d["last"],
            "missing_in_span": (d["last"] - d["first"] + 1) - d["n"],
            "gaps": gaps,
        })

    # 结算：按 pid 的 side 找 truth
    judged = []
    n_ok = n_tot = 0
    for pid, vs in sorted(verdicts.items()):
        info = next((x for x in pids_info if x["pid"] == pid), None)
        side = info["side"] if info else "?"
        t = truth.get(side, "?")
        for v in vs:
            ok = v["final"] == t
            n_tot += 1
            n_ok += int(ok)
            judged.append({"pid": pid, "side": side, "truth": t, **v,
                           "ok": ok})

    # ID 切换：同一侧出现 >1 个 pid
    switches = []
    for side in ("L", "R"):
        ps = [x for x in pids_info if x["side"] == side]
        if len(ps) > 1:
            switches.append({"side": side,
                             "pids": [x["pid"] for x in ps],
                             "note": "同一侧被切成多个 ID"})

    return {
        "pair": [va, vb], "truth": truth, "n_frames": n_frames,
        "det_hist": {str(k): v for k, v in det_hist.items()},
        "n_pids_seen": len(pids_info), "pids": pids_info,
        "id_switches": switches,
        "verdicts": judged,
        "n_ok": n_ok, "n_tot": n_tot,
    }


def main():
    json_out = None
    if "--json" in sys.argv:
        json_out = sys.argv[sys.argv.index("--json") + 1]

    backend = make_backend("yolo", model_path=os.path.join(ROOT, "yolo11s-pose.pt"))
    predict = S.load_predictors()["ens"]

    rows = []
    for va, vb in PAIRS:
        r = eval_pair(va, vb, backend, predict)
        rows.append(r)
        t = r["truth"]
        print(f"\n==== 双人: 左={t['L']} / 右={t['R']}（{r['n_frames']} 帧）====")
        print(f"  检出人数分布: 2人={r['det_hist'].get('2',0)}帧, "
              f"1人={r['det_hist'].get('1',0)}帧, 0人={r['det_hist'].get('0',0)}帧")
        print(f"  出现过的 person_id: {[x['pid'] for x in r['pids']]}"
              f"（期望 2，多=跟踪漂移）")
        for p in r["pids"]:
            print(f"    pid={p['pid']} side={p['side']} 存活 {p['first']}..{p['last']} "
                  f"({p['frames']}帧, 空洞 {p['missing_in_span']}帧, gaps={p['gaps'][:3]})")
        for sw in r["id_switches"]:
            print(f"  [!] ID 切换: side={sw['side']} pids={sw['pids']}")
        for v in r["verdicts"]:
            mark = "OK " if v["ok"] else "BAD"
            print(f"  [{mark}] P{v['pid']}({v['side']}, 期望 {v['truth']}): "
                  f"{v['final']} (raw={v['raw']} p={v['p']}, seg_len={v['seg_len']})")
        print(f"  -> {r['n_ok']}/{r['n_tot']} 正确")

    n_ok = sum(r["n_ok"] for r in rows)
    n_tot = sum(r["n_tot"] for r in rows)
    n_sw = sum(len(r["id_switches"]) for r in rows)
    n_pid = sum(r["n_pids_seen"] for r in rows)
    print(f"\n==== 总计: 判定 {n_ok}/{n_tot} | ID 切换组数 {n_sw}/3 | "
          f"总 pid 数 {n_pid}（期望 6）====")

    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "summary": {
                "n_ok": n_ok, "n_tot": n_tot,
                "id_switch_pairs": n_sw, "n_pids": n_pid}},
                f, ensure_ascii=False, indent=2)
        print("saved:", json_out)


if __name__ == "__main__":
    main()
