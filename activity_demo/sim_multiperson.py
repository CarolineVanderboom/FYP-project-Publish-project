# -*- coding: utf-8 -*-
"""
sim_multiperson.py —— 多人模式的离线回归（诊断脚本，不进主线）

把两个单人训练录像左右拼接成"双人视频"，两人各自做各的动作，
跑与 live_demo 完全一致的多人管线（YOLO track → 按 person_id
实例化 PersonTracker），验证：
  1. 跟踪 ID 稳定（两人各自一个 ID，不漂移、不串号）
  2. 每人各自判定正确（甲深蹲、乙弯举，互不干扰）

用法：
  .venv/bin/python activity_demo/sim_multiperson.py            # 默认 3 组配对
  .venv/bin/python activity_demo/sim_multiperson.py squat jumping_jack ...
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend            # noqa: E402
from live_demo import (PersonTracker,                 # noqa: E402
                       resample_predict, MAX_PERSONS)
from actions import NAMES                              # noqa: E402
import sim_live_check as S                             # noqa: E402

RAW = os.path.join(HERE, "data", "raw_actions")
TMP = "/tmp/multi_test"
W_OUT, H_OUT = 1280, 720
PAUSE_FRAMES = 26          # 动作后垫的站立帧（模拟读判定→下一轮）


def load_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def split_action_pause(frames, pause_len=PAUSE_FRAMES):
    """把录像切成（动作段, 动作后的天然站立帧段）。

    取【最长】的运动块作为动作（忽略结尾按 ESC 的小抖动）；
    动作结束后紧跟的静止帧当垫帧——同一视频、同一背景，
    YOLO 检测稳定（2026-12-03 的教训：外部站立帧重编码后
    检测不稳、垫帧会把人垫没）。阈值自适应：整帧均值差分
    被人只占画面一小块稀释，绝对阈值不可用（60 分位 × 0.8）。
    """
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    diffs = [0.0] + [float(np.mean(cv2.absdiff(gray[i], gray[i - 1])))
                     for i in range(1, len(gray))]
    mids = [max(diffs[max(0, i - 3):i + 3]) for i in range(len(diffs))]
    thr = max(1.5, float(np.percentile(mids, 60)) * 0.8)
    moving = [d > thr for d in mids]
    blocks, s = [], None
    for i, mv in enumerate(moving):
        if mv and s is None:
            s = i
        elif not mv and s is not None:
            blocks.append((s, i - 1))
            s = None
    if s is not None:
        blocks.append((s, len(moving) - 1))
    if not blocks:
        return frames, frames[:pause_len]
    bs, be = max(blocks, key=lambda b: b[1] - b[0])     # 最长运动块=动作
    action = frames[max(0, bs - 2):min(len(frames), be + 4)]
    pause = frames[min(len(frames) - 1, be + 5):min(len(frames), be + 5 + pause_len)]
    if len(pause) < pause_len:
        pause = (pause * (pause_len // max(1, len(pause)) + 1))[:pause_len]
    return action, pause


def fit_half(frame):
    """把 1280×720 的原帧放进 640×720 的半幅画布（等比缩放 + 上下留黑）。

    千万别用 cv2.resize 直接拉到 640×720：横向压扁一半 = 人的像素肩宽
    减半，而特征是肩宽归一化的 → 帧间坐标噪声的相对幅度放大 ~2 倍，
    垫帧期的运动量超 CALM 阈值 → 段永远不 finalize（实测踩坑）。
    """
    h, w = frame.shape[:2]
    scale = (W_OUT // 2) / w
    nw, nh = W_OUT // 2, max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (nw, nh))
    canvas = np.zeros((H_OUT, W_OUT // 2, 3), dtype=np.uint8)
    dy = (H_OUT - nh) // 2
    canvas[dy:dy + nh, :] = resized
    return canvas


def make_two_person(va, vb, rounds=2):
    """左右拼接两个视频的动作时序 → 双人视频。返回路径。"""
    fa = load_frames(os.path.join(RAW, f"{va}.mp4"))
    fb = load_frames(os.path.join(RAW, f"{vb}.mp4"))
    sega, pa = split_action_pause(fa)
    segb, pb = split_action_pause(fb)

    def timeline(seg, pause, n_rounds):
        out = []
        for _ in range(n_rounds):
            out += list(seg)
            out += list(pause)
        return out

    ta, tb = timeline(sega, pa, rounds), timeline(segb, pb, rounds)
    n = max(len(ta), len(tb))
    ta += [ta[-1]] * (n - len(ta))
    tb += [tb[-1]] * (n - len(tb))

    os.makedirs(TMP, exist_ok=True)
    out_path = os.path.join(TMP, f"multi_{va}_{vb}.mp4")
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                         (W_OUT, H_OUT))
    for i in range(n):
        vw.write(np.hstack([fit_half(ta[i]), fit_half(tb[i])]))
    vw.release()
    return out_path


def run_multi_video(vpath, backend, predict, seq_len=24):
    """跑与 live_demo 同构的多人主循环。返回每人 {pid: {...}}。"""
    events = {int: None}
    verdicts = {}          # pid -> [verdict, ...]
    raw_verdicts = {}      # pid -> [(raw, prob), ...]
    side_x = {}            # pid -> 最近质心 x（左右归属）

    def make_sink():
        def sink(pid, F, last_pred, raw_idx, prob, ankle_bad, merged):
            # last_pred 可能是 (idx, prob) 元组，也可能是 ("uncertain", prob)
            # 元组（v8.4 起）；兼容旧的纯字符串形态。
            if isinstance(last_pred, str):
                v = last_pred
            elif isinstance(last_pred[0], str):
                v = last_pred[0]
            else:
                v = (NAMES[last_pred[0]] if last_pred[0] < len(NAMES)
                     else f"class{last_pred[0]}")
            verdicts.setdefault(pid, []).append(v)
            raw_verdicts.setdefault(pid, []).append(
                (NAMES[raw_idx] if raw_idx < len(NAMES) else f"class{raw_idx}",
                 float(prob)))
        return sink

    trackers = {}
    cap = cv2.VideoCapture(vpath)
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        people = backend.process_frame(frame)
        if not people:
            for tr in trackers.values():
                tr.hard_reset()
                tr.missed += 1
            continue
        if len(people) > MAX_PERSONS:
            people = sorted(
                people, key=lambda p: float(np.mean(
                    [k.get("conf", 0.0) for k in p["keypoints"]])),
                reverse=True)[:MAX_PERSONS]
        seen = set()
        for person in people:
            pid = person["person_id"]
            if pid not in trackers:
                trackers[pid] = PersonTracker(pid, predict, seq_len,
                                              list(NAMES), make_sink())
            tr = trackers[pid]
            tr.missed = 0
            seen.add(pid)
            kps = person["keypoints"]
            side_x[pid] = float(np.mean([k["x"] for k in kps]))
            tr.feed(frame_idx, kps)
        for pid in list(trackers):
            if pid not in seen:
                trackers[pid].missed += 1
                if trackers[pid].missed > PersonTracker.MAX_MISSED:
                    del trackers[pid]
    cap.release()
    for tr in trackers.values():
        tr.flush()      # 录像结尾强制终判未完的段
    return verdicts, raw_verdicts, side_x, frame_idx


def main():
    pairs = [(a, b) for a, b in zip(sys.argv[1::2], sys.argv[2::2])] or [
        ("squat_001", "biceps_curl_001"),
        ("shoulder_press_001", "jumping_jack_001"),
        ("arms_raised_001", "standing_005"),
    ]
    backend = make_backend("yolo", model_path=os.path.join(ROOT, "yolo11s-pose.pt"))
    preds = S.load_predictors()
    predict = preds["ens"]

    n_ok = n_tot = 0
    for va, vb in pairs:
        truth_a = "_".join(va.split("_")[:-1])      # squat_001 -> squat
        truth_b = "_".join(vb.split("_")[:-1])
        vp = make_two_person(va, vb)
        verdicts, raws, side_x, n_frames = run_multi_video(vp, backend, predict)
        os.remove(vp)

        print(f"\n==== 双人: 左={truth_a} / 右={truth_b}（{n_frames} 帧）====")
        print(f"  出现的 person_id: {sorted(verdicts.keys())}  "
              f"ID 数: {len(verdicts)}（期望 2，多=跟踪漂移，少=漏检）")
        for pid in sorted(verdicts.keys()):
            side = "左" if side_x.get(pid, 0.5) < 0.5 else "右"
            truth = truth_a if side == "左" else truth_b
            vs = verdicts[pid]
            ok_n = sum(1 for v in vs if v == truth)
            n_tot += len(vs)
            n_ok += ok_n
            seq = " | ".join(
                f"{v}[{r[0]} {r[1]:.2f}]" for v, r in zip(vs, raws[pid]))
            print(f"  P{pid}({side}, 期望 {truth}): {ok_n}/{len(vs)} 正确")
            print(f"        {seq}")
    print(f"\n==== 双人回归总计: {n_ok}/{n_tot} ====")


if __name__ == "__main__":
    main()
