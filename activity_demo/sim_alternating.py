# -*- coding: utf-8 -*-
"""
sim_alternating.py —— 交替动作测试的离线复现（诊断脚本）

用户 live 习惯："A→B→A→B" 快速交替（每个动作后 ~1s 停顿读判定）。
旧版无条件 MERGE_GAP 合并把相邻两个动作缝成杂交段：
  深蹲+弯举 → 全判 squat；肩推+X → uncertain / 大运动量动作通吃。
本脚本用真实录像拼"交替流"（中间垫 standing 录像里的干净站立帧），
A/B 对比合并门控(ended_standing)开关前后的判定序列。
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import sim_live_check as S                      # noqa: E402
from src.pose_backends import make_backend     # noqa: E402

RAW = os.path.join(HERE, "data", "raw_actions")
TMP = "/tmp/alt_test"
PAUSE_FRAMES = 26   # ~1.0s：CALM 判定 ~0.65s + 读判定后换动作 ~0.35s


def load_frames(path):
    out = []
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def action_span(frames, thr=6.0):
    """返回动作起止下标（闭区间），用画面差分找。"""
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    diffs = [0.0] + [float(np.mean(cv2.absdiff(gray[i], gray[i - 1])))
                     for i in range(1, len(gray))]
    mids = [max(diffs[max(0, i - 3):i + 3]) for i in range(len(diffs))]
    act = [i for i, d in enumerate(mids) if d > thr]
    if not act:
        return 0, len(frames) - 1
    return max(0, act[0] - 2), min(len(frames) - 1, act[-1] + 3)


def split_action_pause(frames, pause_len=PAUSE_FRAMES):
    """把录像切成（动作段, 动作后的天然站立帧段）。

    阈值自适应（人只占画面一小块，整帧均值差分被稀释，绝对阈值不可用）：
    thr = 60 分位 × 0.8。取【最长】的运动块作为动作（忽略结尾按 ESC 的
    小抖动），动作结束后紧跟的站立帧就是"用户读判定"的垫帧——同一
    视频、同一背景，YOLO 检测稳定（用外部站立视频的帧曾因重编码后
    检测不稳定导致状态机被 NO_PERSON 清空）。
    """
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    diffs = np.array([0.0] + [float(np.mean(cv2.absdiff(gray[i], gray[i - 1])))
                              for i in range(1, len(gray))])
    thr = max(0.4, float(np.percentile(diffs, 60)) * 0.8)
    mids = np.array([diffs[max(0, i - 3):i + 3].max() for i in range(len(diffs))])
    moving = mids > thr
    blocks = []
    s = None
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
    bs, be = max(blocks, key=lambda b: b[1] - b[0])          # 最长运动块=动作
    action = frames[max(0, bs - 2):min(len(frames), be + 4)]
    pause = frames[min(len(frames) - 1, be + 5):min(len(frames), be + 5 + pause_len)]
    if len(pause) < pause_len:                                # 站立段不够就循环补
        pause = (pause * (pause_len // max(1, len(pause)) + 1))[:pause_len]
    return action, pause


def make_alternating(a_name, b_name, pause_frame=None, rounds=2, pause=PAUSE_FRAMES):
    os.makedirs(TMP, exist_ok=True)
    fa = load_frames(os.path.join(RAW, f"{a_name}.mp4"))
    fb = load_frames(os.path.join(RAW, f"{b_name}.mp4"))
    h, w = fa[0].shape[:2]
    # 不同日期录的视频分辨率可能不同，统一 resize（否则 VideoWriter 坏流）
    fb = [f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h)) for f in fb]
    sega, pausea = split_action_pause(fa)
    segb, pauseb = split_action_pause(fb)
    out_path = os.path.join(TMP, f"alt_{a_name}_{b_name}.mp4")
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for _ in range(rounds):
        for seg, paus in ((sega, pausea), (segb, pauseb)):
            for f in seg:
                vw.write(f)
            for f in paus:
                vw.write(f)
    vw.release()
    return out_path


def main():
    backend = make_backend("yolo", model_path=os.path.join(ROOT, "yolo11s-pose.pt"))
    preds = S.load_predictors()

    pairs = [
        ("squat_001", "biceps_curl_001"),
        ("shoulder_press_001", "jumping_jack_001"),
        ("arms_raised_001", "shoulder_press_002"),
    ]
    for gate_on in (False, True):
        S.MERGE_GATE = gate_on
        print(f"\n################ 合并门控: {'ON(新逻辑)' if gate_on else 'OFF(旧行为)'} ################")
        for a, b in pairs:
            vp = make_alternating(a, b)
            segs = S.collect_segments(vp, backend)
            truth = [a.split("_")[0], b.split("_")[0]] * 2
            print(f"\n--- 交替 {a} <-> {b}（真值: {truth}）---")
            for mname in ("rf", "ens"):
                evs = []
                for s in segs:
                    r = S.resample_predict(s["F"], preds[mname])
                    if r is None:
                        continue
                    idx, prob = r
                    conf_min = S.CONF_MIN if not s["ankle_bad"] else max(S.CONF_MIN, S.HARD_CONF_MIN)
                    verdict = S.NAMES[idx] if prob >= conf_min else "uncertain"
                    evs.append((verdict, prob, s["merged"], len(s["F"])))
                ok_n = sum(1 for v, p, m, l in evs for t in truth if v == t) // max(1, len(truth) // 2)
                seq = " | ".join(f"{v}({p:.2f}){'M' if m else ''}" for v, p, m, l in evs)
                print(f"  [{mname}] 判定序列: {seq}")


if __name__ == "__main__":
    main()
