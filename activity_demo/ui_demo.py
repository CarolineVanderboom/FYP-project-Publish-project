# -*- coding: utf-8 -*-
"""
ui_demo.py —— FYP Track A 的简单 UI（方案 A：OpenCV 原生窗口 + HUD 增强）

定位：只做显示 / 控制层，不改检测、特征、模型、阈值。核心识别逻辑全部直接
复用 live_demo.py（同一个 backend、PersonTracker、KeypointGuard、PersonCarry、
load_predictor / load_upper_predictor），与 live_demo.main() 逐行同构。

界面（在 live_demo 基础上只加三样东西）：
  1. 顶部状态条：左 = persons 人数（含 +N held），右 = fps / 模型 / 推理延迟 / 帧号；
     录制时右侧追加 ● REC mm:ss，暂停时显示 PAUSED。
  2. 每人头顶标签（原有）：动作名 + 置信度 + [legs off] / [wrists held] / [held] 等提示。
  3. 底部快捷键条：SPACE 暂停 · R 录制 · S 截图 · 1 摄像头 · 2 视频 · Q 退出。

输入源：
  --source 0                摄像头（默认，与原 live_demo 相同）
  --source path/to/clip.mp4 视频文件
  --video  path/to/clip.mp4 可选，给快捷键 2 用；若 --source 是视频则默认同 --source

输出：
  results/ui_recordings/ui_YYYYmmdd_HHMMSS.mp4   按 R 开始/停止录制（带 HUD）
  results/ui_recordings/ui_shot_YYYYmmdd_HHMMSS.png   按 S 截图

运行：
  .venv/bin/python activity_demo/ui_demo.py
  .venv/bin/python activity_demo/ui_demo.py --source 0
  .venv/bin/python activity_demo/ui_demo.py --source activity_demo/data/raw_actions/biceps_curl_001.mp4
  .venv/bin/python activity_demo/ui_demo.py --source <video> --no-window --max-frames 300  # 无窗口冒烟
  .venv/bin/python activity_demo/ui_demo.py --model missing              # A2.6：A2.4 融合+画质门控/双警示
  .venv/bin/python activity_demo/ui_demo.py --model missing --no-gate    # 退回 A2.4（无门控/警示）
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend                    # noqa: E402
from vis import draw_skeleton                                 # noqa: E402
from live_demo import (                                       # noqa: E402
    MAX_PERSONS, YOLO_PATH, UPPER_HEAD,
    is_ghost, mean_kpt_conf, PersonCarry, KeypointGuard, PersonTracker,
    load_classes, load_predictor, load_upper_predictor, person_label_pos,
    draw_quality_banner,
)

OUT_DIR = os.path.join(ROOT, "results", "ui_recordings")

# 视频文件模式切镜检测：64x36 灰度缩略图帧间平均绝对差（实测镜内 ≤8、切镜 28~54）
CUT_DIFF = 20.0

# UI colors (BGR)
C_GOOD = (0, 200, 0)
C_WARN = (0, 165, 255)
C_GRAY = (200, 200, 200)
C_RED = (0, 0, 255)
C_WHITE = (235, 240, 245)


# ----------------------------------------------------------------------------
# HUD drawing
# ----------------------------------------------------------------------------
def _alpha_rect(frame, x0, y0, x1, y1, alpha=0.65, color=(0, 0, 0)):
    """半透明矩形（原地画在 frame 上）。"""
    H, W = frame.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return frame
    roi = frame[y0:y1, x0:x1]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    return frame


def draw_top_bar(frame, left, left_color, right, paused=False, rec_text=""):
    H, W = frame.shape[:2]
    bar_h = 48
    _alpha_rect(frame, 0, 0, W, bar_h, alpha=0.68)
    cv2.putText(frame, left, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.82,
                left_color, 2, cv2.LINE_AA)
    rt = right
    if rec_text:
        rt = rec_text + "  ·  " + rt
    if paused:
        rt = "PAUSED  ·  " + rt
    (tw, _), _ = cv2.getTextSize(rt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(frame, rt, (W - tw - 14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                C_GRAY, 1, cv2.LINE_AA)
    return frame


def draw_bottom_bar(frame, left, right=""):
    H, W = frame.shape[:2]
    bar_h = 28
    _alpha_rect(frame, 0, H - bar_h, W, H, alpha=0.68)
    cv2.putText(frame, left, (12, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                C_GRAY, 1, cv2.LINE_AA)
    if right:
        (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(frame, right, (W - tw - 12, H - 9), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, C_GRAY, 1, cv2.LINE_AA)
    return frame


def draw_person_tag(frame, text, x, y, color):
    """每人头顶标签：深色半透明底 + 彩色字（颜色沿用 PersonTracker.render）。"""
    H, W = frame.shape[:2]
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    x0 = max(0, min(W - tw - 8, x - 3))
    y0 = max(0, min(H - th - base - 6, y - th - 4))
    _alpha_rect(frame, x0, y0, x0 + tw + 8, y0 + th + base + 6, alpha=0.62)
    cv2.putText(frame, text, (x0 + 4, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, color, 2, cv2.LINE_AA)
    return frame


# ---- 显示层去重：carried（橙色 [held] 残影）与当帧实测的人是同一个身体时丢掉 ----
def _kp_bbox(kps, min_conf=0.25):
    pts = [(k["x"], k["y"]) for k in kps if k.get("conf", 1.0) >= min_conf]
    if not pts:
        return None
    xs, ys = zip(*pts)
    return (min(xs), min(ys), max(xs), max(ys))


def _bbox_overlap_ratio(a, b):
    """返回 (IoU, 交集/a面积)。a=carried 框，b=实测框（归一化坐标）。"""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return (inter / union if union > 0 else 0.0,
            inter / area_a if area_a > 0 else 0.0)


def is_shadow_duplicate(kps_carried, people, iou_thr=0.20, cover_thr=0.50):
    """carried 骨架是不是当帧某个实测人的旧 ID 残影。

    BoT-SORT 偶尔给同一个人换了新 ID，旧 ID 在 MAX_MISSED 帧内还没销号，
    PersonCarry 又把它当"漏检的人"继续画橙色 [held] 骨架 → 同一个人身上
    叠出两副骨架（偏一点，像飞出去）。若 carried 的外框与实测人重叠，
    就是同一身体的残影，不画。
    """
    a = _kp_bbox(kps_carried)
    if a is None:
        return False
    for p in people:
        b = _kp_bbox(p["keypoints"])
        if b is None:
            continue
        iou, cover = _bbox_overlap_ratio(a, b)
        if iou > iou_thr or cover > cover_thr:
            return True
    return False


# ----------------------------------------------------------------------------
# Source helpers
# ----------------------------------------------------------------------------
def open_source(src):
    """src: '0' 或视频路径。返回 (cap, is_camera, src_fps, label)。"""
    if str(src).isdigit():
        cap = cv2.VideoCapture(int(src))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap, True, 30.0, f"CAM {src}"
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return cap, False, float(fps), os.path.basename(str(src))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["both", "rf", "lstm", "missing"],
                    default="both")
    ap.add_argument("--source", default="0",
                    help="摄像头索引（如 0）或视频文件路径")
    ap.add_argument("--video", default="", help="快捷键 2 用的视频路径（可选）")
    ap.add_argument("--debug", action="store_true",
                    help="终判段落盘 npz（同 live_demo --debug）")
    ap.add_argument("--no-window", action="store_true",
                    help="不弹窗（自动化冒烟用，通常配 --max-frames）")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="最多处理 N 帧后退出（0=不限制）")
    ap.add_argument("--record", action="store_true",
                    help="启动即开始录制（自动化冒烟用）")
    ap.add_argument("--no-gate", action="store_true",
                    help="A2.6：--model missing 默认带画质门控路由+双警示；加此开关退回 A2.4")
    args = ap.parse_args()

    if args.model in ("lstm", "both") and not os.path.exists(
            os.path.join(HERE, "models", "lstm_model.pt")):
        print("[错误] 没有 LSTM 模型，先跑 train_lstm.py")
        return
    if args.model in ("rf", "both") and not os.path.exists(
            os.path.join(HERE, "models", "rf_model.joblib")):
        print("[错误] 没有 RF 模型，先跑 train.py")
        return
    if args.model == "missing":
        from fusion_missing import models_available
        if not models_available():
            print("[错误] 没有 A2.4 缺失融合模型（先跑 train_missing_aware.py + train_A2_3.py）")
            return

    classes, seq_len = load_classes(args.model)
    # A2.6：--model missing 默认挂上画质门控（--no-gate 可退回 A2.4）
    from quality_gate_live import gate_from_argv
    gate, gate_msg = gate_from_argv(args)
    if gate_msg:
        print(gate_msg)
    predict, model_name = load_predictor(args.model, len(classes), gate=gate)
    gate_impl = getattr(predict, "_gate_impl", None)
    names = classes + [f"class{i}" for i in range(len(classes), 32)]
    upper_predict = load_upper_predictor() if UPPER_HEAD else None
    backend = make_backend("yolo", model_path=YOLO_PATH)
    print(f"[加载] {model_name}，{len(classes)} 类：{', '.join(classes)}")

    video_hint = args.video
    if not video_hint and not str(args.source).isdigit():
        video_hint = str(args.source)

    cap, is_camera, src_fps, src_label = open_source(args.source)
    if not cap.isOpened():
        print(f"[错误] 打不开输入源：{args.source}")
        return
    if is_camera:
        print("[提示] 摄像头打不开时检查 macOS 隐私设置")
    print(f"[输入] {src_label}  ({'摄像头' if is_camera else f'视频 {src_fps:.1f} fps'})")
    print("[提示] SPACE 暂停 · R 录制 · S 截图 · 1 摄像头 · 2 视频 · Q 退出")
    print("[提示] 站立不动=STANDING；动作中 ~0.6s 出中间结果，停稳 ~0.7s 锁定。")

    # ---- pipeline state（与 live_demo.main 相同的一套）----
    kp_guard = KeypointGuard()
    carry = PersonCarry()
    trackers = {}
    frame_idx = 0
    fps = 0.0
    fps_hist = []
    lat_ms = 0.0
    debug_log = []

    # ---- UI state ----
    paused = False
    paused_frame = None
    last_pause_t = -1.0
    PAUSE_DEBOUNCE = 0.25
    prev_thumb = None
    WIN = f"FYP UI [{model_name}]  SPACE暂停 R录制 S截图 1摄像头 2视频 Q退出"
    last_shown = None
    last_top = ("no person", C_GRAY)
    last_right = ""
    writer = None
    rec_path = None
    rec_t0 = 0.0
    rec_frame_cnt = 0
    auto_rec_done = False

    def reset_pipeline(clear_debug=True):
        nonlocal kp_guard, carry, trackers, frame_idx, fps, debug_log
        kp_guard = KeypointGuard()
        carry = PersonCarry()
        trackers = {}
        frame_idx = 0
        fps = 0.0
        fps_hist.clear()
        if gate is not None:
            gate.reset()                 # A2.6：切源/切镜不把上一路画质带过来
        if clear_debug:
            debug_log = []

    def debug_sink(pid, F, verdict, raw_idx, prob, ankle_bad, merged):
        debug_log.append({"pid": pid, "F": F, "verdict": verdict,
                          "prob": float(prob), "merged": bool(merged),
                          "raw": names[raw_idx] if raw_idx < len(names) else f"class{raw_idx}",
                          "ankle_bad": ankle_bad})

    def stop_recording():
        nonlocal writer, rec_path
        if writer is not None:
            writer.release()
            print(f"[录制] 已保存 → {rec_path}  ({rec_frame_cnt} 帧)")
        writer = None
        rec_path = None

    def start_recording(frame_shape):
        nonlocal writer, rec_path, rec_t0, rec_frame_cnt
        os.makedirs(OUT_DIR, exist_ok=True)
        rec_path = os.path.join(OUT_DIR, time.strftime("ui_%Y%m%d_%H%M%S.mp4"))
        H, W = frame_shape[:2]
        writer = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 src_fps if not is_camera else 24.0, (W, H))
        rec_t0 = time.time()
        rec_frame_cnt = 0
        print(f"[录制] 开始 → {rec_path}")

    def save_shot(frame):
        if frame is None:
            return
        os.makedirs(OUT_DIR, exist_ok=True)
        p = os.path.join(OUT_DIR, time.strftime("ui_shot_%Y%m%d_%H%M%S.png"))
        cv2.imwrite(p, frame)
        print(f"[截图] 已保存 → {p}")

    def switch_source(src):
        nonlocal cap, is_camera, src_fps, src_label, paused, paused_frame, last_shown, prev_thumb
        new_cap, cam, f, lab = open_source(src)
        if not new_cap.isOpened():
            print(f"[错误] 打不开输入源：{src}")
            return False
        old = cap
        cap, is_camera, src_fps, src_label = new_cap, cam, f, lab
        old.release()
        if writer is not None:
            stop_recording()
        reset_pipeline()
        paused = False
        paused_frame = None
        last_shown = None
        prev_thumb = None
        print(f"[输入] 切换到 {src_label}")
        return True

    frame_budget = args.max_frames if args.max_frames > 0 else None
    try:
        while True:
            loop_t0 = time.perf_counter()
            # ---------- 键盘处理（暂停时也要响应）----------
            key = -1
            if not args.no_window:
                # 暂停时空转降频（30ms），避免 %CPU 打满
                key = cv2.waitKey(30 if paused else 1) & 0xFF
                if key == 255:
                    key = -1
            else:
                # 无窗口模式：只受 frame_budget 控制
                key = -1

            if key in (ord("q"), 27):
                break
            if key == 32:                    # SPACE: 暂停/继续（防抖，避免按下+抬起被算两次）
                now = time.time()
                if last_shown is not None and now - last_pause_t >= PAUSE_DEBOUNCE:
                    last_pause_t = now
                    paused = not paused
                    paused_frame = None
                    if not paused:
                        fps_hist.clear()
                    print("[暂停]" if paused else "[继续]")
            elif key in (ord("r"), ord("R")):
                if writer is None:
                    if last_shown is not None:
                        start_recording(last_shown.shape)
                else:
                    stop_recording()
            elif key in (ord("s"), ord("S")):
                save_shot(last_shown)
            elif key == ord("1"):
                switch_source("0")
            elif key == ord("2"):
                if video_hint:
                    switch_source(video_hint)
                else:
                    print("[提示] 没有配置视频源：用 --source <video> 或 --video <path>")

            # ---------- 暂停：同一个窗口显示冻结的最后一帧 + PAUSED 条 ----------
            if paused:
                if args.no_window:
                    break
                if paused_frame is None and last_shown is not None:
                    paused_frame = draw_top_bar(
                        last_shown.copy(), last_top[0], last_top[1],
                        last_right, paused=True)
                if paused_frame is not None:
                    cv2.imshow(WIN, paused_frame)
                continue

            # ---------- 读帧 ----------
            ok, frame = cap.read()
            if not ok:
                print(f"[输入] 结束：{src_label}")
                break
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
            if args.record and writer is None and not auto_rec_done:
                start_recording(frame.shape)
                auto_rec_done = True

            frame_idx += 1
            # 视频文件模式：检测硬切镜（拼好的多段视频换场景），重置跟踪/接力，
            # 避免上一个人在新场景里留下橙色 [held] 残影。摄像头模式不做。
            if not is_camera:
                thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                   (64, 36)).astype(np.float32)
                if prev_thumb is not None and float(
                        np.mean(np.abs(thumb - prev_thumb))) > CUT_DIFF:
                    print("[输入] 检测到切镜 → 重置跟踪状态")
                    reset_pipeline(clear_debug=False)
                    frame_idx = 1
                prev_thumb = thumb
            fps_hist.append(time.time())
            if len(fps_hist) > 15:
                fps_hist.pop(0)
            if len(fps_hist) >= 2:
                span = fps_hist[-1] - fps_hist[0]
                if span > 1e-6:
                    fps = (len(fps_hist) - 1) / span

            t0 = time.perf_counter()

            # A2.6：YOLO 之前看原始输入画质（滚动窗口判"极差环境"）
            if gate is not None:
                gate.push_frame(frame)

            # ---------- 与 live_demo.main 相同的识别/跟踪逻辑 ----------
            people = backend.process_frame(frame)
            people = [p for p in people if not is_ghost(p["keypoints"])]
            if len(people) > MAX_PERSONS:
                people = sorted(people, key=lambda p: mean_kpt_conf(p["keypoints"]),
                                reverse=True)[:MAX_PERSONS]
            people, carried = carry.update(people, set(trackers))
            # 显示层去重：同一身体换了新 ID 时，旧 ID 的橙色 [held] 残影不画
            carried = [c for c in carried
                       if not is_shadow_duplicate(c[1], people)]

            if not people and not carried:
                top_text, top_color = "no person", C_GRAY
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
                            debug_sink if args.debug else None,
                            upper_predict=upper_predict)
                    tr = trackers[pid]
                    tr.missed = 0
                    seen.add(pid)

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
                    frame = draw_skeleton(
                        frame, tr.kps_draw if tr.kps_draw else person["keypoints"])

                    text, color, prob = tr.render()
                    conf_txt = f"  {prob * 100:.0f}%" if prob is not None else ""
                    if (gate_impl is not None and tr.conf_low
                            and prob is not None):
                        text += "  [low confidence]"
                    if not tr.ankle_ok:
                        text += "  [legs off]"
                    if tr.wrist_filled:
                        text += "  [wrists held]"
                    if tr.wrist_edge:
                        text += "  [wrists at TOP edge!]"
                    if tr.repeat_cnt:
                        text += f"  (x{tr.repeat_cnt + 1})"
                    x, y = person_label_pos(person["keypoints"], frame.shape)
                    frame = draw_person_tag(frame, f"P{pid} {text}{conf_txt}", x, y, color)
                for pid, kps_c, miss_c in carried:
                    tr = trackers.get(pid)
                    if tr is None:
                        continue
                    frame = draw_skeleton(frame, kps_c)
                    text, color, prob = tr.render()
                    conf_txt = f"  {prob * 100:.0f}%" if prob is not None else ""
                    if (gate_impl is not None and tr.conf_low
                            and prob is not None):
                        text += "  [low confidence]"
                    x, y = person_label_pos(kps_c, frame.shape)
                    frame = draw_person_tag(frame, f"P{pid} {text}{conf_txt}  [held]",
                                            x, y, color)
                for pid in [p for p in trackers if p not in seen]:
                    trackers[pid].missed += 1
                    if trackers[pid].missed > PersonTracker.MAX_MISSED:
                        del trackers[pid]
                top_text = f"persons: {len(people)}"
                if carried:
                    top_text += f" (+{len(carried)} held)"
                top_color = C_GOOD if people else C_WARN

            # ---------- 延迟 / HUD ----------
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lat_ms = dt_ms if lat_ms == 0 else 0.85 * lat_ms + 0.15 * dt_ms
            rec_text = ""
            if writer is not None:
                rec_text = f"● REC {int(time.time() - rec_t0):02d}s"
            right = f"{fps:.0f} fps · {model_name} · {lat_ms:.0f} ms · f{frame_idx}"
            frame = draw_top_bar(frame, top_text, top_color, right,
                                 paused=False, rec_text=rec_text)
            if gate is not None and gate.low:
                frame = draw_quality_banner(frame, gate.banner_text(), y0=48)
            frame = draw_bottom_bar(
                frame,
                "SPACE 暂停 · R 录制 · S 截图 · 1 摄像头 · 2 视频 · Q 退出",
                src_label)

            last_shown = frame.copy()
            last_top = (top_text, top_color)
            last_right = right

            # ---------- 录制 / 显示 ----------
            if writer is not None:
                writer.write(frame)
                rec_frame_cnt += 1
            if not args.no_window:
                cv2.imshow(WIN, frame)
                # 视频文件模式按源帧率节奏播放，避免跑得比源快
                if not is_camera:
                    wait_s = 1.0 / max(src_fps, 1.0) - (time.perf_counter() - loop_t0)
                    if wait_s > 0:
                        time.sleep(wait_s)
            if frame_budget is not None and frame_idx >= frame_budget:
                break
    finally:
        if writer is not None:
            stop_recording()
        if cap is not None:
            cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    # 与 live_demo 一致的 debug 落盘
    if args.debug and debug_log:
        os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
        out = os.path.join(HERE, "results",
                           f"ui_debug_{time.strftime('%Y%m%d_%H%M%S')}.npz")
        np.savez_compressed(out,
                            F=np.array([d["F"].astype(np.float32) for d in debug_log],
                                       dtype=object),
                            pid=np.array([d["pid"] for d in debug_log]),
                            verdict=np.array([str(d["verdict"]) for d in debug_log]),
                            prob=np.array([d["prob"] for d in debug_log]),
                            raw=np.array([str(d["raw"]) for d in debug_log]),
                            ankle_bad=np.array([d["ankle_bad"] for d in debug_log]))
        print(f"[debug] {len(debug_log)} 个终判段已存 → {out}")


if __name__ == "__main__":
    main()
