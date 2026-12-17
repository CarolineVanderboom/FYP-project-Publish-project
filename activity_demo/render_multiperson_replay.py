# -*- coding: utf-8 -*-
"""
render_multiperson_replay.py —— 把真机双人录屏的「离线重跑」渲染成可看的视频

2026-12-16 v3（方案1「calm display」：用户反馈离线回放 P2 骨架橙/绿狂闪）：
  只改【显示层】，判定/指标/json 完全不变（不碰 live_demo / 模型 / 权重）：
  · 骨架所有点、线一律画绿色实心（腕仍红点）；补全/KeypointGuard 顶替/
    PersonCarry 接力都不再染橙、不再换空心圈 —— 整副骨架零变色。
  · 画布右上角固定一个小角标（灰底小字）：live / repair×n / geom-held /
    carried（可组合），用来诚实标注本帧哪些点是推断的，但它不覆盖骨架。
  · 片头/片尾卡图例同步更新；其余管线与 v2 逐帧一致（纯黑底、只画重跑输出）。

2026-12-15 v2（用户要求：画面里只保留离线重跑的骨架和识别信息）：
  原录屏里的绿骨架/旧标签是当年烤进像素的，擦不掉 —— 所以画布改为
  【纯黑底】：

      · 不显示原录屏的任何像素（不叠加、不淡化、不并排）
      · 只画本次重跑的输出：
          绿线 + 实心点 = 本帧检测到的关键点（手腕红点）
          橙线 + 橙空心圈 = hold 补全的推断点（inferred）
          白字面板 = P{id} + 当前判定（含概率）
          顶栏 = detected n/2 | ID: P1(L) P2(R) | switches | 时间
      · 默认渲染【完整时长】（不截断）；--score-until 只影响片尾统计口径

处理管线与 eval_multiperson_live.py / live_demo.py 完全一致：
  YOLO11s-pose (model.track persist) → 幽灵过滤 (mean conf ≥ 0.35)
  → PersonTracker v8.7 (同 seq_len=24 / 同集成模型) → 逐帧渲染

用法：
  .venv/bin/python activity_demo/render_multiperson_replay.py \
      "/Users/zhangyihan/Desktop/录屏2026-12-10 19.41.00.mov" \
      --tag 1941 --score-until 132.6 \
      --out results/videos/multi_person_replay_1941.mp4
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend                # noqa: E402
from actions import NAMES                                  # noqa: E402
import live_demo as live_demo_mod                            # noqa: E402
from live_demo import (PersonTracker, GHOST_CONF_MIN, MAX_PERSONS, mean_kpt_conf,  # noqa: E402
                       is_ghost, KeypointGuard, PersonCarry)
from replay_screen import load_predictors, YOLO_PATH       # noqa: E402
from vis import draw_skeleton as vis_draw_skeleton, CONF_DRAW  # noqa: E402
from features import SKELETON as KP_SKELETON, kps_to_array  # noqa: E402

# v8.11 calm display（见文件头 2026-12-16 v3）：所有骨架点/线统一绿色（腕红），
# 推断点的身份只写在右上角小角标里，不再用橙色/空心圈去染整副骨架。
CALM = True

WIN_1210 = (0, 66, 3024, 1964)
HUD_H = 46               # 顶栏高度（px），独立于内容区，不遮挡骨架

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)
ORANGE = (0, 165, 255)
GREEN = (0, 200, 0)
GRAY = (170, 170, 170)
BG = (16, 16, 16)
HUD_BG = (26, 26, 26)


def panel(img, x, y, text, fg, scale=0.6, thick=2, pad=9, alpha=0.82):
    """半透明深底文字面板，返回 (x, y, w, h)。自动夹在画面内。"""
    (tw, th), bl = cv2.getTextSize(text, FONT, scale, thick)
    w, h = tw + 2 * pad, th + 2 * pad + bl
    x = int(max(0, min(x, img.shape[1] - w)))
    y = int(max(0, min(y, img.shape[0] - h)))
    roi = img[y:y + h, x:x + w]
    overlay = np.full_like(roi, (34, 34, 34))
    img[y:y + h, x:x + w] = cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0)
    cv2.putText(img, text, (x + pad, y + pad + th), FONT, scale, fg, thick, cv2.LINE_AA)
    return x, y, w, h


def card(lines, w, h):
    """黑底卡片。lines = [(text, scale, color, thick), ...] 垂直居中。"""
    img = np.full((h, w, 3), 18, np.uint8)
    heights = []
    for text, s, col, th in lines:
        (tw, tht), bl = cv2.getTextSize(text, FONT, s, th)
        heights.append(tht + bl + int(22 * s / 0.6))
    total = sum(heights)
    y = (h - total) // 2
    for (text, s, col, th), lh in zip(lines, heights):
        (tw, tht), bl = cv2.getTextSize(text, FONT, s, th)
        cv2.putText(img, text, ((w - tw) // 2, y + tht), FONT, s, col, th, cv2.LINE_AA)
        y += lh
    return img


def draw_skeleton_calm(frame_bgr, keypoints, color=GREEN):
    """calm display：所有骨骼线/点统一绿色实心（腕红点），不区分 inferred、不变色。

    几何与 vis.draw_skeleton 完全一致（同 CONF_DRAW、同 SKELETON 连线表），
    只是忽略 inferred 标记 —— 推断点不再染橙/画空心圈，消除橙绿闪烁。
    """
    out = frame_bgr.copy()
    a = kps_to_array(keypoints)
    h, w = out.shape[:2]
    for i, j in KP_SKELETON:
        if a[i, 2] < CONF_DRAW or a[j, 2] < CONF_DRAW:
            continue
        p1 = (int(a[i, 0] * w), int(a[i, 1] * h))
        p2 = (int(a[j, 0] * w), int(a[j, 1] * h))
        cv2.line(out, p1, p2, color, 2, cv2.LINE_AA)
    for i in range(17):
        x, y, c = a[i]
        if c < CONF_DRAW:
            continue
        pt = (int(x * w), int(y * h))
        col = (0, 0, 255) if i in (9, 10) else color   # 腕红点
        cv2.circle(out, pt, 4, col, -1, cv2.LINE_AA)
    return out


def corner_tag(img, text, y=None, pad=7, scale=0.5):
    """右上角固定位置的小角标（灰底小字）：live / repair×n / geom-held / carried。"""
    (tw, th), bl = cv2.getTextSize(text, FONT, scale, 1)
    w, h = tw + 2 * pad, th + bl + 2 * pad - 2
    x = img.shape[1] - w - 12
    if y is None:
        y = HUD_H + 8
    roi = img[y:y + h, x:x + w]
    overlay = np.full_like(roi, (30, 30, 30))
    img[y:y + h, x:x + w] = cv2.addWeighted(overlay, 0.78, roi, 0.22, 0)
    cv2.rectangle(img, (x, y), (x + w, y + h), (85, 85, 85), 1)
    cv2.putText(img, text, (x + pad, y + pad + th), FONT, scale,
                (210, 210, 210), 1, cv2.LINE_AA)
    return x, y, w, h


_KEEP_KEYS = None


def kp_extent(kps, out_w, content_h, dy):
    """关键点的像素范围（画在内容区里，坐标来自归一化值）。"""
    xs = [float(k["x"]) for k in kps if -0.15 <= float(k["x"]) <= 1.15]
    ys = [float(k["y"]) for k in kps if -0.15 <= float(k["y"]) <= 1.15]
    if not xs or not ys:
        return None
    return (min(xs) * out_w, min(ys) * content_h + dy,
            max(xs) * out_w, max(ys) * content_h + dy)


_SHORT = {
    "uncertain -- retry the move": "uncertain",
    "uncertain -- legs not visible (step back)": "uncertain (legs off)",
    "uncertain -- no body movement detected": "uncertain (no body motion)",
    "uncertain -- arms did not move": "uncertain (arms still)",
    "uncertain -- no recognized action": "uncertain (no match)",
    "LOW CONF: wrists hidden -- step back": "low conf (wrists hidden)",
    "STANDING (no action)": "standing",
    "  (ongoing)": " (ongoing)",
}


def short_render(tr):
    """把 PersonTracker.render() 的 (text,color,prob) 压成一行短标签。"""
    text, color, prob = tr.render()
    for k, v in _SHORT.items():
        text = text.replace(k, v)
    if text.startswith("listening... ("):
        text = text.replace("listening... (", "listening (").replace(" frames)", ")")
    if prob is not None:
        text = f"{text}  {prob * 100:.0f}%"
    return text, color


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--win", type=int, nargs=4, default=list(WIN_1210))
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tag", default="live")
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--card", type=int, default=3, help="片头/片尾卡秒数")
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--until", type=float, default=None,
                    help="渲染截止时间（秒）；默认 None = 完整时长")
    ap.add_argument("--score-until", type=float, default=None,
                    help="统计汇总的截止时间（秒）—— 与 eval_multiperson_live 口径一致；"
                         "默认 None = 与 --until 相同（或全片）")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    rec_fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # v8.9：与 eval_multiperson_live 同步的时间基准对齐——live 30fps+skip2 → 15Hz；
    # 12.4fps 录屏回放取 skip=1（12.4Hz≈15Hz），不再 6.2Hz（窗口被拉长 2.4 倍）。
    live_demo_mod.FRAME_SKIP = 1 if rec_fps < 20 else 2
    fps = args.fps or rec_fps
    x0, y0, x1, y1 = args.win
    cw, ch = x1 - x0, y1 - y0
    out_w = args.width
    scale = out_w / cw
    content_h = int(round(ch * scale))
    out_h = content_h + HUD_H

    score_until = args.score_until
    if score_until is None:
        score_until = args.until if args.until is not None else (n_total / rec_fps)

    tag = args.tag
    if args.video.endswith("19.41.00.mov"):
        rec_label = "2026-12-10 19:41  (146.4 s, 12.4 fps)"
    elif args.video.endswith("19.32.12.mov"):
        rec_label = "2026-12-10 19:32  (163.8 s, 12.6 fps)"
    else:
        rec_label = os.path.basename(args.video)

    out = args.out or os.path.join(ROOT, "results", "videos",
                                   f"multi_person_replay_{tag}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), fps,
                         (out_w, out_h))
    if not vw.isOpened():
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (out_w, out_h))
        print("[warn] avc1 打不开，回退 mp4v")

    n_card = max(1, int(round(args.card * fps)))
    intro_lines = [
        ("Multi-person detection — offline re-run (v8.11, calm display)", 1.05, WHITE, 2),
        ("", 0.5, WHITE, 1),
        (f"Source: two-person recording {rec_label}", 0.70, YELLOW, 2),
        ("", 0.4, WHITE, 1),
        ("CANVAS = re-run output ONLY (no pixels from the original recording)", 0.70, WHITE, 2),
        ("all skeleton points/lines green = current landmark estimate (wrists red)", 0.64, GRAY, 1),
        ("corner tag = repair / geom-held / carried frame (display only; verdicts unchanged)", 0.64, GRAY, 1),
        ("white panel = person ID + current verdict and confidence", 0.64, GRAY, 1),
        ("", 0.4, WHITE, 1),
        ("Pipeline: YOLO11s-pose + tracking → ghost filter → PersonTracker v8.11 → RF+LSTM ensemble", 0.56, GRAY, 1),
        ("v8.11: during a move the label shows live streamed (ongoing) prediction; back to standing ~1.2 s after resting", 0.56, GRAY, 1),
        (f"Full clip rendered: 0 – {n_total / rec_fps:.1f} s   |   scored span: 0 – {score_until:.1f} s",
         0.60, GRAY, 1),
    ]
    intro = card(intro_lines, out_w, out_h)
    for _ in range(n_card):
        vw.write(intro)

    preds = load_predictors()
    backend = make_backend("yolo", model_path=YOLO_PATH)
    guard = KeypointGuard()
    carry = PersonCarry()        # v8.11：漏检出时整副骨架接力（calm display：角标 carried）
    aspect = (x1 - x0) / max(1.0, float(y1 - y0))

    trackers = {}
    raw_idx = 0
    frame_idx = 0
    t = 0.0
    stat_frames = 0
    stat_hist = {0: 0, 1: 0, 2: 0}
    pids_seen = set()
    side_last = {"L": None, "R": None}
    side_switches = {"L": 0, "R": 0}

    def sink(pid, F, verdict, raw_idx_, prob, ankle_bad, merged):
        pass

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_idx += 1
        if raw_idx % args.stride != 0:
            continue
        frame_idx += 1
        t = raw_idx / rec_fps
        if args.until is not None and t > args.until:
            break

        crop = frame[y0:y1, x0:x1]
        people = backend.process_frame(crop)
        # 幽灵过滤；v8.11：漏检由 PersonCarry 接力（calm display：角标 carried）
        people = [p for p in people if not is_ghost(p["keypoints"])]
        if len(people) > MAX_PERSONS:
            people = sorted(people,
                            key=lambda p: mean_kpt_conf(p["keypoints"]),
                            reverse=True)[:MAX_PERSONS]
        people, carried = carry.update(people, set(trackers))

        # ---- 黑底画布：只画重跑输出 ----
        img = np.full((out_h, out_w, 3), BG, np.uint8)
        content = img[HUD_H:, :]          # 内容区（高 content_h）

        if t <= score_until:
            stat_frames += 1
            stat_hist[min(len(people), 2)] = stat_hist.get(min(len(people), 2), 0) + 1
        det_info = []
        draw_list = []
        # v8.11 calm display：本帧的推断类型（只用于右上角小角标）
        flag_geom = []       # KeypointGuard 整副骨架顶替的 pid
        flag_carry = []      # PersonCarry 漏检接力的 pid
        flag_repair = []     # 单人局部补全（腕/膝/踝等）的 pid

        if people or carried:
            seen = set()
            for person in people:
                pid = person["person_id"]
                if pid not in trackers:
                    trackers[pid] = PersonTracker(pid, preds["ens"], 24,
                                                  list(NAMES), sink,
                                                  upper_predict=preds.get("upper"))
                tr = trackers[pid]
                tr.missed = 0
                seen.add(pid)
                kps_fed, _held = guard.apply(pid, person["keypoints"], aspect)
                tr.feed(frame_idx, kps_fed)
                # 画【补全后】的点（feed 内部更新 kps_draw：绿=实测、橙=inferred）
                kps_draw = tr.kps_draw if tr.kps_draw else person["keypoints"]
                if _held:
                    flag_geom.append(pid)
                elif any(k.get("inferred") for k in kps_draw):
                    flag_repair.append(pid)
                cx = float(np.mean([k["x"] for k in person["keypoints"]]))
                det_info.append((int(pid), cx, person["keypoints"], kps_draw, tr, False))
                if t <= score_until:
                    pids_seen.add(int(pid))
            # v8.11：漏检接力（calm display：骨架仍绿、角标 carried、标签带 [held]）
            for pid_c, kps_c, miss_c in carried:
                tr = trackers.get(pid_c)
                if tr is None:
                    continue
                flag_carry.append(pid_c)
                cx = float(np.mean([k["x"] for k in kps_c]))
                det_info.append((int(pid_c), cx, kps_c, kps_c, tr, True))
            for pid in [p for p in trackers if p not in seen]:
                trackers[pid].missed += 1
                if trackers[pid].missed > PersonTracker.MAX_MISSED:
                    del trackers[pid]

        # 左右位 ID 切换统计（只在恰 2 个真实检出帧，且还在 scored span 内）
        det_real = [x for x in det_info if not x[5]]
        if len(det_real) == 2 and t <= score_until:
            d = sorted(det_real, key=lambda x: x[1])
            for side, item in zip(("L", "R"), d):
                if side_last[side] is not None and side_last[side] != item[0]:
                    side_switches[side] += 1
                side_last[side] = item[0]

        # ---- 顶栏 ----
        n = len(det_real)
        n_held = len(det_info) - n
        y_txt = 31
        det_txt = f"detected: {n}/2" + (f"  (+{n_held} held)" if n_held else "")
        cv2.putText(img, det_txt, (14, y_txt), FONT, 0.72,
                    GREEN if n == 2 else ORANGE, 2, cv2.LINE_AA)
        # v8.11：det_txt 带 "(+k held)" 时变宽，旧版写死 x=205 会与
        # "ID: P1(L)" 叠字（1:56 抽帧发现）→ 按实测宽度右移
        (dw, _), _ = cv2.getTextSize(det_txt, FONT, 0.72, 2)
        mid_x = max(205, 14 + dw + 18)
        ids_txt = "   ".join(f"P{p}({'L' if cx < 0.5 else 'R'})"
                             for p, cx, _, _, _, real in
                             sorted(det_real, key=lambda x: x[1]))
        mid = f"ID: {ids_txt or '-'}    switches: {side_switches['L'] + side_switches['R']}"
        cv2.putText(img, mid, (mid_x, y_txt), FONT, 0.60, WHITE, 2, cv2.LINE_AA)
        right = f"t = {t:5.1f} s    offline replay (v8.11, calm)"
        (rw, _), _ = cv2.getTextSize(right, FONT, 0.56, 1)
        cv2.putText(img, right, (out_w - rw - 14, y_txt), FONT, 0.56,
                    (205, 205, 205), 1, cv2.LINE_AA)

        # ---- 每人：骨架 + 标签面板 ----
        for pid, cx, kps, kps_draw, tr, is_carried in det_info:
            # v8.11 calm display：骨架一律绿色（腕红），不再按 inferred 染色；
            # 推断状态只写右上角小角标。
            if CALM:
                content = draw_skeleton_calm(content, kps_draw)
            else:
                content = vis_draw_skeleton(content, kps_draw)
        img[HUD_H:, :] = content

        # ---- 每人：标签面板（画在 img 上，不能放在 content 赋值之前）----
        for pid, cx, kps, kps_draw, tr, is_carried in det_info:
            ext = kp_extent(kps_draw, out_w, content_h, HUD_H)
            text, color = short_render(tr)
            label = f"P{pid}  {text}" + ("  [held]" if is_carried else "")
            (tw, th), bl = cv2.getTextSize(label, FONT, 0.6, 2)
            lh = th + bl + 20
            if ext is not None:
                lx = int(ext[0])
                ly = int(ext[1]) - 8 - lh          # 头顶上方
                if ly < HUD_H + 4:
                    ly = int(ext[3]) + 8          # 放不下 → 脚下
                panel(img, lx, ly, label, color)
            else:
                panel(img, 14, HUD_H + 8, label, color)

        # ---- 右上角小角标：诚实标注本帧推断状态（不染骨架）----
        parts = []
        if flag_geom:
            parts.append("geom-held " + "+".join(f"P{p}" for p in sorted(set(flag_geom))))
        if flag_carry:
            parts.append("carried " + "+".join(f"P{p}" for p in sorted(set(flag_carry))))
        if flag_repair:
            parts.append("repair " + "+".join(f"P{p}" for p in sorted(set(flag_repair))))
        tag_txt = "skeleton: " + (" | ".join(parts) if parts else "measured")
        corner_tag(img, tag_txt)

        vw.write(img)

        if frame_idx % 200 == 0:
            print(f"  [{tag}] frame {frame_idx}  t={t:.1f}s  n={n}  "
                  f"pids={sorted(pids_seen)} switches={side_switches}")

    cap.release()
    for tr in trackers.values():
        tr.flush()

    # ---------------- 片尾 ----------------
    both = stat_hist.get(2, 0)
    single = stat_hist.get(1, 0)
    zero = stat_hist.get(0, 0)
    pct = 100.0 * both / max(stat_frames, 1)
    sw = side_switches["L"] + side_switches["R"]
    out_card = card([
        ("Re-run summary", 1.0, WHITE, 2),
        ("", 0.5, WHITE, 1),
        (f"scored frames: {stat_frames}   (0 – {score_until:.1f} s at {rec_fps:.1f} fps)", 0.70, YELLOW, 2),
        (f"both persons detected: {both} / {stat_frames}  ({pct:.1f}%)", 0.86, GREEN, 2),
        (f"only one detected: {single}  ({100 * single / max(stat_frames, 1):.1f}%)    none: {zero}", 0.72, WHITE, 2),
        (f"distinct person IDs: {len(pids_seen)}      ID switches: {sw}", 0.86, WHITE, 2),
        ("", 0.5, WHITE, 1),
        ("v8.11: wrist hold band 0.30 + guard release-confirm; press-without-overhead -> biceps_curl; tracked-person 24-frame carry (held display)", 0.58, GRAY, 1),
        ("ghost filter v8.9: a person is kept unless < 5 in-frame keypoints have conf >= 0.30", 0.60, GRAY, 1),
        ("calm display: skeleton stays green; corner tag shows repair / geom-held / carried (display only, verdicts unchanged)", 0.60, GRAY, 1),
    ], out_w, out_h)
    for _ in range(max(1, int(round(args.card * 1.5 * fps)))):
        vw.write(out_card)

    vw.release()
    print(f"\n[done] {out}")
    print(f"  frames={stat_frames} both={both} ({pct:.1f}%) single={single} "
          f"zero={zero} ids={sorted(pids_seen)} switches={sw}")


if __name__ == "__main__":
    main()
