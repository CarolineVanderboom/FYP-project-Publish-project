# -*- coding: utf-8 -*-
"""
vis.py —— 把骨架画到画面上

导师反馈原话：光看 CSV 判断不了姿态好不好，要亲眼看到点落在手上。
这个文件就是把 YOLO 检测到的关键点画回画面——回应他这个批评。

2026-12-10 修复两件事：
1. 右前臂断线：features.SKELETON 里漏了 (8,10) 这条边——左臂 5→7→9
   完整，右臂只画到肘 6→8，所有人右侧小臂都连不到手。真因在连线表，
   不在 YOLO（实测右腕 conf 中位 0.98、缺失率 0%）。
2. 真漏检时（换人/更远/侧身遮挡）也要连得上：推理端 hold 补全的点
   现在也参与绘制，但用【橙色空心圈 + 橙细线】明确标成"推断值"，
   不伪装成真实检测（诚实性：绿=实测，橙=补全）。
"""
import cv2
import numpy as np
from features import SKELETON, kps_to_array, IDX

CONF_DRAW = 0.25        # 低于它不画（与特征端置零线一致）
INFERRED_COLOR = (0, 165, 255)   # 橙色 = hold 补全出来的推断点


def draw_skeleton(frame_bgr, keypoints, color=(0, 255, 0)):
    """在一帧上画骨架。keypoints 是该人的关键点列表。返回画好的帧。

    带 "inferred": True 的点是 hold 补全值 —— 照样画，但换成橙色
    空心圈 + 细线，让看的人一眼分清"实测"和"推断"。
    """
    out = frame_bgr.copy()
    a = kps_to_array(keypoints)  # (17,3)

    inferred = np.zeros(17, dtype=bool)
    for k in keypoints:
        i = IDX.get(k.get("name"))
        if i is not None and k.get("inferred"):
            inferred[i] = True

    # 画连线（骨骼）
    for i, j in SKELETON:
        if a[i, 2] < CONF_DRAW or a[j, 2] < CONF_DRAW:
            continue
        p1 = (int(a[i, 0] * out.shape[1]), int(a[i, 1] * out.shape[0]))
        p2 = (int(a[j, 0] * out.shape[1]), int(a[j, 1] * out.shape[0]))
        if inferred[i] or inferred[j]:
            cv2.line(out, p1, p2, INFERRED_COLOR, 1, cv2.LINE_AA)
        else:
            cv2.line(out, p1, p2, color, 2, cv2.LINE_AA)

    # 画关键点
    for i in range(17):
        x, y, c = a[i]
        if c < CONF_DRAW:
            continue
        pt = (int(x * out.shape[1]), int(y * out.shape[0]))
        if inferred[i]:
            cv2.circle(out, pt, 4, INFERRED_COLOR, 1, cv2.LINE_AA)   # 空心
            continue
        # 手腕用红色高亮——这是判断平举的关键点
        col = (0, 0, 255) if i in (9, 10) else color
        cv2.circle(out, pt, 4, col, -1, cv2.LINE_AA)

    return out


def put_label(frame_bgr, text):
    """在画面上方盖一个半透明标签条，显示识别结果。"""
    out = frame_bgr.copy()
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (out.shape[1], 48), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)
    cv2.putText(out, text, (20, 34), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 255, 255), 2, cv2.LINE_AA)
    return out
