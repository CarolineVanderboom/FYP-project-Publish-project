# -*- coding: utf-8 -*-
"""
features.py —— 动作识别的特征提取（本 demo 的核心）

== 为什么这个文件是整个 demo 的关键 ==
导师现场做动作时，身高、离摄像头距离、站位都和你拍训练数据时不一样。
如果直接把关键点的绝对像素坐标喂给模型，换个人/换个距离就认不出。

解法：用"相对特征"——每个坐标都除以躯干长度、减去髋中心。
这样不管人高人矮、站远站近，算出来的数字都差不多（这叫尺度/平移不变）。

对"双手平举"这个动作，最有用的特征就是：
  手腕高度 - 肩膀高度，再除以躯干长度
  - 站立时：手腕远低于肩膀 → 比值是个大的正数
  - 平举时：手腕和肩膀几乎一样高 → 比值接近 0

== 关键点索引（YOLO11-pose 的 COCO 17 点，和 pose_backends.py 一致）==
"""
import numpy as np

# COCO 17 点的固定顺序
KPT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
IDX = {name: i for i, name in enumerate(KPT_NAMES)}

# 骨架连线（画骨架用）：(起点, 终点) 的索引对
SKELETON = [
    # 手臂: 肩-肘-腕。2026-12-10 修复：右前臂 (8,10) 一直漏画——左臂
    # 5→7→9 完整、右臂只到肘 6→8，导致所有人的右侧小臂连不到手
    # （用户报的"右手腕骨骼点缺失"其实是绘制表漏一条边，YOLO 检测
    # 本身正常：实测右腕 conf 中位 0.98、缺失率 0%）。
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),          # 躯干: 肩-髋
    (11, 13), (13, 15), (12, 14), (14, 16),  # 腿
    (0, 1), (0, 2), (1, 3), (2, 4),      # 头
]


def kps_to_array(keypoints):
    """把 [{"name","x","y","conf"}, ...] 转成按 COCO 顺序排列的 (17,3) 数组。"""
    arr = np.zeros((17, 3), dtype=np.float32)
    for k in keypoints:
        i = IDX.get(k["name"])
        if i is not None:
            arr[i] = [k["x"], k["y"], k.get("conf", 1.0)]
    return arr


def compute_features(keypoints, min_conf=0.25):
    """
    输入一个人的关键点列表，输出一个固定长度的特征向量（numpy array）。

    核心三步：
    1. 找躯干尺寸做"尺子"：用两肩距离 shoulder_w（归一化坐标下的宽度）
    2. 平移：所有点减去髋中心 (hip_center)
    3. 缩放：所有点除以肩宽 shoulder_w
    → 得到身高/距离/站位都不敏感的相对坐标
    再加两个直接的角度特征：左右手"手腕相对肩膀的高度差 / 肩宽"
    """
    a = kps_to_array(keypoints)  # (17,3): x, y, conf

    ls, rs = a[IDX["left_shoulder"]], a[IDX["right_shoulder"]]
    lh, rh = a[IDX["left_hip"]], a[IDX["right_hip"]]

    # 肩是整个特征的地基（中心点+尺子都靠它），肩不可信这帧就作废
    if ls[2] < 0.3 or rs[2] < 0.3:
        return None

    # 中心点只用两肩中点（不用髋）：实测时人可能只露上半身，
    # 肩可见是最低门槛——这样"全身训练、半身实测"也能工作。
    # 尺子 = 肩宽（肩可见时恒定，比躯干长度更鲁棒）
    shoulder_w = float(np.hypot(rs[0] - ls[0], rs[1] - ls[1]))
    if shoulder_w < 1e-4:
        return None  # 骨架没检测到，跳过这帧

    cx = float((ls[0] + rs[0]) / 2)
    cy = float((ls[1] + rs[1]) / 2)

    # ---- 尺子（v8.5 侧身稳健化）----
    # 旧版：scale = 肩宽。侧身（绕竖轴转）时双肩投影重叠 → 肩宽趋零
    # → 特征量纲爆炸（12/7 导师段：腿 y 特征 2.2→21.5 段内漂移，
    # 训练站立分布 ~13）。躯干（肩中-髋中，竖直量）侧身时长度基本
    # 保留 → 兜底：scale = max(肩宽, 0.3 × 躯干长)。
    # 0.3 的标定（训练 300 样本统计）：躯干/肩宽比中位 2.92、P0 1.83
    # → 正面帧 0.3×躯干 ≈ 0.88×肩宽 < 肩宽（max 恒取肩宽，正面特征
    # 语义不变）；侧面较深帧（ratio > 3.3，约两成训练帧）切换兜底
    # → 量纲从 3~25 倍压回 ~1.1 倍，段内漂移收敛。**特征有变化 →
    # 模型必须重训（v8.5）**。髋 conf < 0.3（半身/髋瞎）时无兜底，
    # 维持旧版行为（半身时肩宽一般不崩，正对镜头）。
    scale = shoulder_w
    if lh[2] >= 0.3 and rh[2] >= 0.3:
        hcx = float((lh[0] + rh[0]) / 2)
        hcy = float((lh[1] + rh[1]) / 2)
        torso_len = float(np.hypot(hcx - cx, hcy - cy))
        scale = max(shoulder_w, 0.3 * torso_len)

    feats = []

    # --- 第 1 部分：归一化后的 17 个关键点坐标 (x, y) = 34 维 ---
    for i in range(17):
        x, y, c = a[i]
        if c < min_conf:
            # 置信度太低的点，坐标不可信，补 0（居中）
            feats.extend([0.0, 0.0])
        else:
            feats.append((x - cx) / scale)
            feats.append((y - cy) / scale)

    # --- 第 2 部分：动作特异特征（平举 vs 站立 的关键判别量）---
    # 手腕相对肩膀的高度差 / 肩宽。注意图像坐标 y 向下，所以：
    #   站立：手腕 y > 肩膀 y → 差值为正（手在下面）
    #   平举：手腕 y ≈ 肩膀 y → 差值接近 0（手抬平了）
    for side in ["left", "right"]:
        sh = a[IDX[f"{side}_shoulder"]]
        wr = a[IDX[f"{side}_wrist"]]
        rel_h = (wr[1] - sh[1]) / scale
        feats.append(rel_h)

    return np.array(feats, dtype=np.float32)


FEATURE_DIM = 17 * 2 + 2  # 36 维


def feature_names():
    names = []
    for n in KPT_NAMES:
        names += [f"{n}_x", f"{n}_y"]
    names += ["left_wrist_rel_height", "right_wrist_rel_height"]
    return names
