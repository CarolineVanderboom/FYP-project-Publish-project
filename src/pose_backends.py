# -*- coding: utf-8 -*-
"""
pose_backends.py —— 姿态提取模型统一接口层（选型实验的核心零件）

== 这个文件解决什么问题 ==
导师 Asad 的要求：亲手试几个 pose 模型，对比它们的短版，用数据选型。
要对比，就必须让所有模型"说同一种话"——本文件就是那本共同语言手册。

== 接口合同（所有 backend 必须遵守） ==
每个 backend 实现一个类，提供同一个方法：

    process_frame(frame_bgr) -> list[dict]

输入：一帧 BGR 图像（OpenCV 读出来的原始格式）
输出：一个列表，画面里有几个人就有几个 dict，每个 dict 长这样：

    {
        "person_id": 7,                      # 这个人的跟踪编号（跨帧稳定）
        "keypoints": [                       # 关键点列表，长度 = 该模型的点数
            {"name": "nose",   "x": 0.51, "y": 0.20, "conf": 0.99},
            {"name": "left_shoulder", "x": ..., "y": ..., "conf": ...},
            ...
        ]
    }

三条硬规则：
1. 坐标一律归一化到 0~1（除以画面宽/高）——和导师 inference.py 里
   keypoints.xyn 同款。为什么：让模型不受"人在画面哪个位置/多大"影响。
2. 每个点必须带 conf（置信度）。YOLO 用 kpt conf，MediaPipe 用 visibility。
   这是导师代码没取、而我们毕设研究问题必需的字段。
3. person_id 必须由 backend 自己负责提供（跨帧稳定）。
   YOLO 自带跟踪器；MediaPipe 没有跟踪器，我们补了一个极简版（见下）。

== 为什么这样设计（learn not copy 的部分） ==
导师的 inference.py 把"YOLO 取点、拍扁、写记事本"全部糊在一个主循环里，
换模型 = 重写整个循环。我们把"取点"抽成独立一层后：
换模型 = 换一个 backend 类，主循环一行不改。这叫适配器模式。
"""

import time

import cv2
import numpy as np

# ============================================================
# 第一部分：关键点名称表（跨模型对比的"翻译词典"）
# ============================================================
# YOLO11-pose 用 COCO 17 点，MediaPipe 用 33 点，两家的编号不一样：
#   COCO:   5/6=左右肩, 7/8=左右肘, 9/10=左右腕 ...
#   MediaPipe: 11/12=左右肩, 13/14=左右肘, 15/16=左右腕 ...
# 对比时不能按编号对，要按"名字"对。下面两张表就是各家的"编号->名字"。

COCO_KPT_NAMES = [           # YOLO11-pose 的 17 个点（按模型输出顺序）
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

MP_KPT_NAMES = [             # MediaPipe 的 33 个点（只列我们有用的，其余标序号）
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

# 两家共有的 13 个点（做公平对比时只用这些——两边都有才有得比）
SHARED_KPTS = [
    "nose",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]


# ============================================================
# 第二部分：给 MediaPipe 补的极简跟踪器（约 50 行）
# ============================================================
# 背景：MediaPipe 每帧只给你"一堆人"，不告诉你"谁是谁"（没有 ID）。
# 导师 inference.py 里 object_{index} 假 ID 的缺陷我们已经分析过：
# 检测顺序一变，记事本就串人。这里用最朴素的思路做真跟踪：
#
#   每个人的关键点能算出一个"质心"（所有点的平均位置）。
#   新一帧来的人，离上一帧哪个旧质心最近，就认为是同一个人。
#
# 两个人长时间交叉遮挡时会跟丢——这是已知短版，写进对比报告即可。
# 以后要更稳可以换 supervision 库的 ByteTrack（接口一样：喂框，出 ID）。

class SimpleCentroidTracker:
    def __init__(self, max_age=15, dist_thresh=0.4):
        # max_age: 一个人连续多少帧没被匹配上，才判定他"真的走了"
        # dist_thresh: 质心距离超过这个值（归一化坐标），就不认为是同一个人
        #   实测 0.25 太紧：单人视频帧间质心跳变就超了，13 个碎片 ID；
        #   放宽到 0.4 后单人基本稳定为 1 个 ID（多人交叉时仍可能跟丢）
        self.next_id = 0
        self.tracks = {}          # {id: {"centroid": (cx, cy), "missed": 帧数}}
        self.max_age = max_age
        self.dist_thresh = dist_thresh

    def update(self, new_centroids):
        """输入这一帧每个人的质心列表，输出与之一一对应的 ID 列表。"""
        new_centroids = list(new_centroids)
        assigned_ids = [None] * len(new_centroids)

        # 第 1 步：贪心匹配——每次挑"全局最近"的一对人配对
        pairs = []  # [(距离, 新人下标, 旧ID), ...]
        for i, (cx, cy) in enumerate(new_centroids):
            for tid, tr in self.tracks.items():
                d = np.hypot(cx - tr["centroid"][0], cy - tr["centroid"][1])
                if d < self.dist_thresh:
                    pairs.append((d, i, tid))
        pairs.sort()              # 距离最近的排最前，先配

        used_new, used_old = set(), set()
        for d, i, tid in pairs:
            if i not in used_new and tid not in used_old:
                assigned_ids[i] = tid
                self.tracks[tid]["centroid"] = new_centroids[i]   # 更新质心位置
                self.tracks[tid]["missed"] = 0                    # 连续丢失计数清零
                used_new.add(i)
                used_old.add(tid)

        # 第 2 步：没配上的人 = 新面孔，发新 ID
        for i in range(len(new_centroids)):
            if assigned_ids[i] is None:
                assigned_ids[i] = self.next_id
                self.tracks[self.next_id] = {
                    "centroid": new_centroids[i], "missed": 0}
                self.next_id += 1

        # 第 3 步：这一帧没出现的老 ID，累计丢失次数；超龄的删号
        for tid in list(self.tracks.keys()):
            if tid not in used_old:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_age:
                    del self.tracks[tid]

        return assigned_ids


# ============================================================
# 第三部分：接口基类（合同声明）
# ============================================================

class PoseBackend:
    """所有姿态模型的适配器都继承这个类。子类只需实现 process_frame。"""
    name = "base"                # 模型名，会写进输出 CSV 的 model 列
    kpt_names = []               # 该模型的关键点名字表

    def process_frame(self, frame_bgr):
        raise NotImplementedError("每个 backend 必须自己实现 process_frame")


# ============================================================
# 第四部分：MediaPipe backend
# ============================================================

class MediaPipeBackend(PoseBackend):
    name = "mediapipe"
    kpt_names = MP_KPT_NAMES

    def __init__(self, model_path="pose_landmarker.task", num_poses=3):
        import mediapipe as mp                   # 在这里才 import，别的 backend 不需要它
        self._mp = mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        base = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,   # VIDEO 模式会利用上一帧结果做平滑
            num_poses=num_poses,                     # 一帧最多检测几个人
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.tracker = SimpleCentroidTracker()       # 补上 MediaPipe 缺的跟踪器

    def process_frame(self, frame_bgr):
        mp = self._mp
        # MediaPipe 要 RGB，OpenCV 读出来是 BGR——通道顺序换一下
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO 模式要求单调递增的时间戳（毫秒），用帧数当时钟最稳
        ts = int(time.time() * 1000)
        result = self.landmarker.detect_for_video(mp_image, ts)

        people = []
        for landmarks in result.pose_landmarks:      # 每个人一套 33 个点
            kps = [{
                "name": self.kpt_names[i],
                "x": lm.x,                           # 已是归一化坐标（0~1）
                "y": lm.y,
                "conf": lm.visibility,               # 合同第 2 条：每点带置信度
            } for i, lm in enumerate(landmarks)]
            people.append(kps)

        # 用关键点质心做跨帧身份匹配（合同第 3 条）
        centroids = []
        for kps in people:
            xs = [k["x"] for k in kps]
            ys = [k["y"] for k in kps]
            centroids.append((float(np.mean(xs)), float(np.mean(ys))))
        ids = self.tracker.update(centroids)

        return [
            {"person_id": pid, "keypoints": kps}
            for pid, kps in zip(ids, people)
        ]


# ============================================================
# 第五部分：YOLO11-pose backend（导师 repo 同款模型）
# ============================================================

class YoloPoseBackend(PoseBackend):
    name = "yolo11s-pose"
    kpt_names = COCO_KPT_NAMES

    def __init__(self, model_path="yolo11s-pose.pt", conf_thresh=0.4):
        from ultralytics import YOLO
        self.model = YOLO(model_path)     # 首次运行会自动下载权重
        self.conf_thresh = conf_thresh

    def process_frame(self, frame_bgr):
        # model.track 而不是 model()：带跟踪，返回真 ID（labeling.py 第 67 行同款）
        # persist=True：记住上一帧的跟踪状态，ID 跨帧稳定
        results = self.model.track(
            frame_bgr, persist=True, verbose=False, conf=self.conf_thresh)

        people = []
        r = results[0]                     # 画面只有一路输入，取第 1 个结果
        if r.keypoints is None or r.boxes is None:
            return people

        # 导师代码取了 xyn（归一化坐标），但没取 conf——我们补上（合同第 2 条）
        kps_xyn = r.keypoints.xyn          # (人数, 17, 2) 归一化坐标
        kps_conf = r.keypoints.conf        # (人数, 17) 每点置信度
        box_ids = r.boxes.id               # 跟踪 ID；这一帧没有可信的人时是 None

        for i in range(len(kps_xyn)):
            pid = int(box_ids[i]) if box_ids is not None else i
            kps = [{
                "name": self.kpt_names[j],
                "x": float(kps_xyn[i][j][0]),
                "y": float(kps_xyn[i][j][1]),
                "conf": float(kps_conf[i][j]) if kps_conf is not None else 1.0,
            } for j in range(len(kps_xyn[i]))]
            people.append({"person_id": pid, "keypoints": kps})

        return people


# ============================================================
# 第六部分：RTMPose backend（第三个对比模型，rtmlib 封装）
# ============================================================
# RTMPose 是 MMPose 团队的实时姿态模型，精度/速度平衡很好。
# 通过 rtmlib 这个轻量封装使用：pip install rtmlib onnxruntime 即可，
# 不需要 mmcv/mmpose 那一大套编译依赖，也不需要 TensorFlow。

class RTMPoseBackend(PoseBackend):
    name = "rtmpose"
    kpt_names = COCO_KPT_NAMES       # RTMPose 也用 COCO 17 点，和 YOLO 同标准

    def __init__(self, mode="lightweight", device="cpu", mean_score_thr=0.3):
        # mode: lightweight / balanced / performance（模型大小与精度权衡）
        from rtmlib import Body
        self.body = Body(mode=mode, backend="onnxruntime", device=device)
        self.tracker = SimpleCentroidTracker()   # 同样需要自己补跟踪器
        # ★ 空场景幻觉门控（2026-11-17 的实验教训）：
        # rtmlib 的检测器在"画面里根本没有人"的帧上也永远返回 top-1 框，
        # 姿态模型再对这个框硬猜 17 个点（实测特征：所有点 conf 清一色 ~0.2）。
        # 表现就是"100% 检出率"的假象——停车场空帧上画出一副横跨全场的骨架。
        # 解法：人的平均关键点分数低于阈值就判"这帧没人"。
        # 0.3 的依据：真检出（Shoplifting001 真人帧）均值 ~0.3-0.45，
        # 幻觉帧稳定 ~0.20-0.23，0.3 正好切在中间。调参时改这个数。
        self.mean_score_thr = mean_score_thr

    def process_frame(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        # rtmlib 返回：关键点像素坐标 (N,17,2) + 每点分数 (N,17)
        kps, scores = self.body(frame_bgr)

        people, centroids = [], []
        for i in range(len(kps)):
            pts = []
            for j in range(len(kps[i])):
                pts.append({
                    "name": self.kpt_names[j],
                    "x": float(kps[i][j][0]) / w,    # 合同第 1 条：归一化
                    "y": float(kps[i][j][1]) / h,
                    "conf": float(scores[i][j]),     # 合同第 2 条：带置信度
                })
            # 门控：平均分太低 = 检测器在瞎猜，这个"人"不存在
            mean_score = float(np.mean([p["conf"] for p in pts]))
            if mean_score < self.mean_score_thr:
                continue
            people.append(pts)
            centroids.append((float(np.mean([p["x"] for p in pts])),
                              float(np.mean([p["y"] for p in pts]))))

        ids = self.tracker.update(centroids)
        return [{"person_id": pid, "keypoints": pts}
                for pid, pts in zip(ids, people)]


# ============================================================
# 第七部分：MoveNet backend（第四个对比模型，走 ONNX）
# ============================================================
# 为什么不用官方 TFLite 版？
#   MoveNet 官方只发 TFLite / TF Hub，而你的环境是 Python 3.14，
#   TensorFlow 装不上（TF 的 wheel 追不上新版 Python）。
#   好消息：onnxruntime 已经装好了，拿一个 ONNX 导出版本就能跑，
#   速度和 TFLite 基本一致，还不用装 TF 那一大堆。
#
# MoveNet 和前三家的三个重要差别（对比时必须在报告里说明）：
#   1. **单人模型**：singlepose 版每帧最多输出 1 个人，画面里有两个人时
#      它只会给"最像主角"的那一个 → 没有多目标能力，所以 person_id 恒为 0，
#      也不需要跟踪器。（multipose 版能出多人，但要先跑检测再逐个裁，另说。）
#   2. **输出顺序是 [y, x]**，不是 [x, y]——这是 MoveNet 最经典的踩坑点。
#   3. **很多 ONNX 导出不带每点分数**（官方 TFLite 版有 score）。
#      带分数就用，不带就填 1.0 并在报告里标注"该列不可比"。

class MoveNetBackend(PoseBackend):
    name = "movenet"
    kpt_names = COCO_KPT_NAMES       # MoveNet 也是 COCO 17 点

    def __init__(self, model_path="models/movenet_lightning.onnx",
                 order="yx", normalized=None, input_scale="0-1"):
        """
        参数说明：
          model_path   ONNX 文件路径（见 benchmark/MOVENET_SETUP.md 怎么下载）
          order        输出坐标顺序："yx"=MoveNet 原生顺序（默认），"xy"=某些导出会转过来
          normalized   None=自动判断；True=输出已是 0~1；False=输出是像素坐标
          input_scale  输入缩放方式："0-1"=像素/255（默认），"0-255"=原始像素值
                        （不同 ONNX 导出不一致，跑错了不会报错，只会输出垃圾坐标，
                          所以下面加了个首次运行体检，别怕）
        """
        import onnxruntime as ort
        self.ort = ort
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])
        self.order = order
        self.normalized = normalized
        self.input_scale = input_scale
        self._checked = False        # 首次运行体检只做一次

        # 从模型里读出输入尺寸（lightning 是 192，thunder 是 256），不写死
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_h, self.input_w = int(inp.shape[1]), int(inp.shape[2])

        # 把真实形状打出来——你第一次跑的时候对着这里确认三件事：
        #   输入是不是 (1, H, W, 3)、输出是不是 (1, 1, 17, 2) 或 (1, 17, 3)
        print(f"[movenet] 输入: {inp.name} {inp.shape}")
        for o in self.session.get_outputs():
            print(f"[movenet] 输出: {o.name} {o.shape}")

    # ---------- 预处理：画面 → 192×192 的输入张量 ----------
    def _preprocess(self, frame_bgr):
        """
        官方 MoveNet 的假设是"人已经基本填满画面"。
        整帧直接缩放会让远处的人变得极小、关键点全糊。
        这里用 letterbox（等比缩放 + 补黑边，你学过的那个）：
        既不变形也不裁掉人，也和其他三家 backend 的口径一致。
        """
        h, w = frame_bgr.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(frame_bgr, (nw, nh))
        canvas = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
        dx, dy = (self.input_w - nw) // 2, (self.input_h - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized

        # BGR → RGB，按 input_scale 归一化，加 batch 维 → (1, H, W, 3)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        if self.input_scale == "0-1":
            rgb = rgb / 255.0
        tensor = rgb[None, ...]
        # 记下缩放和偏移，后处理要把坐标换算回原帧
        meta = {"scale": scale, "dx": dx, "dy": dy, "w": w, "h": h}
        return tensor, meta

    # ---------- 后处理：模型输出 → 原帧归一化坐标 ----------
    def _postprocess(self, outputs, meta):
        raw = outputs[0]                       # 第一个输出是关键点
        arr = np.array(raw).reshape(-1, raw.shape[-1] if len(raw.shape) > 1 else 2)

        # 情况 A：输出 3 列 = [y, x, score]（部分是这种，自带分数）
        # 情况 B：输出 2 列 = [y, x]
        if arr.shape[1] >= 3:
            coords = arr[:, :2]
            scores = arr[:, 2]
        else:
            coords = arr[:, :2]
            scores = np.ones(len(arr), dtype=np.float32)   # 该导出不带分数

        # 判断单位：大于 2 说明是像素坐标（0~192），不是 0~1
        norm = self.normalized
        if norm is None:
            norm = float(np.nanmax(coords)) <= 2.0
        if not norm:
            coords = coords / np.array([self.input_h, self.input_w])

        # MoveNet 原生是 [y, x]，把列顺序摆成 [x, y]
        if self.order == "yx":
            xs, ys = coords[:, 1], coords[:, 0]
        else:
            xs, ys = coords[:, 0], coords[:, 1]

        # 反 letterbox：把"画布里的坐标"还原成"原帧里的归一化坐标"
        #   画布坐标 * 画布边长 = 画布像素；减掉黑边偏移；再除以缩放比例 → 原图像素
        x_pix = (xs * self.input_w - meta["dx"]) / meta["scale"]
        y_pix = (ys * self.input_h - meta["dy"]) / meta["scale"]
        x_norm = x_pix / meta["w"]
        y_norm = y_pix / meta["h"]

        return [
            {"name": self.kpt_names[i] if i < len(self.kpt_names) else f"kp{i}",
             "x": float(x_norm[i]), "y": float(y_norm[i]),
             "conf": float(scores[i])}
            for i in range(min(len(x_norm), len(self.kpt_names)))
        ]

    def process_frame(self, frame_bgr):
        tensor, meta = self._preprocess(frame_bgr)
        outputs = self.session.run(None, {self.input_name: tensor})
        kps = self._postprocess(outputs, meta)

        # ---- 首次运行体检 ----
        # 输入尺度（0-1 还是 0-255）如果选错，模型不会报错，
        # 只会输出一堆乱七八糟的坐标。这里用"平均分 + 坐标是否离谱"兜底：
        # 一旦命中，提示你换 --movenet-scale 再跑，别对着垃圾数据做分析。
        if not self._checked:
            self._checked = True
            mean_conf = float(np.mean([k["conf"] for k in kps]))
            xs = [k["x"] for k in kps]
            ys = [k["y"] for k in kps]
            out_of_frame = (min(xs) < -0.2 or max(xs) > 1.2
                            or min(ys) < -0.2 or max(ys) > 1.2)
            if mean_conf < 0.1 or out_of_frame:
                alt = "0-255" if self.input_scale == "0-1" else "0-1"
                print(f"[movenet][警告] 首帧体检异常（平均分 {mean_conf:.3f}，"
                      f"坐标范围 x[{min(xs):.2f},{max(xs):.2f}] "
                      f"y[{min(ys):.2f},{max(ys):.2f}]）。\n"
                      f"  很可能输入尺度选错了，试试加参数 "
                      f"--movenet-scale {alt} 重跑。")

        # 单人模型的"有没有人"判断：平均分太低说明这一帧没有像样的人。
        # （不带分数的导出会跳过这项检查——这是它的短版，报告里要写。）
        has_score = outputs[0].shape[-1] >= 3
        if has_score and float(np.mean([k["conf"] for k in kps])) < 0.2:
            return []

        # singlepose 模型没有跟踪器，person_id 恒为 0
        return [{"person_id": 0, "keypoints": kps}]


# ============================================================
# 第八部分：backend 工厂——以后加模型在这里登记一行
# ============================================================

def make_backend(name, **kwargs):
    """按名字拿 backend。加新模型：写个类，然后在这里加一行。"""
    if name == "mediapipe":
        return MediaPipeBackend(**kwargs)
    if name == "yolo":
        return YoloPoseBackend(**kwargs)
    if name == "rtmpose":
        return RTMPoseBackend(**kwargs)
    if name == "movenet":
        return MoveNetBackend(**kwargs)
    raise ValueError(
        f"不认识的 backend: {name}（可选: mediapipe / yolo / rtmpose / movenet）")
