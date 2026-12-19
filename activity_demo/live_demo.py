# -*- coding: utf-8 -*-
"""
live_demo.py —— 实时多动作识别（给导师现场演示，多人版）

== 做什么 ==
摄像头 → YOLO 提骨架 + 跟踪（每人一个跨帧稳定的 person_id）→
每人一套独立的事件驱动状态机：静止时不跑模型；检测到"开始动"
就收集，"停稳"后把这一段完整动作裁头尾 + 重采样 24 帧 → 模型
判一次 → 每人头顶显示动作名 + 置信度。

== 运行 ==
.venv/bin/python activity_demo/live_demo.py               # RF+LSTM 融合（默认，最稳）
.venv/bin/python activity_demo/live_demo.py --model rf     # 单 RF（保底）
.venv/bin/python activity_demo/live_demo.py --model lstm   # 单 LSTM（导师要的时序模型）
.venv/bin/python activity_demo/live_demo.py --model missing # A2.6：A2.4 融合 + 画质门控路由 + 双警示
.venv/bin/python activity_demo/live_demo.py --model missing --no-gate  # 退回 A2.4（无门控/警示）
.venv/bin/python activity_demo/live_demo.py --debug        # 终判段落盘 npz（分析误判用）

== 多人设计（2026-12-03 导师钦定的下一个任务）==
- backend 层早就用 model.track(persist=True) 返回真 ID（不是检测序号），
  这次只把主循环从"取 people[0]"改成按 ID 实例化 PersonTracker。
- 每人独立一套状态机（段收集/CALM 判定/合并救援/门控），互不干扰：
  甲在深蹲、乙在做弯举，各判各的。
- 5 人上限（导师建议：LSTM 场景人数太多没必要）：按平均关键点置信度
  取前 5。YOLO 每帧仍只推理一次（所有人一起出），多人成本主要是
  预测次数 × 人数，单次 <10ms，扛得住。
- 某人短暂消失（被遮挡）不清他的状态，连续 ~1.5s 不出现才销号；
  画面完全没人时全部重置（与单人版同语义）。

== 三个设计点（被问"这有什么讲究"就答这三条）==
1. 事件驱动（与训练同构）：训练样本 = "裁掉头尾静止的一次完整动作"，
   实时也只把这种形状的输入喂给模型。滑动窗口喂"任意 1.6 秒片段"
   会让模型看到它没见过的输入（静止段/半截动作/走路）→ 乱判。
   动作中间停顿被误切开的段，0.9s 内接上重判（MERGE_GAP 救援，
   仅当停顿时人还停在动作姿态；已站回收势=换新动作，不缝合）。
2. 流式 + 终判两级延迟：动作开始 ~0.6s 后即出中间结果并持续刷新
   （STREAM_EVERY），停稳 ~0.7s 后锁定最终判定。
   导师要求"延迟 ≤1~2 秒"，从动作开始到首次反馈 <1 秒，合规。
3. confidence-aware 分级门控（毕设核心思想的现场版）：
   - 腕点（硬）：手看不见且无可 hold 的历史 → 拒绝预测。所有动作都靠腕，
     且 YOLO 对被裁的腕会硬猜位置，特征直接失真。间歇性丢帧由补全兜住。
   - 踝点（软）：腿出画只提示不拦截——上肢动作（平举/弯举/肩推）训练时
     做过"腿部置零"增强，照常识别；深蹲/开合跳走"hold 补全 + 训练侧
     腿缺失增强"（任务1，见 FILL_CONF 注释），腿出画时用剩余信号照判。
   - 概率 < 0.45 显示 uncertain，不硬猜：模型只认识 6 个动作，
     遇到走路这类"未知动作"时最多判 uncertain。
"""
import argparse
import json
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.pose_backends import make_backend   # noqa: E402
from features import compute_features        # noqa: E402
from vis import draw_skeleton                # noqa: E402
from actions import (NAMES, COLORS, NO_HIP_ACTIONS,   # noqa: E402
                     NAME2IDX, mask_lower)

MODEL_PATH = os.path.join(HERE, "models", "rf_model.joblib")
LSTM_PATH = os.path.join(HERE, "models", "lstm_model.pt")
CLASSES_PATH = os.path.join(HERE, "models", "classes.json")
YOLO_PATH = os.path.join(ROOT, "yolo11s-pose.pt")

FRAME_SKIP = 2         # 和训练一致（有效 ≈15fps）
CONF_MIN = 0.45        # top-1 概率低于它 → 显示 uncertain，不硬猜
HARD_CONF_MIN = 0.55   # 腿出画时的收紧门槛：输入分布偏移更大（膝/踝特征
                       # 被置零）。用裁剪实验标定：上肢动作腿出画时置信
                       # 0.55~0.95（放行），腿部动作的瞎猜 0.34~0.51（拦截）
WRIST_CONF_THR = 0.30  # 腕点门控（硬）：手看不见 → 拒绝预测。所有动作都靠腕，
                       # 且腕点被裁时 YOLO 会硬猜位置，特征直接失真
ANKLE_CONF_THR = 0.30  # 踝点（软）：腿出画只提示不拦截——模型已做"腿部置零"
                       # 增强（见 train.py），上肢类照常识别；深蹲/开合跳这类
                       # 腿部动作会自然落到 uncertain，不硬猜
WRIST_EDGE_MARGIN = 0.06   # 腕点贴近画面上缘的判定线：举过头顶时腕出画，
                           # YOLO 把它钉在边缘且 conf 虚高（门控失明），
                           # "举过头顶"信号被压扁 → 肩推/平举误判。此时唯一
                           # 正确的处理是提醒用户留头顶空间（训练侧已加
                           # clip_overhead 增强，双保险）。纯提示不拦截。
MAX_PERSONS = 5        # 导师钦定上限：5 人（LSTM 场景没必要更多）

# ---- 主动补全（2026-12-03 导师任务1：关键点缺失时照常识别）----
# 推理端 hold 补全：某点 conf 掉到 FILL_CONF 以下时，用该人最近一次
# 高置信位置顶上（坐标 hold，conf 提到刚过特征端 0.25 门槛）。
# 为什么 hold 不是瞎编：踝在深蹲里本来就几乎不动（踩在地上），hold 住
# ≈ 真实；蹲深信号在髋——半身入镜时髋最后消失、常仍可见——真实髋 +
# hold 的腿 = "髋逼近膝踝"的蹲几何仍在。膝被遮时保持最后可见位姿。
# 诚实性：门控/[legs off] 提示用原始 conf；补全只改喂给模型的坐标。
# 超龄或从未见过 → 不补（宁可置零让门控拒判，不拿陈旧位置硬猜）。
# 训练侧配了同构增强（actions.hold_legs / mask_legs 给 squat/jj）。
FILL_BELOW = 0.25      # 触发线 = compute_features 的置零线：只补"本来会
                       # 被置零"的点。0.25~0.30 之间的低置信坐标是真实
                       # 半可见数据（如开合跳张开的膝），放行不替换——
                       # 第一版触发线 0.30 会把真膝信号换成陈旧 hold 值
FILL_CONF = 0.31       # 补全值的 conf：要同时过特征 0.25 门槛和腕硬门控
                       # 0.30（间歇丢腕时补全兜底，不清段）
HOLD_MAX_AGE = 24      # hold 上限（原始帧）：live 30fps≈0.8s / replay 12.4fps≈1.9s
                       # 2026-12-15：150(≈5s) 太长——陈旧十几秒的点会把骨架拉飞
KPT_FILL = os.environ.get("KPT_FILL", "1") != "0"   # A/B 开关（离线实验用）
# ---- 受限 hold（v8.7，2026-12-15 人工审计后加固）----
# 12/15 审核 1941 录屏发现两类由 hold 造成的错误：
#   ① 肩点被 hold 在旧位置、肘/腕是新位置 → 骨架跨屏"蜘蛛"（117-119s / 126-128s）；
#   ② 腿缺失时被 hold 成站立姿态 + 髋仍是实测 → 模型判 squat 0.79（15.5s / 41s）。
# 约束：只补四肢关节（肘/腕/膝/踝），肩/髋/头是锚点永不补；保质期缩到 24 帧；
# 补出来的点须落在【当前身体尺子】的半径内（下表的倍数是训练集 300 样本
# 实测的"点到双肩中点距离 / 尺子"的 P99.5×1.15，尺子与 features 一致
# = max(肩宽, 0.3×躯干长)），且当前双肩必须实测。
HOLD_RADIUS = {"elbow": 2.4, "wrist": 4.2, "knee": 7.8, "ankle": 11.0}

# ---- 腿部判据护栏（2026-12-07 现场翻车根因修复；2026-12-15 加固）----
# replay_screen 诊断：双人挤近时一人腿全程出画（踝 conf 0.01）、髋也半瞎
# （P10 conf 0.01），但模型仍把上肢动作判成 squat（最高 0.99）——那是
# 训练增强的先验幻觉，不是观测证据。规则：squat/jumping_jack 的判别
# 依据在下半身（腿的几何），段内膝/踝的 "fresh 观测"占比不足时禁判这两类。
#
# v8.7 加固（12/15 审核 1941 录屏）：旧版 6 点取 max（含髋），而近处那人的
# 髋 conf=0.99 恒在 → 膝哪怕只有 0.26 也算 "腿有观测"；实际上他的膝/踝
# 全被画面下沿裁掉，YOLO 把膝钉在 y≈0.97~1.0（画面边界）置信度 0.3~0.5
# 的"边缘猜测"，踝 y=1.0 conf=0.01。新判据：
#   ① 只认膝/踝（去掉髋：髋在肩下方居中，半身入镜时恒可见，不能证明腿几何）；
#   ② fresh = 原始 conf ≥ 0.25 【且】不在画面边缘 3% 内（钉在边界 = 不可信）。
# 实测 1941 前 16s：旧判据 fresh 占比 100% → 新判据 9.6%（踝 0%），
# 而真蹲段（62.7s / 129s）膝踝 conf 0.98~1.0、在画面内 → 正常放行。
LEGS_FRESH_MIN = 0.25
LEG_KP_BORDER = 0.03   # 关键点在四边 3% 内视为"钉在边界"（YOLO 边缘猜测）
LEG_ACTS = ("squat", "jumping_jack")

# 幽灵 ID 过滤（同日修复）：现场实测 2 人显示 "persons: 3"——半遮挡的
# 人被反复分配新 ID + 背景误检（仅肩可见的"人"，其余点全零）。平均
# 关键点 conf 低于该线的检测不进入跟踪与计数。
GHOST_CONF_MIN = 0.35
# v8.9（2026-12-15 复核 1941）：旧幽灵分数 = 17 点平均 conf。近处那人的头
# 出画（5 点头 conf≈0.02）、踝出画（2 点≈0.01）——肩肘腕髋全部高置信时
# 17 点平均也只有 ~0.49，略一抖动（或快速抬臂时几个点 conf 下探）就跌破
# 0.35 → 人被当背景删掉：表现为"闪一下/短暂消失"（22.7–24.7s、111.8–114s）。
# 改为数【画面内且 conf≥0.30】的关键点数：半身真人至少 8 点可信（肩/肘/腕/
# 髋），背景误检（只有 1~2 个肩点）仍被剔除。GHOST_MODE=mean 回旧行为。
GHOST_KP_CONF = 0.30
GHOST_MIN_KPS = 5
# 整副骨架短暂接力（v8.11，1:56 复核）：跟踪中的人漏检出（YOLO 没检出 /
# 被幽灵过滤——遮挡出画边缘时只剩 4 个可信点，低于 GHOST_MIN_KPS=5）时，
# 画面继续显示他最近一帧的完整骨架（全点标 inferred → 橙色）与标签，最多
# CARRY_MAX 帧（24 原始帧 ≈ 1~2 s @12.4fps；1941 实测 112.17–113.95s 连续
# 23 帧全被覆盖）。只用于显示，不喂状态机（不产生假观测、不改判段/段长，
# 判定与未接力时逐帧一致）；超过上限照旧消失。CARRY_MAX=0 关闭。
# 注：12-15 试过"跟踪中 pid 放宽幽灵阈值到 4 点"——4 点帧只有肩/髋，喂进
# 特征后污染段（P2 19.7s 从 arms_raised 掉成 uncertain、115.7s 掉成
# standing），且骨架只剩 4 点像是"判定失败"；已弃用，统一走接力显示。
CARRY_MAX = int(os.environ.get("CARRY_MAX", "24"))
GHOST_MODE = os.environ.get("GHOST_MODE", "count")


def is_ghost(keypoints):
    """幽灵/背景误检过滤（v8.9 起按画面内可信点数；mean 模式回旧口径）。"""
    if GHOST_MODE == "mean":
        return mean_kpt_conf(keypoints) < GHOST_CONF_MIN
    n = 0
    for k in keypoints:
        if float(k.get("conf", 0.0)) < GHOST_KP_CONF:
            continue
        x, y = float(k["x"]), float(k["y"])
        if 0.02 <= x <= 0.98 and 0.02 <= y <= 0.98:
            n += 1
    return n < GHOST_MIN_KPS


class PersonCarry:
    """v8.11：跟踪中的人短暂漏检时，整副骨架接力显示（最长 CARRY_MAX 帧）。

    背景：1:56 处 P2 贴镜头+上沿裁头，YOLO 连续 24 帧只给 4 个点或漏检——
    幽灵过滤 + 无检测 → 画面上 P2 突然消失。动画/遮挡场景的常识做法是
    "短暂保持上一帧姿态"并明确标注成推断（全点 inferred=True → 橙骨架，
    与 KeypointGuard 同一种诚实性约定）。只影响显示（render/live 画面），
    不往 PersonTracker 喂点：判定/切段与没有接力时逐帧一致。
    """

    def __init__(self, max_frames=CARRY_MAX):
        self.max_frames = int(max_frames)
        self._last = {}          # pid -> {"kps": [..], "miss": 连续漏检帧}

    def update(self, people, alive_pids):
        """people = 本帧通过幽灵过滤的人；alive_pids = 现存 tracker 的 pid 集合。
        返回 (people, carried)，carried = [(pid, 橙色关键点列表, 漏检帧数)]。
        """
        seen = set()
        for p in people:
            pid = p["person_id"]
            seen.add(pid)
            self._last[pid] = {"kps": [dict(k) for k in p["keypoints"]],
                               "miss": 0}
        carried = []
        for pid in list(self._last):
            if pid in seen:
                continue
            ent = self._last[pid]
            ent["miss"] += 1
            if pid in alive_pids and ent["miss"] <= self.max_frames:
                carried.append((pid,
                                [dict(k, inferred=True) for k in ent["kps"]],
                                ent["miss"]))
            else:
                del self._last[pid]
        return people, carried

    def reset(self):
        self._last = {}

# ---- 肩 y 行程护栏（第三层，2026-12-08 接入；2026-12-15 加固）----
# 判据：判 squat/jj 但段窗口内躯干（原始肩中心 y）行程太小 = 人根本没有
# 整体上下移动 → squat/jj 的判定必是先验幻觉 → 拒判/分流。
#
# v8.7 两处加固（12/15 审核 1941 录屏）：
#   ① 窗口只取【段内】（_seg_fidx0 之后）：旧版尾部 2n+12 个样本会带进段前
#      静止/别的动作的历史，段被截短时窗口失真；
#   ② 行程改成【体尺归一化】：travel / 尺子（尺子 = max(段内肩宽中位数,
#      0.3×躯干长中位数)，与 features 同一把尺）。旧版绝对阈值 0.03
#      （画面高度比）对近处/远处人不可比：近处人（肩宽 0.19）0.042 的
#      抖动就过线，远处人（肩宽 0.067）真蹲 0.074 才刚过。
#      实测 1941：真蹲 1.10~3.08 倍尺子；被误判的 squat（近处人、无 y 移动）
#      0.04~0.29。阈值取 0.5（只主张"躯干下沉幅度不够一个深蹲"）。
# 环境变量 SHCY_GUARD=0 可关掉（A/B 回归用）。
SHOULDER_TRIP_MIN_SW = 0.5
SHCY_GUARD = os.environ.get("SHCY_GUARD", "1") != "0"

# ---- 上肢池分流（v8.4，2026-12-08：拒判 → 分流的语义升级）----
# 任务重定义（用户拍板）：闭集识别——只要做了 6 类动作之一，蹲/躺/
# 坐姿都得认出来。姿态是【无关变量】，要被系统消掉，不是被拒判。
# 触发路径（与 v8.3 护栏完全同一判据）：判 squat/jj 但下半身证据
# （legs_fresh）或躯干行程（肩 y P90-P10）不足 = 这个判定不可能
# 成立 → 不再拒判了事，而是 mask_lower 抹掉髋+腿特征重跑预测：
#   - 腿折叠/坐姿对 squat 的干扰物理消失（模型看不到腿）；
#   - mask_lower 形态的训练副本只给上肢类+standing（v8 增强），
#     模型见过这种输入 → 概率天然集中在上肢池；
#   - 新 top-1 落在 NO_HIP_ACTIONS 白名单且过门槛 → 采纳上肢判定
#     （给答案，不是闭嘴）；否则 uncertain（闭集内真没有）。
# 真蹲不受影响：躯干大行程 + 腿 fresh → 根本不触发分流。
# POOL_ROUTE=0 回到 v8.3 纯拒判（A/B 用）。
UPPER_ACT_IDXS = tuple(NAME2IDX[a] for a in NO_HIP_ACTIONS)
POOL_ROUTE = os.environ.get("POOL_ROUTE", "1") != "0"
# ---- v8.10 上半身专用头（2026-12-15 用户要求 A）----
# 12-10 19:41 复核：近处 P2（头+腿出画）raw 判 squat，护栏拒判后拿
# mask_lower 重预测主模型**仍是 squat 0.70~0.86**（主模型训练见过 squat/jj
# 的半身副本）→ 上肢池分流失败 → uncertain。修法：用 300 条自录 npz 的
# 训练折另训一个"腿不可见域"专用头（5 类：standing/arms_raised/
# biceps_curl/shoulder_press，输入形态 mask_lower / mask_head+mask_lower），
# 在腿不可见的输入域里**替代主模型**做判定（不再让 squat/jj 出现在候选里）。
# 模型文件：models/upper_rf.joblib + models/upper_classes.json（train_upper.py；
# 只用 RF——同数据同结构专用 LSTM 在真实半身输入上过度自信，见该脚本注释）。
# 没有模型文件或 UPPER_HEAD=0 → 回退 v8.9 行为（主模型 mask_lower 重预测）。
# UPPER_TRUST（v8.10 收尾）：腿不可见域里主模型若已给出【上肢池类别】且
# 置信 ≥ 它（默认 0.70），认为主模型这个判定本身有依据 → 不拿专用头覆盖。
# 专用头只接三种情况：主模型判 squat/jj、主模型 uncertain、主模型上肢类但
# 置信 < UPPER_TRUST（脆弱判定）。1941 实测依据：P1@85.4 真肩推、主模型
# press 0.894，专用头只看上半身误给 arms_raised 0.547 且因腿出画门槛
# 0.55 差 0.003 落成 uncertain（回归）→ 加本阈值后保留主模型 press。
UPPER_HEAD = os.environ.get("UPPER_HEAD", "1") != "0"
UPPER_TRUST = float(os.environ.get("UPPER_TRUST", "0.70"))
UPPER_RF_PATH = os.path.join(HERE, "models", "upper_rf.joblib")
UPPER_CLASSES_PATH = os.path.join(HERE, "models", "upper_classes.json")

# ---- v8.10 过头直臂举 vs 肩推：肘周期判据（2026-12-15 用户要求 B）----
# 训练集统计（300 条自录 npz，两臂肘角取段内最小）：
#   shoulder_press：每段都含屈肘帧，min 肘角 P95=58° / max=61°
#   arms_raised  ：从不下蹲式屈肘，min 肘角 P0=148°
# → 判 shoulder_press 但段内【没有任何屈肘帧】（min 肘角 > 110°）说明这是
#   直臂举过头/直臂平举维持，而不是"屈肘在肩侧 → 推直"的肩推周期 →
#   改判 arms_raised（guard_reason="elbow-straight"）。ELBOW_RULE=0 关闭。
ELBOW_BENT_MAX = 110.0
ELBOW_RULE = os.environ.get("ELBOW_RULE", "1") != "0"

# ---- v8.11 肩推 vs 弯举：过头证据判据（12-15 复核 1:19）----
# 用户反馈"1分19秒 P2 biceps curl 误判为 shoulder press"。查 300 条自录
# npz：肩推 72 条里 71 条都有 ≥2 帧"直臂过头"（肘角 >120° 且任一腕高于
# 肩 ≥0.4 尺子）；biceps_curl 64 条 0 条有；standing/arms_raised 0 条；
# squat 仅 1 条（≥2 帧）；jumping_jack 33 条全有（但 jj 不由 press 判来）。
# 1941 复核实测：12 个 press 终判里 7 个真肩推（过头帧 2~17），5 个
# （P2@38.5/40.0/72.5/73.9/129.6）过头帧=0，抽原帧确认全是弯举（手举到
# 肩/脸侧、屈肘、全程不超过肩）→ 判 press 但过头帧 < 2 → 改判 biceps_curl。
# 开关 PRESS_OVERHEAD_RULE=0 关闭。
PRESS_OVERHEAD_MIN = 2
PRESS_OVERHEAD_RULE = os.environ.get("PRESS_OVERHEAD_RULE", "1") != "0"

# ---- 上肢运动护栏（第四层，v8.6，2026-12-10 双人实测暴露）----
# 12/10 晚双人实测（replay_screen 同构回放）：大量"什么都没做"的段被判成
# biceps_curl（占原始判定 54%），抽帧确证 t=17.8s 双臂平举被判 curl 50%、
# t=107.9s 两人静止站立仍被判 curl 50%。根因是判据覆盖不全：
#   - v8.3 的躯干行程护栏只管 squat/jj，curl/press/arms 没有任何运动
#     证据要求 → 站着不动照样给答案；
#   - v8.4 分流又在"无运动"的段里按上肢池 argmax 硬给一个答案 →
#     curl 成了新的垃圾桶类（分流当初的代价，现在被放大）。
# 判据（与躯干行程护栏同构，只是测量位换成腕-肩竖直相对量）：
#   弯举/肩推/平举 = 手腕相对肩膀做上下往复 → 段窗口行程大
#   站/坐不动                        → 行程 ≈ 0
# 必须在【原始画面坐标】测量：特征层的 wrist_rel_height 走的是补全后的
# 坐标，腕被 hold 钉住 → 假"静止"（真动作被误杀）。只拦上肢三类：
# standing 是"没动作"的合法答案，不拦。
ARM_ACTS = ("arms_raised", "biceps_curl", "shoulder_press")
# 标定（12/10 18:18 双人录屏，78 段，腕行程按左右取大后的分布）：
#   0.06 / 0.10 / 0.16  ← 抽帧确认为"人没做任何手部动作"（107.9s 那一段
#                         是两人并排静止站立被判 curl 0.57，行程 0.16）
#   0.25 / 0.27 / 0.29 / 0.32 / 0.33 … 0.6  ← 灰色地带（小幅/慢速手臂动作，
#                         也可能仍是误判）
#   0.95+  1.2~3.0        ← 明确有手臂往复（真弯举/肩推/平举都在这一段）
# 取 0.30 = 只主张"手臂确实没动过"，绝不主张"动得不够大"：宁可漏拦，
# 不误杀小幅真动作。灰色地带留给概率门槛（CONF_MIN/HARD_CONF_MIN）管。
# 已知不在本层能力内：走动（腿动 + 手臂小幅摆动，行程 0.5 左右）仍可能
# 被判成上肢动作——那要靠步态/全身时序模型，不是这条判据的活。
ARMS_TRIP_MIN = 0.30
ARMS_GUARD = os.environ.get("ARMS_GUARD", "1") != "0"

# ---- 静止回落 standing（v8.11，显示层）----
# 12-15 复核 0:30：P1 肩推终判后站定垂手 5 秒，面板还挂着 shoulder_press
# 98%（旧判定）——和骨架（手垂着）完全对不上，用户看到"肩推判定失败"。
# 判据：上肢动作/uncertain 终判后，若已无进行中的段、且双腕都垂到肩下
# ≥1.5 尺子（站立垂手；动作/举手时该值 <1）持续 REST_N 特征帧（≈1.2s）
# → 显示回落 STANDING (no action)。只改显示（render），不改 last_pred，
# 判定/模拟器/统计不受影响；squat/jj 不回落（蹲底静止≠站立）。
# REST_STAND=0 关闭。
REST_WREL_MIN = 1.5
REST_N = 18
REST_STAND = os.environ.get("REST_STAND", "1") != "0"
REST_CLASSES = ("arms_raised", "biceps_curl", "shoulder_press")

# ---- 重复播报抑制（v8.6）----
# 19:41 录屏：59 个终判段里 23 段是同一动作的重复播报（P2 重复 59%），
# 屏幕上文字不停重刷，看着像"测不准"。两个来源：
#   ① 持续动作被 MAX_SEG 强制切段（每 ~10s 一刀），每段独立终判 →
#      同一次动作反复播报；
#   ② 动作刚结束又续上（CALM 抖动）产生的回声段。
# 处理只在【播报层】做，不动切段、不动判定（切段一改，291 段全量回归
# 的可比性立刻没了）。同一人同一判定：
#   - 来源①：无条件算同一次动作的延续（reason == "maxseg"）；
#   - 来源②：距上次播报 ≤ REPEAT_GAP 特征帧（≈1s）才算回声。
# 被抑制的终判不刷新显示基准，只在 HUD 累加 (x2)(x3)，并给调试 sink
# 打 dup 标记 → 离线统计自动去重。
REPEAT_GAP = 15           # 特征帧（≈1s @15fps）
REPEAT_SUPPRESS = os.environ.get("REPEAT_SUPPRESS", "1") != "0"

# ---- 事件驱动参数（用训练数据标定过，见 2026-12-01 日志）----
# 训练时一个样本 = "裁掉头尾静止的一次完整动作"；实时也必须这么喂模型，
# 否则窗口里是静止段/半截动作/走路，模型没见过这种输入 → 乱判。
# 静止帧间变化 mean≈0.17，动作段 0.5~1.6 → 分界取 0.25~0.28。
MOTION_WIN = 7         # 用最近 7 个特征帧的平均运动量做平滑（响应更快）
START_THR = 0.28       # 平均运动量超过它 → 认为动作开始，进入收集
CALM_THR = 0.25        # 低于它算"安静"
CALM_N = 8             # 连续安静 8 个特征帧(≈0.55s) → 动作结束，锁定判定
MIN_SEG = 8            # 终判段太短视为抖动/干扰，丢弃
MAX_SEG = 150          # 最长 10 秒强制判定（防一直动个不停）
STREAM_EVERY = 3       # 动作进行中每新增 3 帧流式预测一次（≈0.2s 刷新）
STREAM_MIN = 6         # 段攒到 6 帧就开始流式预测（≈0.4s 出首个中间结果）
MERGE_GAP = 14         # 终判后 14 帧(≈0.9s)内动作又继续 → 两段接起来重判
                       # （抬到顶/蹲到底的停顿被 CALM 误切开的救援通道）
# ---- v8.8 多尺度时间窗（12-15 晚，1941 审计发现）----
# 事件驱动切出的段常常很长（多次重复/长停顿：1941 段长 67~159 帧，
# 动作峰只占 ~10% 帧），24 帧均匀重采样把峰值稀释掉 → 侧平举被认成
# biceps_curl / 过头上举被认成 squat。除整段预测外，再取"运动峰值
# 30 帧窗口"（与训练样本一个 rep 的长度一致）预测一次，取置信度更高的
# 结果（多尺度 TTA，不改模型/不改切段）。开关 PEAK_TTA=0 回旧行为。
PEAK_WIN = 30
PEAK_TTA = os.environ.get("PEAK_TTA", "1") != "0"


def ended_standing(seg):
    """上一段结束时人是否已回到"站立收手"姿态（= 动作做完了）。

    == 为什么需要它（2026-12-03 交替测试误判的根因）==
    旧版合并是无条件的：终判后 ~1.1s 内又有动作就缝合。这救了
    "推举到顶停顿被 CALM 切开"的段，但也把用户快速交替的
    【两个不同动作】缝成杂交段——深蹲+弯举缝一起判成 squat、
    肩推+开合跳缝一起判 uncertain，交替测试全灭。
    判据（阈值用训练集 232 样本末帧/中段姿态统计标定）：
    - 双腕垂在肩下较深：min(腕高L, 腕高R) > 2.2（站立 +2.94±0.11，
      动作中停顿 +0.1 ~ -2.4；蹲底手臂前伸 +0.87）
    - 且腿要么出画（半身模式，腕垂下即收势）要么是站姿：
      两侧(knee_y+ankle_y) 的较小值 > 10.5（站立 ~13.0，蹲底 ~7.9）
    满足 → 动作完成，下一段是新动作 → 不合并；
    不满足 → 停在动作姿态（顶点/蹲底/举着）→ 合并救援。
    """
    F = seg[-3] if len(seg) >= 3 else seg[-1]
    if min(F[34], F[35]) < 2.2:
        return False                     # 腕没垂下：停在动作姿态
    legs = F[26:34]
    if not np.any(np.abs(legs) > 1e-6):
        return True                      # 腿出画：腕已垂下 = 收势
    l_sum = F[27] + F[31]                # 左膝y + 左踝y
    r_sum = F[29] + F[33]                # 右膝y + 右踝y
    return min(l_sum, r_sum) > 10.5      # 腿仍折叠 = 蹲着停顿


def arm_rel(keypoints, wrist_conf=0.25, shoulder_conf=0.30):
    """左右各自的 腕-肩竖直相对量（原始画面坐标，除以体尺）。

    为什么不能直接用特征层的 wrist_rel_height 做这个判据：
    那是一份【补全后】的坐标。腕被挡时 hold 会把它钉在最后一帧，
    相对量变成常数 → 真动作被判成"没动"（假阴）。所以判据必须读
    补全【前】、且腕/肩本身可信的原始观测（与肩 y 护栏同一原则）。

    为什么左右分开返回、而不是先取均值：单手弯举（另一只手自然垂着）
    在均值口径下行程只剩一半，会和"真的没动"混在一起——12/10 实测
    就是这个原因让 43 个 curl 段的行程散成 0.05~2.6 的一片。

    尺子与 features.compute_features 完全一致（肩宽；髋可见时取
    max(肩宽, 0.3×躯干长)），保证远近距离下阈值语义一致。
    返回 (rel_left, rel_right)；None = 这条帧的腕/肩不足以测量。
    """
    d = {k["name"]: k for k in keypoints}
    ls, rs = d.get("left_shoulder"), d.get("right_shoulder")
    lw, rw = d.get("left_wrist"), d.get("right_wrist")
    if not all(x is not None for x in (ls, rs, lw, rw)):
        return None
    if min(float(ls.get("conf", 0.0)), float(rs.get("conf", 0.0))) < shoulder_conf:
        return None
    if min(float(lw.get("conf", 0.0)), float(rw.get("conf", 0.0))) < wrist_conf:
        return None
    scale = float(np.hypot(rs["x"] - ls["x"], rs["y"] - ls["y"]))
    if scale < 1e-4:
        return None
    lh, rh = d.get("left_hip"), d.get("right_hip")
    if lh is not None and rh is not None and \
            min(float(lh.get("conf", 0.0)), float(rh.get("conf", 0.0))) >= 0.3:
        hcx = (lh["x"] + rh["x"]) / 2
        hcy = (lh["y"] + rh["y"]) / 2
        cx, cy = (ls["x"] + rs["x"]) / 2, (ls["y"] + rs["y"]) / 2
        scale = max(scale, 0.3 * float(np.hypot(hcx - cx, hcy - cy)))
    sh_y = (ls["y"] + rs["y"]) / 2
    return (float((lw["y"] - sh_y) / scale), float((rw["y"] - sh_y) / scale))


def _resample_one(F, predict, seq_len):
    """把一段特征帧均匀重采样到 seq_len 后预测一次。"""
    m = len(F)
    if m < 2:
        return None
    src = np.linspace(0, m - 1, seq_len)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, m - 1)
    w = (src - lo)[:, None]
    Fr = (F[lo] * (1 - w) + F[hi] * w).astype(np.float32)
    return predict(Fr)


def resample_predict(F, predict, seq_len):
    """裁头尾静止 + 重采样到 seq_len → predict。返回 (idx, prob) 或 None。
    模块级函数（供 main 和模拟器共用）：live_demo 与 sim_live_check
    共享同一个实现 = 离线重放与实时判定逐行同构，这是"录像复现 live
    误判"方法论的前提。

    v8.8（12-15 晚）：多尺度 TTA——长段（>PEAK_WIN 帧）除了对裁过
    头尾的整段预测，再对"帧间运动能量最高的 PEAK_WIN 帧窗口"预测
    一次（长度≈训练样本一个 rep），两者取置信度更高的结果。原因：
    事件驱动段常含多次重复/长停顿，整段重采样会把瞬时峰值稀释；
    1941 审计里侧平举（0:45/1:19/1:49 等）被稀释成 biceps_curl /
    squat 就是这个机制。开关 PEAK_TTA=0 回退到 v8.7 单尺度。
    """
    res = None
    m0 = len(F)
    if m0 >= 2:
        v = np.linalg.norm(np.diff(F, axis=0), axis=1)
        F_trim = F
        if len(v) and v.max() > 0:
            hit = np.where(v > max(0.20 * v.max(), 0.03))[0]
            if len(hit) >= 3:
                s, e = max(0, int(hit[0]) - 2), min(len(F) - 1, int(hit[-1]) + 3)
                if e - s + 1 >= MIN_SEG:
                    F_trim = F[s:e + 1]
        if len(F_trim) >= 2:
            res = _resample_one(F_trim, predict, seq_len)

    if PEAK_TTA and m0 > PEAK_WIN:
        dif = np.abs(np.diff(F, axis=0)).sum(axis=1)
        if len(dif) >= PEAK_WIN:
            score = np.convolve(dif, np.ones(PEAK_WIN - 1) / (PEAK_WIN - 1),
                                mode="valid")
            s0 = int(np.argmax(score))
            r2 = _resample_one(F[s0:s0 + PEAK_WIN], predict, seq_len)
            if r2 is not None and (res is None or r2[1] > res[1]):
                res = r2
    return res


def elbow_min_angle(F):
    """段特征 F (T,36) 两臂肘角的最小值（度）；两臂都不可见时返回 None。

    特征布局：17 点 ×(x,y) + 2 腕相对高；肩=5/6、肘=7/8、腕=9/10。
    坐标是肩中为原点、肩宽为尺的相对坐标（x/y 同尺，直接算夹角）。
    某帧点坐标全 0 = 该点不可见（conf<0.25 被 zero），跳过该帧。
    v8.10 肘周期判据用（见 ELBOW_BENT_MAX / ELBOW_RULE）。
    """
    mn = None
    for sh, el, wr in ((5, 7, 9), (6, 8, 10)):
        sx, sy = F[:, 2 * sh], F[:, 2 * sh + 1]
        ex, ey = F[:, 2 * el], F[:, 2 * el + 1]
        wx, wy = F[:, 2 * wr], F[:, 2 * wr + 1]
        ok = ((np.abs(sx) + np.abs(sy) > 1e-6)
              & (np.abs(ex) + np.abs(ey) > 1e-6)
              & (np.abs(wx) + np.abs(wy) > 1e-6))
        if not ok.any():
            continue
        v1x, v1y = sx[ok] - ex[ok], sy[ok] - ey[ok]
        v2x, v2y = wx[ok] - ex[ok], wy[ok] - ey[ok]
        n1, n2 = np.hypot(v1x, v1y), np.hypot(v2x, v2y)
        valid = (n1 > 1e-4) & (n2 > 1e-4)
        if not valid.any():
            continue
        cosang = np.clip((v1x * v2x + v1y * v2y)[valid]
                         / (n1[valid] * n2[valid]), -1.0, 1.0)
        a = float(np.degrees(np.arccos(cosang)).min())
        mn = a if mn is None else min(mn, a)
    return mn


def overhead_bent_frames(F):
    """段内「直臂过头」帧数（v8.11 肩推 vs 弯举判据，见 PRESS_OVERHEAD_MIN）。

    口径（与 300 条自录 npz 的统计完全一致）：逐帧取
      - 两臂最小肘角 >120°（直臂/近直臂；任一臂不可见则只看可见臂）
      - 左右腕相对肩高度（特征列 34/35，格值为尺子单位）最小值 < -0.4
        （至少一只腕在肩上方 0.4 尺子 → 举过头）
    两条件同时成立记 1 帧。肩推在"推直"阶段必有这种帧；弯举手只到
    肩/脸侧（肘屈着、腕不高于肩），一帧都没有。
    """
    n = 0
    for f in F:
        amin, wmin = None, None
        for sh, el, wr, ri in ((5, 7, 9, 34), (6, 8, 10, 35)):
            r = float(f[ri])
            wmin = r if wmin is None else min(wmin, r)
            sx, sy = f[2 * sh], f[2 * sh + 1]
            ex, ey = f[2 * el], f[2 * el + 1]
            wx, wy = f[2 * wr], f[2 * wr + 1]
            if (abs(sx) + abs(sy) <= 1e-6
                    or abs(ex) + abs(ey) <= 1e-6
                    or abs(wx) + abs(wy) <= 1e-6):
                continue
            v1x, v1y = sx - ex, sy - ey
            v2x, v2y = wx - ex, wy - ey
            n1, n2 = float(np.hypot(v1x, v1y)), float(np.hypot(v2x, v2y))
            if n1 <= 1e-4 or n2 <= 1e-4:
                continue
            a = float(np.degrees(np.arccos(np.clip(
                (v1x * v2x + v1y * v2y) / (n1 * n2), -1.0, 1.0))))
            amin = a if amin is None else min(amin, a)
        if amin is not None and amin > 120.0 and wmin is not None \
                and wmin < -0.4:
            n += 1
    return n


def load_upper_predictor():
    """加载 v8.10 上半身专用头（RF；见 train_upper.py）。

    返回 predict(w) -> (主模型全局类别下标, 概率)，或 None（模型文件缺失）。
    w: (seq_len, 36) 已经过 mask_lower 的特征窗（由调用方决定掩码形态）。
    本地 5 类顺序见 models/upper_classes.json 的 global_idx（[0,1,3,4]）。
    """
    if not os.path.exists(UPPER_RF_PATH):
        return None
    import joblib

    clf = joblib.load(UPPER_RF_PATH)
    if os.path.exists(UPPER_CLASSES_PATH):
        with open(UPPER_CLASSES_PATH) as f:
            gidx = list(json.load(f).get("global_idx", UPPER_ACT_IDXS))
    else:
        gidx = list(UPPER_ACT_IDXS)

    def predict(w):
        p = clf.predict_proba(w.reshape(1, -1))[0]
        return int(gidx[int(p.argmax())]), float(p.max())

    return predict


class PersonTracker:
    """一个人的一套独立状态机（多人版的核心零件）。

    单人版把这些状态放主循环的闭包变量里；多人时每人一份，
    封装成类，主循环按 person_id 实例化、逐帧喂关键点。
    判定逻辑与单人版逐行同构（2026-12-03 全量回归的那套，
    改动只做了变量搬移，不动任何阈值和分支顺序）。
    """

    MAX_MISSED = 45      # 连续 ~1.5s（30fps×FRAME_SKIP 计）没出现 → 销号

    def __init__(self, pid, predict, seq_len, names, debug_sink=None,
                 upper_predict=None):
        self.pid = pid
        self._predict = predict
        self._seq_len = seq_len
        self._predict_seg = lambda F: resample_predict(F, predict, seq_len)
        # v8.10：腿不可见输入域的专用头（None → 回退主模型 mask_lower 重预测）
        self._upper_predict = upper_predict
        self._names = names
        self._debug_sink = debug_sink
        # ---- 状态机状态（= 单人版的全局变量，每人一份）----
        self.buf = deque(maxlen=MOTION_WIN)
        self.seg = []                 # 当前动作段的特征帧
        self.calm = 0                 # 连续"安静"计数
        self.last_pred = None         # 最终判定 (idx, prob) 或 ("uncertain", prob)
        self.stream_pred = None       # 流式预测（动作进行中就出结果）
        self.since_stream = 0         # 距上次流式预测新增了几帧
        self.prev_f = None            # 上一特征帧（算帧间运动量用）
        self.done_seg = []            # 上一个已终判的段（短停顿救援用）
        self.tail = []                # 终判之后攒的安静帧（合并时接上）
        self.missed = 0               # 连续没被检测到的帧数（销号用）
        self.ankle_bad_cnt = 0        # 当前段内"腿出画"的特征帧计数
        self.seg_merged = False       # 当前段是否为合并救援段（debug/模拟器用）
        # ---- 显示状态（最近一帧的门控结果）----
        # A2.6：最近一次融合预测的可信度低警示（top1/margin/成员分歧；
        # 由主循环在 feed 后按 GatedMissingFusion.last 写入）
        self.conf_low = False
        self.wrist_ok = True
        self.ankle_ok = True
        self.wrist_edge = False
        # ---- 主模型 / 显示状态（v8.11 静止回落 standing）----
        self.rest_cnt = 0             # 上肢动作终判后"收手站定"的连续特征帧数
        self.rest_stand = False       # 达到 REST_N → 显示回落为 standing
        # ---- 主动补全状态（任务1）----
        self._last_good = {}          # name -> (x, y, frame_idx)：最近高置信位置
        self.fill_cnt = 0             # 当前段内被补全的点次（诊断用）
        self.wrist_filled = False     # 本帧腕点是否为补全值（显示提示用）
        # ---- 腿部判据护栏（2026-12-07）----
        self.legs_fresh_cnt = 0       # 本段内膝/踝/髋任一 fresh 观测的特征帧数
        self.guard_reason = None      # 本段被护栏拦截的原因（显示用）
        # ---- 肩 y 行程护栏（2026-12-08）----
        # (frame_idx, 原始肩中心y) 观测记忆：跨段保留（像 _last_good 一样
        # 是"这人上次在哪"的观测，不是动作状态）。maxlen=500 覆盖
        # ~16s@30fps / ~35s@14fps，足够 8s 窗口取数。
        self._shcy_hist = deque(maxlen=500)
        self._seg_fidx0 = 0           # 当前段首帧号（行程窗口的左端点）
        # ---- 上肢运动护栏（2026-12-10，v8.6）----
        # (frame_idx, 腕-肩竖直相对量) 原始观测记忆，与 _shcy_hist 同构：
        # 只在腕/肩本身可信的帧记录（不看补全值），跨段保留。
        self._wrel_hist = deque(maxlen=500)
        self.last_wtrip = None        # 最近一次终判用到的腕行程（诊断用）
        # ---- 重复播报抑制（2026-12-10，v8.6）----
        self.ff_idx = 0               # 已产出的特征帧计数（播报间隔按它算）
        self.announce_key = None      # 上次真正播报的判定键（类名 / "uncertain"）
        self._announce_ff = -10 ** 9  # 上次播报时的特征帧号
        self.repeat_cnt = 0           # 本次连续被抑制的重复次数（HUD 显示 xN）
        self.announced_dup = False    # 最近一次终判是否被判为重复（sink 读）
        self.last_final_reason = None # "calm" / "maxseg" / "flush"（诊断用）
        # ---- 绘图用关键点（2026-12-10）----
        # feed() 里更新为【补全后】的关键点（补全点带 inferred 标记），
        # 主循环拿它画骨架——原先是画原始检测，导致 hold 补全的点看不见、
        # 真漏检时前臂断线。判定路径不受影响（仍按原始 conf 门控）。
        self.kps_draw = None

    def hard_reset(self):
        """腕点不可见 / 画面没人：清段。last_pred 保留（显示上一判定），
        与单人版同语义。_last_good 不清：那是"这个人肢体上次在哪"的
        观测记忆，不是动作状态——短暂消失重现在同位置才有得 hold。"""
        self.buf = deque(maxlen=MOTION_WIN)
        self.seg = []
        self.calm = 0
        self.prev_f = None
        self.stream_pred = None
        self.since_stream = 0
        self.done_seg = []
        self.tail = []
        self.ankle_bad_cnt = 0
        self.seg_merged = False
        self.fill_cnt = 0
        self.wrist_filled = False
        self.legs_fresh_cnt = 0
        self.guard_reason = None
        self.announced_dup = False
        self.rest_cnt = 0
        self.rest_stand = False

    def _update_rest(self, f):
        """静止回落 standing 的逐特征帧计数（v8.11，显示层；见 REST_N）。"""
        if not REST_STAND:
            return
        lp = self.last_pred
        is_rest_class = lp is not None and (
            (isinstance(lp[0], int) and lp[0] < len(self._names)
             and self._names[lp[0]] in REST_CLASSES)
            or lp[0] == "uncertain")
        down = float(f[34]) > REST_WREL_MIN and float(f[35]) > REST_WREL_MIN
        if (not self.seg) and is_rest_class and down:
            self.rest_cnt += 1
            if self.rest_cnt >= REST_N:
                self.rest_stand = True
        else:
            self.rest_cnt = 0
            self.rest_stand = False

    def _complete_keypoints(self, keypoints, frame_idx):
        """主动补全（v8.7 受限版）：只用最近一次高置信位置顶替【四肢关节】
        的短暂丢失。

        2026-12-15 人工审计 1941 录屏后加的三道约束（旧版会出问题）：
        1. 只补四肢关节（肘/腕/膝/踝）；肩、髋、头是骨架锚点/尺子，必须
           实测——旧版把双肩也 hold，肩钉在旧位置、肘腕在新位置 → 骨架
           跨屏"蜘蛛"（117-119s / 126-128s），且肩宽尺子塌缩。
        2. 保质期 150 → 24 原始帧（HOLD_MAX_AGE），不再拿十几秒前的陈旧
           位置当"观测"。
        3. 空间合理性：补出来的点必须在当前身体尺子半径内（HOLD_RADIUS，
           训练集 P99.5×1.15 标定），且当前双肩必须实测（肩不可信 →
           这帧特征本就作废，不补）；超界的陈旧点直接丢弃。

        其余语义不变：
        - conf >= FILL_CONF：可信观测，顺手记进 _last_good
        - conf >= 触发线：真实半可见数据，放行不替换。触发线分两种（v8.11）：
          腕 = WRIST_CONF_THR(0.30)——腕门控低于 0.30 本来就整帧拒判，
          0.25~0.30 的腕既不补又被拒 → 1:56/0:23 处"红面板 + 清段"闪烁；
          其它点（肘/膝/踝）= FILL_BELOW(0.25)，0.25~0.30 的半可见真数据
          仍放行不替换（如开合跳张开的膝）
        - 没历史 / 超龄 / 是锚点 / 超半径：原样放行（特征端置零，门控拒判）
        返回 (补全后的 keypoints 列表, 补点数, 腕是否被补)。
        """
        out, n_filled, wrist_filled = [], 0, False

        # 当前帧身体尺子（双肩必须实测；有实测双髋时用 features 同款兜底尺子）
        raw = {k["name"]: k for k in keypoints}
        ls, rs = raw.get("left_shoulder"), raw.get("right_shoulder")
        sh_ok = (ls is not None and rs is not None
                 and float(ls.get("conf", 0.0)) >= 0.25
                 and float(rs.get("conf", 0.0)) >= 0.25)
        cx = cy = ruler = None
        if sh_ok:
            sw = float(np.hypot(rs["x"] - ls["x"], rs["y"] - ls["y"]))
            cx, cy = (ls["x"] + rs["x"]) / 2.0, (ls["y"] + rs["y"]) / 2.0
            ruler = sw
            lh, rh = raw.get("left_hip"), raw.get("right_hip")
            if (lh is not None and rh is not None
                    and float(lh.get("conf", 0.0)) >= 0.3
                    and float(rh.get("conf", 0.0)) >= 0.3):
                hcx = (lh["x"] + rh["x"]) / 2.0
                hcy = (lh["y"] + rh["y"]) / 2.0
                ruler = max(sw, 0.3 * float(np.hypot(hcx - cx, hcy - cy)))
            if ruler < 1e-4:
                sh_ok, ruler = False, None

        for k in keypoints:
            name, c = k["name"], float(k.get("conf", 0.0))
            if c >= FILL_CONF:
                self._last_good[name] = (float(k["x"]), float(k["y"]), frame_idx)
                out.append(k)
                continue
            # v8.11：腕的"半可见放行线" = 腕门控线 0.30。低于门控的腕对
            # 判定毫无用处（feed 里 kc2 门控会拒判清段），能补就补；0.25~0.30
            # 的腕以前既不补又过不了门控 → 红面板+hard_reset 闪烁（0:23 P2）。
            below = (WRIST_CONF_THR if "wrist" in name else FILL_BELOW)
            if c >= below:
                out.append(k)          # 半可见真数据，不碰
                continue
            limb = name.rsplit("_", 1)[-1]
            lg = self._last_good.get(name)
            if (sh_ok and limb in HOLD_RADIUS and lg is not None
                    and (frame_idx - lg[2]) <= HOLD_MAX_AGE
                    and float(np.hypot(lg[0] - cx, lg[1] - cy))
                    <= HOLD_RADIUS[limb] * ruler):
                # "inferred": 绘图端据此画橙色空心圈（推断值 vs 实测值
                # 要能一眼分清，见 vis.draw_skeleton）
                out.append({"name": name, "x": lg[0], "y": lg[1],
                            "conf": FILL_CONF, "inferred": True})
                n_filled += 1
                if "wrist" in name:
                    wrist_filled = True
            else:
                out.append(k)
        return out, n_filled, wrist_filled

    def _reject_or_route(self, seg, prob, ankle_bad, reason, wtrip=None):
        """护栏触发后的处理（v8.4：拒判 → 上肢池分流）。

        触发条件 = 判 squat/jj 但下半身 fresh 证据不足（legs-unseen）
        或躯干行程不足（torso-still）——这个 squat/jj 判定不可能成立。
        v8.3 直接 uncertain；v8.4（闭集任务重定义后）改为分流：
        mask_lower 抹掉髋+腿重跑预测，新判定落在上肢 4 类白名单且
        过门槛 → 采纳（蹲/躺/坐姿做上肢动作要认出来）；否则
        uncertain（闭集内真没有）。POOL_ROUTE=0 回纯拒判。

        v8.6：采纳前还要过【上肢运动】判据（wtrip < ARMS_TRIP_MIN 且
        新判定是上肢动作类 → 不采纳）。12/10 实测的病灶就是这里：
        静止段在 4 类里必然有 argmax，被兜底成 curl 0.50。
        """
        if POOL_ROUTE:
            # v8.10：输入域是"腿不可见" → 用专用头（5 类上肢+standing）
            # 替代主模型；专用头输出映射回主模型全局下标。没有专用头/
            # UPPER_HEAD=0 时回退 v8.9：主模型 mask_lower 重预测。
            F_low = mask_lower(np.stack(seg))
            if UPPER_HEAD and self._upper_predict is not None:
                r2 = resample_predict(F_low, self._upper_predict, self._seq_len)
                routed_by = "routed-upper-head"
            else:
                r2 = self._predict_seg(F_low)
                routed_by = "routed-upper"
            if r2 is not None and r2[0] in UPPER_ACT_IDXS:
                conf_min = CONF_MIN if not ankle_bad \
                    else max(CONF_MIN, HARD_CONF_MIN)
                cand = self._names[r2[0]]
                arms_still = (ARMS_GUARD and cand in ARM_ACTS
                              and wtrip is not None and wtrip < ARMS_TRIP_MIN)
                if r2[1] >= conf_min and not arms_still:
                    self.last_pred = (int(r2[0]), float(r2[1]))
                    self.guard_reason = routed_by
                    return
            self.last_pred = ("uncertain", prob)
            self.guard_reason = "pool-fail"
        else:
            self.last_pred = ("uncertain", prob)
            self.guard_reason = reason

    def _arms_travel(self, n):
        """段窗口内 腕-肩竖直相对量 的行程（体尺单位），左右取较大值。

        窗口口径与肩 y 护栏一致：hist 尾部 2n+12 个原始样本（特征帧 n
        个 × FRAME_SKIP + 余量），对管线帧率语义无关。P90-P10 抗单帧
        飞点；左右分开算再取大值——单手动作不该被另一只不动的手稀释。
        样本 < 5（腕/肩太久没见过）→ None，判据跳过（交给腕点硬门控，
        它此时已经会拒判）。
        """
        w = list(self._wrel_hist)[-(2 * n + 12):]
        if len(w) < 5:
            return None
        a = np.array([[rl, rr] for _, rl, rr in w], dtype=np.float32)
        tr = np.percentile(a, 90, axis=0) - np.percentile(a, 10, axis=0)
        return float(np.max(tr))

    def _announce(self, reason):
        """重复播报抑制（v8.6）：判定已经写在 last_pred 里，这里只决定
        "这次终判算不算一次新的播报"。

        - 来源 maxseg（持续动作被强制切段）→ 无条件算延续；
        - 其它来源 → 距上次播报 ≤ REPEAT_GAP 特征帧才算回声。
        被抑制时不刷新播报基准，只累加 repeat_cnt（HUD 显示 xN），
        并置 announced_dup 让调试 sink 打标 → 离线统计自动去重。
        """
        self.announced_dup = False
        if not REPEAT_SUPPRESS or self.last_pred is None:
            return
        idx = self.last_pred[0]
        key = "uncertain" if idx == "uncertain" else self._names[idx]
        if key == self.announce_key and (
                reason == "maxseg"
                or (self.ff_idx - self._announce_ff) <= REPEAT_GAP):
            self.announced_dup = True
            self.repeat_cnt += 1
            self._announce_ff = self.ff_idx
            return
        self.announce_key = key
        self._announce_ff = self.ff_idx
        self.repeat_cnt = 0

    def _finalize(self, reason="calm"):
        """动作段收满 → 最终判定（锁定显示）。与 extract 管线同构。

        reason：本段为什么结束——"calm"（停稳）/ "maxseg"（到 10s 上限
        强制切）/ "flush"（流结束）。只用于播报层去重，不参与判定。
        """
        seg = list(self.seg)
        n = len(seg)
        # 段内 >30% 特征帧腿出画才按"腿出画段"收紧门槛（瞬时抖动不算）
        ankle_bad = self.ankle_bad_cnt > n * 0.3
        self.done_seg = list(seg) if n >= MIN_SEG else []
        self.guard_reason = None
        self.last_final_reason = reason
        # 关键（v8.6）：被 MAX_SEG 强制切段的段【不能】参与合并救援。
        # 否则下一帧 m_avg 仍超 START_THR、ended_standing 又是 False（人还在
        # 动作里）→ done_seg + tail + [f] 把刚判完的 150 帧整段接回来 →
        # 段长 150→158→161…，每 ~0.3s 又触发一次 MAX_SEG 终判。
        # 19:41 录屏就是这个机制在 26 次 maxseg 终判上放大了重复播报
        # （段长单调增长 150→192 是铁证）。持续动作的正确语义是：这一窗
        # 已经报过了，下一窗从零开始重新攒。
        if reason == "maxseg":
            self.done_seg = []
        if n >= MIN_SEG:
            r = self._predict_seg(np.stack(seg))
            if r is not None:
                idx, prob = r
                # 腿出画段 → 输入分布偏移更大，门槛从 0.45 收紧到 0.55
                conf_min = CONF_MIN if not ankle_bad else max(CONF_MIN, HARD_CONF_MIN)
                self.last_pred = (idx, prob) if prob >= conf_min else ("uncertain", prob)
                # 腿部判据护栏：squat/jj 的判别全在腿上，本段腿的 fresh
                # 观测占比不足 → 判定必是先验幻觉 → 拒判（2026-12-07 现场
                # 翻车：腿全程出画时上肢动作被判 squat 0.99）
                legs_fresh = self.legs_fresh_cnt / n
                wtrip = self._arms_travel(n)
                self.last_wtrip = wtrip
                legs_unseen = legs_fresh < LEGS_FRESH_MIN
                # v8.9：只有判 squat/jj 且腿不可见才拦；v8.10：腿不可见的
                # 输入域交给专用头（head 存在时）——主模型在缺腿输入上的
                # 判定不可靠（P2 贴镜头：curl 判 press 0.55、standing 判
                # curl 0.57、squat 0.72~0.86），专用头只在上肢 5 类里选。
                # v8.10 收尾（UPPER_TRUST）：但主模型若已经给出【上肢池类】
                # 且置信 ≥ UPPER_TRUST（0.70）→ 这个判定本身有依据，不用专用
                # 头覆盖（1941 P1@85.4 真肩推 main press 0.894 被 head 误判
                # arms_raised 0.547 顶掉 → uncertain 的回归）。腿类（squat/jj）、
                # uncertain、或弱置信上肢判定才交给专用头。
                main_is_int = isinstance(self.last_pred[0], int)
                main_name = self._names[self.last_pred[0]] if main_is_int else None
                main_strong_upper = (main_is_int
                                     and self.last_pred[0] in UPPER_ACT_IDXS
                                     and prob >= UPPER_TRUST)
                if legs_unseen and (
                        (main_is_int and main_name in LEG_ACTS)
                        or (UPPER_HEAD and self._upper_predict is not None
                            and not main_strong_upper)):
                    # v8.4：拒判 → 上肢池分流（闭集任务重定义）
                    self._reject_or_route(seg, prob, ankle_bad, "legs-unseen",
                                          wtrip)
                # 肩 y 行程护栏（第三层，v8.7 加固）：判 squat/jj 但段窗口
                # 内躯干（原始肩中心 y）的体尺归一化行程不足 → 没有整体
                # 上下移动 → 拒判/分流。窗口只取段内（_seg_fidx0 之后），
                # 尺子 = max(段内肩宽中位, 0.3×躯干长中位)，与 features
                # 同一把尺，近/远/侧身可比。
                # v8.9：肩 y 行程护栏只拦 squat。开合跳的判别信号是手臂过顶 +
                # 双腿开合，肩中心几乎不上下移动（1941 实测 P2 开合跳段行程
                # 0.27 尺子、P1 0.44，均 <0.5）→ 旧版把 jj 一并拦成 uncertain
                # （57.0s / 89.8s P2 开合跳失败）。jj 的腿证据由 legs-unseen
                # 护栏管（腿不可见仍拒判），不再要求躯干竖直行程。
                if (SHCY_GUARD
                        and isinstance(self.last_pred[0], int)
                        and self._names[self.last_pred[0]] == "squat"):
                    hs = [h for h in self._shcy_hist
                          if h[0] >= self._seg_fidx0]
                    if len(hs) < 5:
                        # 段内样本太少（肩刚出现）→ 退回尾部窗口兜底
                        hs = list(self._shcy_hist)[-(2 * n + 12):]
                    if len(hs) >= 5:
                        ys = np.array([h[1] for h in hs], dtype=np.float32)
                        y_rng = float(np.percentile(ys, 90)
                                      - np.percentile(ys, 10))
                        ruler = float(np.median([h[2] for h in hs]))
                        tors = [h[3] for h in hs if h[3] is not None]
                        if tors:
                            ruler = max(ruler, 0.3 * float(np.median(tors)))
                        travel_sw = y_rng / max(ruler, 1e-4)
                        if travel_sw < SHOULDER_TRIP_MIN_SW:
                            # v8.4：拒判 → 上肢池分流（闭集任务重定义）
                            self._reject_or_route(seg, prob, ankle_bad,
                                                  "torso-still", wtrip)
                # 上肢运动护栏（第四层，v8.6）：判 curl/press/arms 但腕
                # 相对肩膀根本没动 → 这个判定没有观测证据 → 拒判。12/10
                # 实测：91/116 段"人没动"却 92% 被硬判成具体动作，其中
                # curl 占 54%（分流兜底把它变成了垃圾桶类）。
                if (ARMS_GUARD
                        and isinstance(self.last_pred[0], int)
                        and self._names[self.last_pred[0]] in ARM_ACTS
                        and wtrip is not None and wtrip < ARMS_TRIP_MIN):
                    self.last_pred = ("uncertain", prob)
                    self.guard_reason = "arms-still"
                # v8.10 过头直臂举 vs 肩推：肘周期判据（用户要求 B）。
                # 肩推 = "屈肘在肩侧 → 向上推直 → 收回"，段内必有屈肘帧
                # （训练 72 条 shoulder_press 的 min 肘角 max=61°）；
                # arms_raised 是直臂举/平举，min 肘角 ≥148°。判了 press 但
                # 段内从没屈过肘 → 实为直臂举过头/直臂平举 → 改判 arms_raised。
                if (ELBOW_RULE
                        and isinstance(self.last_pred[0], int)
                        and self._names[self.last_pred[0]] == "shoulder_press"):
                    emin = elbow_min_angle(np.stack(seg))
                    if emin is not None and emin > ELBOW_BENT_MAX:
                        self.last_pred = (NAME2IDX["arms_raised"], float(prob))
                        self.guard_reason = "elbow-straight"
                # v8.11 肩推 vs 弯举：判 press 但段内没有"直臂过头"帧（肘>120°
                # 且腕高于肩 0.4 尺子）→ 不是肩推，是手举到肩/脸侧的弯举 →
                # 改判 biceps_curl（训练 72 条 press 71 条有≥2 过头帧，curl
                # 64 条全 0；1941 的 5 个误判段抽原帧确认均为弯举）。
                if (PRESS_OVERHEAD_RULE
                        and isinstance(self.last_pred[0], int)
                        and self._names[self.last_pred[0]] == "shoulder_press"):
                    oh = overhead_bent_frames(np.stack(seg))
                    if oh < PRESS_OVERHEAD_MIN:
                        self.last_pred = (NAME2IDX["biceps_curl"], float(prob))
                        self.guard_reason = "press-no-overhead"
                self._announce(reason)
                if self._debug_sink is not None:
                    self._debug_sink(self.pid, np.stack(seg), self.last_pred,
                                     idx, prob, ankle_bad, self.seg_merged)
        self.seg, self.stream_pred, self.since_stream, self.tail = [], None, 0, []
        self.ankle_bad_cnt = 0
        self.seg_merged = False
        self.fill_cnt = 0
        self.legs_fresh_cnt = 0

    def flush(self):
        """流结束时强制终判未完的段（模拟器用；实时摄像头流永不结束）。

        录像结尾常常没有攒够 CALM_N 个静止帧，段停在"收集中"——
        离线重放若不强制终判会丢掉每个视频的最后一段（实测：
        全量回归从 242 段掉到 122 段，就是这个原因）。
        """
        if self.seg:
            self._finalize("flush")

    def feed(self, frame_idx, keypoints):
        """喂这一帧该人的关键点。状态更新在 self，渲染由 render() 读。"""
        self.kps_draw = keypoints          # 兜底：下面若 early return 也用原始点画
        kconf = {k["name"]: k.get("conf", 0.0) for k in keypoints}
        raw_pos = {k["name"]: (float(k["x"]), float(k["y"])) for k in keypoints}
        self.wrist_ok = min(kconf.get("left_wrist", 0.0),
                            kconf.get("right_wrist", 0.0)) >= WRIST_CONF_THR
        self.ankle_ok = min(kconf.get("left_ankle", 0.0),
                            kconf.get("right_ankle", 0.0)) >= ANKLE_CONF_THR
        wys = [k["y"] for k in keypoints if "wrist" in k["name"]]
        self.wrist_edge = bool(wys) and min(wys) < WRIST_EDGE_MARGIN
        # 肩 y 行程护栏的原始观测：必须在补全【前】取（hold 补出来的
        # 值会把静止坐姿"钉"得像真人下蹲轨迹的镜像）。记录 (帧号, 肩中y,
        # 肩宽, 躯干长或None)：后两项给 v8.7 的"体尺归一化行程"当尺子。
        sh_pts = [k for k in keypoints if "shoulder" in k["name"]
                  and float(k.get("conf", 0.0)) >= 0.25]
        if len(sh_pts) == 2:
            sh_y = sum(float(k["y"]) for k in sh_pts) / 2.0
            sw_raw = float(np.hypot(sh_pts[1]["x"] - sh_pts[0]["x"],
                                    sh_pts[1]["y"] - sh_pts[0]["y"]))
            torso_raw = None
            hip_pts = [k for k in keypoints if "hip" in k["name"]
                       and float(k.get("conf", 0.0)) >= 0.3]
            if len(hip_pts) == 2:
                hcx = sum(float(k["x"]) for k in hip_pts) / 2.0
                hcy = sum(float(k["y"]) for k in hip_pts) / 2.0
                scx = sum(float(k["x"]) for k in sh_pts) / 2.0
                torso_raw = float(np.hypot(hcx - scx, hcy - sh_y))
            self._shcy_hist.append((frame_idx, sh_y, sw_raw, torso_raw))
        # 上肢运动护栏的原始观测（同样在补全前）：左右各自的腕-肩竖直
        # 相对量。只在腕/肩本身可信时记录——补全值会把腕钉住 → 真动作
        # 假"静止"。
        wrel = arm_rel(keypoints)
        if wrel is not None:
            self._wrel_hist.append((frame_idx, wrel[0], wrel[1]))

        # 主动补全（任务1）：低置信点 hold 最近高置信位置。
        # 门控用的 wrist_ok / ankle_ok 已在上方按【原始 conf】算好，
        # 显示与 ankle_bad 统计保持诚实（[legs off] 该提示照样提示）。
        if KPT_FILL:
            keypoints, n_filled, self.wrist_filled = \
                self._complete_keypoints(keypoints, frame_idx)
            self.kps_draw = keypoints      # 画补全后的（推断点带 inferred 标记）
            if self.seg:
                self.fill_cnt += n_filled
        else:
            self.wrist_filled = False

        # 腕点硬门控（按补全后的 conf）：腕"看不见且无可 hold 的历史"
        # 才拒判清段。间歇性丢一两帧（YOLO conf 抖动）原来会整段报废，
        # 现在被补全兜住，段继续收集；真出画仍拒绝预测。
        kc2 = {k["name"]: k.get("conf", 0.0) for k in keypoints}
        if min(kc2.get("left_wrist", 0.0),
               kc2.get("right_wrist", 0.0)) < WRIST_CONF_THR:
            self.hard_reset()
            return
        if frame_idx % FRAME_SKIP != 0:
            return
        f = compute_features(keypoints)
        if f is None:
            return
        self.ff_idx += 1          # 已产出特征帧计数（播报间隔按它算）

        if self.prev_f is not None:
            self.buf.append(float(np.linalg.norm(f - self.prev_f)))
        m_avg = sum(self.buf) / len(self.buf) if self.buf else 0.0

        if self.seg:
            if not self.ankle_ok:
                self.ankle_bad_cnt += 1
            # 腿部判据护栏统计（v8.7 加固）：本特征帧是否有"可信的腿观测"。
            # fresh = 膝/踝 原始 conf ≥ 0.25 且【不在画面边缘 3% 内】——
            # 钉在边界上的点（y≈1.0，conf 0.3~0.5）是 YOLO 的边缘猜测，
            # 不是观测（1941 近处那人膝 y≈0.97~1.0、踝 y=1.0 conf 0.01
            # 却被旧判据当成"腿有观测"）。不再把髋算进来：髋在肩正下方，
            # 半身入镜时恒可见，证明不了腿几何。
            leg_fresh = False
            for nm in ("left_knee", "right_knee", "left_ankle", "right_ankle"):
                if float(kconf.get(nm, 0.0)) >= 0.25:
                    px, py = raw_pos.get(nm, (0.0, 0.0))
                    if (LEG_KP_BORDER <= px <= 1.0 - LEG_KP_BORDER
                            and LEG_KP_BORDER <= py <= 1.0 - LEG_KP_BORDER):
                        leg_fresh = True
                        break
            if leg_fresh:
                self.legs_fresh_cnt += 1
            self.seg.append(f)
            self.since_stream += 1
            # 流式：段够长后每新增 3 帧就预测一次，边做边出结果
            if len(self.seg) >= STREAM_MIN and self.since_stream >= STREAM_EVERY:
                r = self._predict_seg(np.stack(self.seg))
                if r is not None:
                    self.stream_pred = r
                self.since_stream = 0
            if m_avg < CALM_THR:
                self.calm += 1
            else:
                self.calm = 0
            if self.calm >= CALM_N or len(self.seg) >= MAX_SEG:
                # 区分"停稳"与"到时长上限被强制切"——后者是持续动作
                # 的碎片，播报层要合并（v8.6 重复播报抑制）
                why = "calm" if self.calm >= CALM_N else "maxseg"
                self._finalize(why)
                self.calm, self.prev_f = 0, None
                self._update_rest(f)       # v8.11：终判帧起算静止回落
                return
        elif self.prev_f is not None and self.buf and m_avg >= START_THR:
            # 救援合并：0.9s 内动作又继续 = 停顿被 CALM 误切开，
            # 接起来重判。前提（ended_standing）：上一段结束时
            # 人还停在动作姿态（腕没垂下/腿还折叠）——如果已经
            # 站回收势，说明上个动作做完了，这段是【新动作】，
            # 缝合只会产出杂交垃圾（2026-12-03 交替测试全灭的根因）。
            if self.done_seg and len(self.tail) <= MERGE_GAP and \
                    not ended_standing(self.done_seg):
                self.seg = self.done_seg + self.tail + [f]
                self.seg_merged = True
                # 合并段：窗口起点沿用原段（_seg_fidx0 不动）
            else:
                self.seg = [self.prev_f, f]   # 新动作，带上上一帧当上下文
                self.seg_merged = False
                self._seg_fidx0 = frame_idx   # 新段：行程窗口从这里起算
            self.done_seg, self.tail = [], []
            self.calm, self.since_stream = 0, 0
        elif self.done_seg:
            # 终判后的安静帧攒着，合并时才能无缝接上
            self.tail.append(f)
            if len(self.tail) > 40:           # 安静太久，放弃合并
                self.done_seg, self.tail = [], []
        self._update_rest(f)                  # v8.11：静止回落计数（显示层）
        self.prev_f = f

    def render(self):
        """当前该显示什么。返回 (text, color, prob)。

        v8.11 显示优先级：
          腕门控红提示 → 段进行中（流式中间结果 / listening）→ 静止回落
          standing → 上一段终判（锁定）→ 默认 STANDING。
        旧版把 last_pred 放在 stream_pred 之前：第一段判定出来后，后面每次
        做动作全过程都只显示上一段旧标签（0:30 垂手站立还挂 press 98%、
        1:24 举臂却显示 standing 81% 都是这个原因）。实时约定本来就是
        "动作开始后 ~0.6s 出中间结果"，这里恢复成文档行为。
        """
        names = self._names
        if not self.wrist_ok and not self.wrist_filled:
            return "LOW CONF: wrists hidden -- step back", (0, 0, 255), None
        if self.seg:
            if self.stream_pred is not None:
                idx, prob = self.stream_pred
                text = names[idx] if idx < len(names) else f"class{idx}"
                text += "  (ongoing)"
                return text, (0, 180, 255), prob
            return f"listening... ({len(self.seg)} frames)", (0, 180, 255), None
        if self.rest_stand:
            return "STANDING (no action)", (0, 200, 0), None
        if self.last_pred is not None:
            if self.last_pred[0] == "uncertain":
                text = "uncertain -- retry the move"
                if self.guard_reason == "legs-unseen":
                    text = "uncertain -- legs not visible (step back)"
                elif self.guard_reason == "torso-still":
                    text = "uncertain -- no body movement detected"
                elif self.guard_reason == "arms-still":
                    text = "uncertain -- arms did not move"
                elif self.guard_reason == "pool-fail":
                    text = "uncertain -- no recognized action"
                return text, (0, 140, 255), self.last_pred[1]
            idx, prob = self.last_pred
            text = names[idx] if idx < len(names) else f"class{idx}"
            color = COLORS[idx % len(COLORS)] if idx < len(COLORS) else (0, 255, 0)
            if names[idx] == "standing":
                text = "STANDING (no action)"
            return text, color, prob
        return "STANDING (no action)", (0, 200, 0), None


def load_classes(model_name):
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH) as f:
            info = json.load(f)
        return info["classes"], int(info.get("seq_len", 24))
    print(f"[警告] 没有 {CLASSES_PATH}，用 actions.py 的默认类别表")
    return list(NAMES), 24


def load_predictor(which, n_cls, gate=None):
    """统一接口：predict(window) -> (类别下标, 概率)。

    返回的 predict 函数可带属性 `_gate_impl`（= GatedMissingFusion 实例，仅
    --model missing 且 gate 非 None 时存在），主循环据此读双警示/路由诊断。

    RF 把窗口拍扁成 (1, 24*36)；LSTM 保留 (1, 24, 36)——
    输入口径的差异封在这里，主循环完全一致。
    "both" = RF 与 LSTM 概率取平均（融合）：RF 靠单特征阈值切分、
    对输入抖动天然鲁棒但不懂顺序；LSTM 懂时序但小数据上偏脆。
    2026-12-02 实测（离线 live 路径回归）：单独 LSTM 把深蹲判成
    开合跳/弯举（过拟合+只取终态），融合后与 RF 持平且置信度更稳。
    """
    import joblib
    clf = None
    if which in ("rf", "both"):
        clf = joblib.load(MODEL_PATH)
    net = None
    if which in ("lstm", "both"):
        import torch
        from train_lstm import LSTMClassifier
        ckpt = torch.load(LSTM_PATH, map_location="cpu", weights_only=False)
        net = LSTMClassifier(input_dim=ckpt["input_dim"], hidden=ckpt["hidden"],
                             num_classes=ckpt.get("num_classes", n_cls),
                             num_layers=ckpt.get("num_layers", 1))
        net.load_state_dict(ckpt["state_dict"])
        net.eval()

    if which == "missing":
        # A2.4：RF(A2.2) + LSTM+mask(A2.3)，按窗口缺失比例自适应加权
        # A2.6（gate 非 None）：再加画质门控路由 + 双警示包装
        if gate is not None:
            from quality_gate_live import GatedMissingFusion
            g = GatedMissingFusion(gate)

            def predict(w, _g=g):
                return _g.predict(w)

            predict._gate_impl = g
            return predict, g.model_name
        from fusion_missing import load_missing_aware_predictor
        return load_missing_aware_predictor()
    if which == "lstm":
        def predict(w):
            with torch.no_grad():
                x = torch.from_numpy(w.astype(np.float32)).unsqueeze(0)
                p = torch.softmax(net(x), dim=1)[0].numpy()
            return int(p.argmax()), float(p.max())

        return predict, "LSTM"

    if which == "both":
        def predict(w):
            p1 = clf.predict_proba(w.reshape(1, -1))[0]
            with torch.no_grad():
                x = torch.from_numpy(w.astype(np.float32)).unsqueeze(0)
                p2 = torch.softmax(net(x), dim=1)[0].numpy()
            p = (p1 + p2) / 2.0
            return int(p.argmax()), float(p.max())

        return predict, "RF+LSTM"

    def predict(w):
        p = clf.predict_proba(w.reshape(1, -1))[0]
        return int(p.argmax()), float(p.max())

    return predict, "RF"


def person_label_pos(kps, frame_shape):
    """该人头顶的标签位置（像素）：骨架包围盒左上角上方一点。"""
    H, W = frame_shape[:2]
    xs = [k["x"] for k in kps if -0.1 <= k["x"] <= 1.1]
    ys = [k["y"] for k in kps if -0.1 <= k["y"] <= 1.1]
    if not xs or not ys:
        return 10, 30
    return int(min(xs) * W), max(14, int(min(ys) * H) - 10)


def mean_kpt_conf(keypoints):
    return float(np.mean([k.get("conf", 0.0) for k in keypoints]))


# ---- v8.9 骨架几何体检（防 YOLO 在高置信下的"乱飞/手臂折叠"）----
# 2026-12-15 复核 1941 逐个时间点确认：现有 hold 只补膝/踝（229 个补全帧里
# 肘 1 次、腕 0 次），画面里看到的"骨骼乱飞/手臂扭曲"全部是 YOLO 原始输出
# 的几何错误（conf 0.9+ 但位置崩了）：
#   · 17.3–17.4s P2 肩宽 0.32→0.13→0.05（检测把人缩成一小团，关键点飞向 P1）
#   · 22.5s / 83.3s / 88.6s / 110.0–110.3s / 117.0s / 126.5–127.5s 同类突变
#   · 77.2–78.0s P2 右上臂/前臂 0.33~0.40 肩宽（正常 P5≈0.64 / P95≈0.93；
#     被 P1 伸过来的手臂干扰，肘和腕都塌到肩旁边）
# 体检（每 pid 维护 参考肩宽 / 躯干中点 / 上次可信整副骨架）：
#   ① 当前肩宽 / 参考肩宽 超出 [SW_LO, SW_HI] → 不信
#   ② 躯干中点一帧位移 > POS_JUMP（y 归一化单位）→ 不信
#   ③ 上臂或前臂长度 / 肩宽 超出 UPPER/FORE 范围 → 不信
# 不信的帧用【上次可信整副骨架】顶替（标 inferred，渲染端画橙色），连续
# 顶替 ≤ SANITY_MAX_HOLD 帧（12.4fps≈0.5s）后放行原始点——不无限 hold。
# v8.11：释放确认（防遮挡抖动导致的橙/绿逐帧闪烁）——已进入顶替状态时，
# 恢复实测要连续 SANITY_RELEASE_CLEAN 帧几何正常才切回（中间那帧继续用
# 上一副骨架），避免"正常/异常"逐帧交替把骨架来回拉跳。
# 只用几何，不需要训练数据、不改模型。KP_SANITY=0 关闭。
SANITY = os.environ.get("KP_SANITY", "1") != "0"
SANITY_MAX_HOLD = 6
SANITY_RELEASE_CLEAN = int(os.environ.get("KP_RELEASE_CLEAN", "1"))
SANITY_SW_LO, SANITY_SW_HI = 0.60, 1.60
SANITY_POS_JUMP = 0.10
SANITY_UPPER = (0.42, 1.25)
SANITY_FORE = (0.33, 1.15)


class KeypointGuard:
    """逐 pid 的骨架几何体检 + 坏帧临时顶替（见上方注释）。"""

    def __init__(self):
        self._st = {}
        self.n_held = 0

    @staticmethod
    def _d(kps):
        return {k["name"]: k for k in kps}

    def apply(self, pid, keypoints, aspect=1.0):
        """返回 (要喂给状态机的关键点, 是否为顶替帧)。"""
        if not SANITY:
            return keypoints, False
        d = self._d(keypoints)
        ls, rs = d.get("left_shoulder"), d.get("right_shoulder")
        if ls is None or rs is None:
            return keypoints, False
        sw = float(np.hypot((rs["x"] - ls["x"]) * aspect,
                            rs["y"] - ls["y"]))
        mx = (ls["x"] + rs["x"]) / 2.0 * aspect
        my = (ls["y"] + rs["y"]) / 2.0
        st = self._st.get(pid)
        reasons = []
        if sw < 1e-3:
            reasons.append("sw0")
        if st is not None and sw >= 1e-3:
            if sw < SANITY_SW_LO * st["sw"] or sw > SANITY_SW_HI * st["sw"]:
                reasons.append("sw")
            if np.hypot(mx - st["mx"], my - st["my"]) > SANITY_POS_JUMP:
                reasons.append("pos")
            for side, sh in (("left", ls), ("right", rs)):
                el = d.get(side + "_elbow")
                wr = d.get(side + "_wrist")
                if el is None or wr is None:
                    continue
                if (float(sh.get("conf", 0.0)) >= 0.5
                        and float(el.get("conf", 0.0)) >= 0.5):
                    u = float(np.hypot((el["x"] - sh["x"]) * aspect,
                                       el["y"] - sh["y"])) / max(sw, 1e-6)
                    if u < SANITY_UPPER[0] or u > SANITY_UPPER[1]:
                        reasons.append(side + "_u")
                if (float(el.get("conf", 0.0)) >= 0.5
                        and float(wr.get("conf", 0.0)) >= 0.5):
                    f = float(np.hypot((wr["x"] - el["x"]) * aspect,
                                       wr["y"] - el["y"])) / max(sw, 1e-6)
                    if f < SANITY_FORE[0] or f > SANITY_FORE[1]:
                        reasons.append(side + "_f")
        if reasons:
            if st is not None and st["hold"] < SANITY_MAX_HOLD:
                st["hold"] += 1
                st["clean"] = 0
                self.n_held += 1
                return [dict(k, inferred=True) for k in st["kps"]], True
            if st is not None:
                st["hold"] += 1
                st["clean"] = 0
            return keypoints, False
        # 可信帧：若刚在顶替中（v8.11 释放确认），先继续顶替一帧等确认
        if (st is not None and 0 < st["hold"] < SANITY_MAX_HOLD
                and st.get("clean", 0) < SANITY_RELEASE_CLEAN - 1):
            st["clean"] = st.get("clean", 0) + 1
            st["hold"] += 1
            self.n_held += 1
            return [dict(k, inferred=True) for k in st["kps"]], True
        # 可信帧：更新参考
        if st is None:
            self._st[pid] = {"sw": sw, "mx": mx, "my": my,
                             "kps": [dict(k) for k in keypoints], "hold": 0,
                             "clean": 0}
        else:
            st["sw"] = 0.85 * st["sw"] + 0.15 * sw
            st["mx"], st["my"] = mx, my
            st["kps"] = [dict(k) for k in keypoints]
            st["hold"] = 0
            st["clean"] = 0
        return keypoints, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["both", "rf", "lstm", "missing"],
                    default="both")
    ap.add_argument("--debug", action="store_true",
                    help="把每个终判段的特征/判定落盘 npz（离线分析 live 误判用）")
    ap.add_argument("--no-gate", action="store_true",
                    help="A2.6：--model missing 默认带画质门控路由+双警示；加此开关退回 A2.4")
    args = ap.parse_args()

    if args.model in ("lstm", "both") and not os.path.exists(LSTM_PATH):
        print("[错误] 没有 LSTM 模型，先跑 train_lstm.py")
        return
    if args.model in ("rf", "both") and not os.path.exists(MODEL_PATH):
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
    if upper_predict is not None:
        print("[加载] 上半身专用头（v8.10，腿不可见输入域；5 类上肢+standing）")
    else:
        print("[提示] 未找到 upper_* 模型文件 → 腿不可见时回退主模型 mask_lower")

    print(f"[加载] {model_name}，{len(classes)} 类：{', '.join(classes)}")
    print(f"[加载] 窗口 {seq_len} 帧，约 {seq_len * FRAME_SKIP / 30.0:.1f} 秒延迟")
    backend = make_backend("yolo", model_path=YOLO_PATH)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("[错误] 摄像头打不开（检查 macOS 隐私设置）")
        return

    kp_guard = KeypointGuard()
    carry = PersonCarry()                   # v8.11 漏检接力（只影响显示）
    trackers = {}                            # person_id -> PersonTracker
    frame_idx = 0
    t_prev, fps = time.time(), 0.0
    debug_log = []                           # --debug：终判段记录（离线分析用）

    def debug_sink(pid, F, verdict, raw_idx, prob, ankle_bad, merged):
        debug_log.append({"pid": pid, "F": F, "verdict": verdict,
                          "prob": float(prob), "merged": bool(merged),
                          "raw": names[raw_idx] if raw_idx < len(names) else f"class{raw_idx}",
                          "ankle_bad": ankle_bad})

    print(f"[提示] 多人模式（上限 {MAX_PERSONS} 人），每人独立识别、头顶显示各自的判定；")
    print("        站着不动=STANDING；动作开始后 ~0.6s 即出中间结果；停稳 ~0.7s 锁定。")
    print("        动作中停一下会自动接上重判；换动作前正常站直收手即可。")
    print("        腿出画时上肢动作照常识别；深蹲/开合跳请退到全身入镜。按 q 退出")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % 10 == 0:
            fps = 10.0 / max(time.time() - t_prev, 1e-6)
            t_prev = time.time()

        if gate is not None:
            gate.push_frame(frame)      # A2.6：YOLO 之前看原始输入画质（≈1ms）

        people = backend.process_frame(frame)

        # 幽灵过滤（2026-12-07）：半遮挡的人被反复分配新 ID、以及背景
        # 误检（仅肩可见的"人"）会造成 "persons: 3"（实际 2 人）和
        # ID 频繁生灭。平均关键点 conf 低于 GHOST_CONF_MIN 的检测
        # 不进入跟踪与人数统计（正常距离的真人 mean ≥ 0.5，不受影响）。
        # v8.11：跟踪中的人放宽点数门槛（known）；漏检时用 PersonCarry
        # 接力显示最近骨架（橙色 inferred，最长 CARRY_MAX 帧）。
        people = [p for p in people if not is_ghost(p["keypoints"])]
        # 5 人上限：按平均关键点置信度取前 5（导师建议的上限）
        if len(people) > MAX_PERSONS:
            people = sorted(people, key=lambda p: mean_kpt_conf(p["keypoints"]),
                            reverse=True)[:MAX_PERSONS]
        people, carried = carry.update(people, set(trackers))

        if not people and not carried:
            top_text, top_color = "no person", (200, 200, 200)
            # 画面完全没人：所有状态机重置（与单人版同语义）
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
                    trackers[pid] = PersonTracker(pid, predict, seq_len, names,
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
                    # A2.6：feed 里若发生了融合预测 → 把该次的可信度低标志
                    # 挂到这个人身上（HUD 标签显示 [low confidence]）
                    if gate_impl.calls != c0:
                        tr.conf_low = bool(gate_impl.last
                                           and gate_impl.last["conf_low"])
                    elif tr.guard_reason in ("routed-upper-head", "routed-upper"):
                        tr.conf_low = False   # 专用头输出不在 A2.6 校准范围
                # 画【补全后】的骨架（feed 里更新）：绿=实测、橙=hold 推断。
                # 先 feed 再画，否则拿到的是上一帧的点。
                frame = draw_skeleton(
                    frame, tr.kps_draw if tr.kps_draw else person["keypoints"])

                # 每人头顶一行判定标签
                text, color, prob = tr.render()
                conf_txt = f"  {prob * 100:.0f}%" if prob is not None else ""
                if gate_impl is not None and tr.conf_low and prob is not None:
                    text += "  [low confidence]"
                if not tr.ankle_ok:
                    text += "  [legs off]"
                if tr.wrist_filled:
                    text += "  [wrists held]"
                if tr.wrist_edge:
                    text += "  [wrists at TOP edge!]"
                if tr.repeat_cnt:
                    # 重复播报抑制（v8.6）：同一动作被 MAX_SEG 切碎/回声
                    # 多次时不重刷标签，只累加计数
                    text += f"  (x{tr.repeat_cnt + 1})"
                x, y = person_label_pos(person["keypoints"], frame.shape)
                cv2.putText(frame, f"P{pid} {text}{conf_txt}", (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
            # v8.11 整副骨架接力（橙色 inferred）：漏检出但仍在跟踪的人
            for pid, kps_c, miss_c in carried:
                tr = trackers.get(pid)
                if tr is None:
                    continue
                frame = draw_skeleton(frame, kps_c)
                text, color, prob = tr.render()
                conf_txt = f"  {prob * 100:.0f}%" if prob is not None else ""
                x, y = person_label_pos(kps_c, frame.shape)
                cv2.putText(frame, f"P{pid} {text}{conf_txt}  [held]",
                            (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2,
                            cv2.LINE_AA)
            # 这一帧没出现的人：短暂遮挡不清状态，太久才销号
            for pid in [p for p in trackers if p not in seen]:
                trackers[pid].missed += 1
                if trackers[pid].missed > PersonTracker.MAX_MISSED:
                    del trackers[pid]
            top_text = f"persons: {len(people)}"
            if carried:
                top_text += f" (+{len(carried)} held)"
            top_color = (0, 200, 0) if people else (0, 165, 255)

        warn_txt = (gate.banner_text()
                    if gate is not None and gate.low else "")
        frame = put_text(frame, top_text, top_color,
                         f"({fps:.0f} fps) {model_name} multi-person",
                         warn=warn_txt)
        cv2.imshow(f"Live demo [{model_name}] (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if args.debug and debug_log:
        os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
        out = os.path.join(HERE, "results",
                           f"live_debug_{time.strftime('%Y%m%d_%H%M%S')}.npz")
        np.savez_compressed(out,
                            F=np.array([d["F"].astype(np.float32) for d in debug_log],
                                       dtype=object),
                            pid=np.array([d["pid"] for d in debug_log]),
                            verdict=np.array([str(d["verdict"]) for d in debug_log]),
                            prob=np.array([d["prob"] for d in debug_log]),
                            raw=np.array([str(d["raw"]) for d in debug_log]),
                            ankle_bad=np.array([d["ankle_bad"] for d in debug_log]))
        print(f"[debug] {len(debug_log)} 个终判段已存 → {out}")


def draw_quality_banner(frame, text, y0=52):
    """A2.6 画质警示横幅（全宽橙红条 + 黄字；空串不画，OpenCV 只能英文）。"""
    if not text:
        return frame
    H, W = frame.shape[:2]
    h = 28
    y1 = min(H, y0 + h)
    if y1 <= y0:
        return frame
    roi = frame[y0:y1]
    overlay = np.empty_like(roi)
    overlay[:] = (0, 0, 150)
    cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, roi)
    cv2.putText(frame, text, (16, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (0, 235, 255), 2, cv2.LINE_AA)
    return frame


def put_text(frame, label, color, right="", warn=""):
    """顶部半透明条：左=总状态，右=fps/模型名；warn 非空时条下方再画警示横幅。"""
    out = frame.copy()
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (out.shape[1], 52), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)
    cv2.putText(out, label, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv2.LINE_AA)
    if right:
        (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(out, right, (out.shape[1] - tw - 18, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)
    if warn:
        out = draw_quality_banner(out, warn, y0=52)
    return out


if __name__ == "__main__":
    main()
