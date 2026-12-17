# -*- coding: utf-8 -*-
"""
actions.py —— 动作标签的唯一真相（single source of truth）

== 为什么单独一个文件 ==
record / extract / train / train_lstm / live_demo 五个脚本都要知道
"有哪些动作、编号几、按键是哪个、显示什么颜色"。
以前这些信息散落在每个脚本里（train.py 里写死 ["standing","arms_raised"]），
加一个动作要改五处，必然改漏。现在只有这一处。

== 导师的要求对照 ==
导师原话："try to recognize at least eight or ten actions with one model train"
后又说 "at least five or seven, five, six, seven different actions"。
这里定 6 个（含 standing 静止类）——静止类必须留一个，否则模型见到
"什么都不做"时会硬猜成某个动作。

== 每个动作的镜头要求 ==
全部是"从静止开始 → 做到位 → 回静止"的完整一次动作（1 次 = 1 个样本）。
不要摆好姿势再按录制，那样录到的是 static pose——就是导师批评的那个问题。
"""

import numpy as np

# 顺序即类别编号（y 的取值），不要随便调换，调换会让旧 npz 的标签错位
ACTIONS = [
    {"name": "standing",       "key": "1", "zh": "站立静止", "hint": "双手自然下垂，站直不动（这是负样本/静止类）"},
    {"name": "arms_raised",    "key": "2", "zh": "双臂平举", "hint": "从下垂 -> 抬到与肩同高 -> 放下"},
    {"name": "squat",          "key": "3", "zh": "深蹲",     "hint": "站直 -> 屈膝下蹲至大腿近水平 -> 站起"},
    {"name": "biceps_curl",    "key": "4", "zh": "弯举",     "hint": "手臂下垂 -> 屈肘把拳头收到肩前 -> 放下"},
    {"name": "shoulder_press", "key": "5", "zh": "肩推",     "hint": "双手在肩侧 -> 向上推直到手臂伸直 -> 收回"},
    {"name": "jumping_jack",   "key": "6", "zh": "开合跳",   "hint": "并脚垂手 -> 跳开同时双手上举 -> 跳回"},
]

NAMES = [a["name"] for a in ACTIONS]
NAME2IDX = {a["name"]: i for i, a in enumerate(ACTIONS)}
KEY2IDX = {a["key"]: i for i, a in enumerate(ACTIONS)}
NUM_CLASSES = len(ACTIONS)

# OpenCV 用的是 BGR
COLORS = [
    (0, 255, 0),      # standing  绿
    (0, 165, 255),    # arms_raised 橙
    (255, 128, 0),    # squat 蓝
    (255, 0, 255),    # biceps_curl 品红
    (0, 255, 255),    # shoulder_press 黄
    (255, 255, 0),    # jumping_jack 青
]


# ---- 部分可见性（腿出画）增强 ----
# features.py 的 36 维布局：17 点 x (x,y) + 2 腕高。
# 膝(13,14)踝(15,16) 四点对应特征列 26~33；腿出画时这些列在推理端被置零
# （compute_features 对 conf<0.25 的点补 0）。
LEG_FEAT_COLS = slice(26, 34)

# 判别信息全在上肢/躯干的动作：训练时给它们加一份"腿不可见"的复制样本，
# 模型就学会了在这些类上容忍腿出画。深蹲/开合跳的判别全在腿上，
# 不做增强——腿出画时它们理应被拒判（uncertain）而不是硬猜。
UPPER_BODY_ONLY = ("standing", "arms_raised", "biceps_curl", "shoulder_press")


def mask_legs(X):
    """把 (..., 36) 特征的膝/踝列置零，模拟下半身出画（与推理端一致）。"""
    X = np.array(X, copy=True)
    X[..., LEG_FEAT_COLS] = 0.0
    return X


# ---- 关键点缺失补全增强（2026-12-03 导师任务1）----
# 探底实验（results/occlusion_probe.json，底部裁剪模拟腿出画）：
#   - 上肢类靠 mask_legs 增强扛住腿缺失（biceps_curl/shoulder_press 全档 100%）
#   - squat/jj 无增强 → 腿出画即崩（0/8，raw 就错：squat→curl/standing、
#     jj→shoulder_press）
#   - 裁 30% 时髋仍 ~100% 可见、squat 段髋Δy 1.4~4.2（standing≈0.3）
#     → 蹲深信号在髋上幸存；jj 膝可见率 0.83（腿张开位置高）
# 任务1给 squat/jj 补两份增强，与推理端两种补全形态一一对应：
#   hold_legs = 推理端"hold 最近可见位置"补全后的形态（live 常见路径：
#     人先全身入镜站好 → 走近导致腿出画 → 腿冻结在站立位）
#   mask_legs = 完全无腿信息形态（从头半身入镜，无历史可 hold）
LEG_FILL_ACTIONS = ("squat", "jumping_jack")


def hold_legs(X):
    """把膝/踝特征列冻结为序列首帧（站立）的值——与推理端
    _complete_keypoints 的 hold 补全同构：踝在深蹲里本来就几乎不动，
    hold 住≈真实；真实髋逼近冻结的腿 = 蹲的几何信号仍在。
    X: (T, 36) 或 (N, T, 36)。返回副本。"""
    X = np.array(X, copy=True)
    if X.ndim == 2:
        X[:, LEG_FEAT_COLS] = X[0, LEG_FEAT_COLS]
    else:
        X[:, :, LEG_FEAT_COLS] = X[:, 0, :][:, LEG_FEAT_COLS][:, None, :]
    return X


# ---- 裁剪拉伸（crop-stretch）增强 ----
# 探底实验的第二层根因：画面被裁掉底部 c 后，y 坐标按 1/(1-c) 重新
# 归一 → 所有关键点 y 特征整体拉伸（裁 30% → ×1.43）。实测（2026-12-03）：
#   squat mask/hold 样本 y×1.43 → 31/32 对跌到判 biceps_curl（p≈0.66），
#   与探底管线里 squat 的死法（raw=biceps_curl p 0.68~0.72）完全吻合；
#   jj 判类不变但置信度 0.94→0.79，被 HARD_CONF_MIN 拦成 uncertain。
# 两种真实遮挡形态都要覆盖：
#   真人贴镜头出画：无拉伸，腿置零/hold（纯 mask/hold 副本）
#   画面裁剪式遮挡（构图裁、数字变焦）：y 拉伸（crop_stretch 副本）
# y 列 = 17 个点的奇数列 + 两个腕相对高度列（34, 35）；x 不动。
CROP_STRETCH_RANGE = (1.0, 1.8)   # 对应裁掉 0% ~ 45% 底部


def crop_stretch(X, s):
    """所有 y 特征列 × s，模拟底部裁剪后的坐标重归一。返回副本。"""
    X = np.array(X, copy=True)
    X[..., 1:34:2] *= s
    X[..., 34:36] *= s
    return X


ANKLE_FEAT_COLS = slice(30, 34)   # 膝(26~29)留、踝(30~33)置零：半可见形态


def mask_ankles(X):
    """只置零踝、保留膝——"膝半可见 + 踝出画"的混合形态。

    探底实测（crop-after 实验）：裁 30% 时开合跳膝可见率 0.83
    （腿张开位置高）、踝 0——这是真实存在的中间形态，此前没有任何
    副本对应（裁 40% 膝踝全没反而全对，因为命中了 hold/置零变体）。
    X: (..., 36)。返回副本。
    """
    X = np.array(X, copy=True)
    X[..., ANKLE_FEAT_COLS] = 0.0
    return X


# ---- 髋缺失增强（2026-12-07 现场翻车根因修复）----
# 现场回放（replay_screen.npz）：双人挤近时一人踝 conf 0.01、膝 0.10、
# 髋 conf 均值 0.50 / P10 0.01——髋也半瞎。上肢类要能在"髋+腿全没"
# 时仍靠肩/肘/腕判类（现场弯举段判对 0.97~0.99 就是雏形）。
# squat/jj **不做**此增强：判别全在腿/髋上，全没了就该 uncertain
# （推理端护栏兜底，见 live_demo LEGS_FRESH_MIN），不能造新先验。
HIP_FEAT_COLS = slice(22, 26)     # 髋(11,12) 四列
NO_HIP_ACTIONS = ("standing", "arms_raised", "biceps_curl", "shoulder_press")


def mask_lower(X):
    """髋+膝+踝全部置零——"只剩上半身"形态（贴得极近时）。
    X: (..., 36)。返回副本。"""
    X = np.array(X, copy=True)
    X[..., HIP_FEAT_COLS] = 0.0
    X[..., LEG_FEAT_COLS] = 0.0
    return X


def swap_legs(X, rng):
    """把批内每个样本的膝/踝轨迹随机换成另一个样本的（幻觉腿）。

    腿出画时 YOLO 常给出"看着像腿、但和当前动作无关"的幻觉位置
    （conf 0.25~0.3 会进特征）。这份增强教模型：腿列的内容完全
    不可信时，只信躯干/手臂信号——对所有类一起做，防止某个类
    （squat）的腿缺失副本让模型把"任意遮挡输入"都归到该类。
    X: (N, T, 36)。返回副本。
    """
    X = np.array(X, copy=True)
    perm = rng.permutation(len(X))
    X[:, :, LEG_FEAT_COLS] = X[perm][:, :, LEG_FEAT_COLS]
    return X


# ---- 头顶出画（腕点被画面上边缘裁掉）增强 ----
# 2026-12-03 live 实测根因：全身模式下为塞下整个人要站远，肩推/平举/
# 开合跳把手举过头顶时腕点越出画面上缘。YOLO 会把出画腕钉死在边缘
# （y≈0）且置信度虚高——腕点门控失明，"举过头顶"的判别信号被压扁：
# 实测裁顶 24% 时腕高从 -3.5 塌到 -1.9，肩推 RF 概率 0.95→0.54，
# 误判为 jumping_jack / biceps_curl / uncertain（与用户实测三种死法一致）。
# 物理模型：腕被钉在边缘 = 特征空间里腕高被钳到一个常数 c。
# 训练时给"手会过头顶"的类加钳位副本，教模型认 clipped 版本。
# 注意 x 不钳：腕的横向位置 YOLO 仍估得大致正确。
WRIST_Y_COLS = (19, 21, 34, 35)          # 左右腕y + 左右腕相对高度
OVERHEAD_ACTIONS = ("arms_raised", "shoulder_press", "jumping_jack")


def clip_overhead(X, c, leg_scale=1.0):
    """模拟腕点出上画沿：腕高低于 c 的帧钳到 c（c 为负，如 -1.8）。

    X: (..., 36) 或单个 (36,)；leg_scale>1 模拟裁顶后腿相对肩宽
    被放大的几何畸变（实测膝踝和 13→16~20）。返回副本。
    """
    X = np.array(X, copy=True)
    for col in WRIST_Y_COLS:
        w = X[..., col]
        X[..., col] = np.where(w < c, c, w)
    if leg_scale != 1.0:
        X[..., LEG_FEAT_COLS] *= leg_scale
    return X


def label_from_filename(path):
    """从文件名抠出 (类别编号, 动作名)；不认识返回 (None, None)。

    约定：{动作名}_{三位编号}.mp4，例如 squat_007.mp4 / arms_raised_012.mp4
    """
    import os
    import re

    stem = os.path.splitext(os.path.basename(path))[0].lower()
    m = re.match(r"^([a-z_]+?)_\d+$", stem)
    if m and m.group(1) in NAME2IDX:
        return NAME2IDX[m.group(1)], m.group(1)
    if stem in NAME2IDX:
        return NAME2IDX[stem], stem
    # 兜底：文件名里含某个动作名（兼容 standing_01_copy 这种）
    cands = [n for n in NAMES if n in stem]
    if cands:
        n = max(cands, key=len)
        return NAME2IDX[n], n
    return None, None


def class_names(n=None):
    """训练/演示用的显示名。"""
    return NAMES[:n] if n else list(NAMES)


# ====================== 2026-12-15（v8.7）新增增强 ======================
# 起因：人工审计 12/10 双人录屏（P2 近处：头出画、大腿以下出画；P1 远处
# 全身）。模型在"头出画 + 腿出画、只剩肩/臂/躯干"的输入上表现差（P2 多次
# 误判/低置信）。这些增强只用【训练集已有的 300 条自录样本】做标签保持
# 变换——不引入任何测试录屏的帧（数据红线：12/10 录屏只用于评测）。
#
# 1) mask_head：头 5 点（鼻/双眼/双耳，特征列 0~9）置零 → 模拟头部出画。
# 2) mask_head_legs = mask_lower(mask_head(X))：头 + 髋腿全出画，只剩
#    肩/肘/腕/躯干 —— 正是 1941 里 P2（近处、头出画、腿出画）的可见形态。
# 3) mirror_lr：左右镜像（左右点名互换 + x 符号取反）——6 个动作都是
#    左右对称动作，镜像后标签不变，等于把训练样本翻倍、抹掉左右偏置。
# 4) proportion_jitter：各样本独立做轻微各向异性缩放（x/y 各自 ×0.94~1.06）
#    ——模拟不同体型 / 镜头透视（近大远小、低机位）下的骨架比例差异。
HEAD_FEAT_COLS = slice(0, 10)   # nose, left_eye, right_eye, left_ear, right_ear
_LR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10),
             (11, 12), (13, 14), (15, 16)]


def mask_head(X):
    """把头部 5 个点的 x,y 特征列置零。X: (..., 36)。返回副本。"""
    X = np.array(X, copy=True)
    X[..., HEAD_FEAT_COLS] = 0.0
    return X


def mirror_lr(X):
    """左右镜像：左右点互换、所有 x 取反（肩为中心 → x∈[-1,1] 反号）、
    左右腕相对高度互换。X: (..., 36)。返回副本。"""
    X = np.array(X, copy=True)
    orig = np.array(X, copy=True)
    X[..., 0] = -orig[..., 0]                      # nose x 取反
    for l, r in _LR_PAIRS:
        X[..., 2 * l] = -orig[..., 2 * r]          # 左点 = 镜像的右点
        X[..., 2 * l + 1] = orig[..., 2 * r + 1]
        X[..., 2 * r] = -orig[..., 2 * l]
        X[..., 2 * r + 1] = orig[..., 2 * l + 1]
    X[..., 34] = orig[..., 35]                     # 腕相对高度左右互换
    X[..., 35] = orig[..., 34]
    return X


def proportion_jitter(X, rng, lo=0.94, hi=1.06):
    """逐样本各向异性缩放：x 列 ×sx、y 列 ×sy（含两条腕相对高度列）。
    X: (N, T, 36) 或 (N, 36) 或 (36,)。返回副本。"""
    X = np.array(X, copy=True)
    n = X.shape[0] if X.ndim >= 2 else 1
    sx = rng.uniform(lo, hi, size=n).astype(np.float32)
    sy = rng.uniform(lo, hi, size=n).astype(np.float32)
    if X.ndim == 1:
        sx, sy = sx[0], sy[0]
    else:
        sx = sx.reshape((n,) + (1,) * (X.ndim - 1))
        sy = sy.reshape((n,) + (1,) * (X.ndim - 1))
    X[..., 0:34:2] *= sx
    X[..., 1:34:2] *= sy
    X[..., 34:36] *= sy
    return X


# ---- v8.8（2026-12-15 晚）新增：动作形态/比例域随机化（仍然只用现有 300 条自录样本）----
# 12-10 19:41 复核发现：训练 arms_raised = "侧平举到与肩同高"（腕横距 ~1.4 肩宽、
# 肘角 ~170°），而测试里做的是"手臂从体侧摆起、经侧平举一路举过头顶"（峰值腕在
# 肩上方 1.8~2.9 肩宽）。训练集里 0% 的 arms_raised 帧是过头直臂，头胳膊只有
# shoulder_press / jumping_jack 的屈肘推举形态 → 模型把过头的 arms_raised 判成
# shoulder_press / curl。这里不录任何新人视频：把现有 arms_raised 样本的肘/腕链
# 绕肩关节在画面平面内向上旋转 20°~85°，生成"侧平举 → 斜上举 → 过头直臂"的
# 连续形态补进训练集；同时全类加一档 y 向压缩（测试两人膝/髋 y 比训练短 ~20%，
# 属机位/镜头比例偏移）放大比例域覆盖。
def arms_arc(X, rng, theta_lo=20.0, theta_hi=85.0):
    """只对 arms_raised 类使用。把已抬起（横向展开）的肘/腕链绕肩关节向上旋转
    随机角度（20°~85°），生成从侧平举到过头直臂的中间形态。
    X: (N, T, 36) 特征（肩中为原点、肩宽为尺）。返回副本。"""
    X = np.array(X, copy=True)
    N, T = X.shape[0], X.shape[1]
    thetas = np.deg2rad(rng.uniform(theta_lo, theta_hi, size=N))
    sides = (("left", 5, 7, 9, 34), ("right", 6, 8, 10, 35))
    for n in range(N):
        th = float(thetas[n])
        for t in range(T):
            f = X[n, t]
            for _, sh_i, el_i, wr_i, wcol in sides:
                sx, sy = f[2 * sh_i], f[2 * sh_i + 1]
                ex, ey = f[2 * el_i], f[2 * el_i + 1]
                wx, wy = f[2 * wr_i], f[2 * wr_i + 1]
                if (sx == 0 and sy == 0) or (wx == 0 and wy == 0) or (ex == 0 and ey == 0):
                    continue
                dx = wx - sx
                dy = wy - sy
                # 只改"横向抬起"的帧（垂放的帧保持原样，避免把自然下垂也转起来）
                if abs(dx) < 0.7 or dy > 1.2:
                    continue
                delta = -th if dx > 0 else th   # 朝头顶方向（y 负方向）旋转
                c, s = np.cos(delta), np.sin(delta)
                for idx in (el_i, wr_i):
                    vx = f[2 * idx] - sx
                    vy = f[2 * idx + 1] - sy
                    f[2 * idx] = sx + vx * c - vy * s
                    f[2 * idx + 1] = sy + vx * s + vy * c
                f[wcol] = f[2 * wr_i + 1] - sy
    return X


def y_scale_jitter(X, rng, lo=0.78, hi=1.08):
    """全类 y 向压缩/拉伸：y 坐标列与两条腕相对高度列 ×[lo,hi]。
    模拟机位/镜头透视导致的躯干-腿相对比例差异（1941 两人膝/髋 y 比训练短 ~20%）。
    X: (N, T, 36) 或 (N, 36)。返回副本。"""
    X = np.array(X, copy=True)
    n = X.shape[0] if X.ndim >= 2 else 1
    sy = rng.uniform(lo, hi, size=n).astype(np.float32)
    if X.ndim == 1:
        sy = sy[0]
    else:
        sy = sy.reshape((n,) + (1,) * (X.ndim - 1))
    X[..., 1:34:2] *= sy
    X[..., 34:36] *= sy
    return X
