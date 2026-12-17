# -*- coding: utf-8 -*-
"""
train_lstm.py —— LSTM 多动作分类（导师指定的模型）

== 做什么 ==
读同一份 activity_data.npz → 保留 (24 帧, 36 维) 的时序结构 →
LSTM 多分类 → 和 train.py 的 RF 用【完全相同的切分】（同 seed、同 test 集）
→ 公平对比"拍扁当照片"和"逐帧读序列"的差别。

== 相对上一版的改动（对应导师意见）==
1. 多分类：num_classes 从数据里读，不再写死 2 类。
   导师："when you increase the number of actions ... maybe you should have
   to increase the number of layers"
2. num_layers 从 1 层 → 2 层（6 个动作比 2 个动作难，一层容量不够）。
3. 类别权重按实际出现的类计算，避免"某类 0 个样本 → 除零"。
4. 【2026-12-02 live 误判修复】时序抖动增强 + 验证集早停：
   旧版 400 epoch 全量训练把训练序列背死了——训练集里的样本换 live
   管线渲染（帧率/段边界略有不同）就以 p≈0.99 判错。现在每个 epoch
   重新生成一份"掐头尾 + 重采样 + 微噪声"的扰动副本一起训练（见
   temporal_jitter），并从 train 里切 20% 做验证集早停。

== 输入口径（答辩要能说清）==
一个样本 = 24 帧 × 36 维。24 帧 = 一次动作被均匀采样的 24 个瞬间
（≈1.6 秒 @15fps 有效帧率），不是 24 张随机照片——顺序就是信息本身。

== 运行 ==
.venv/bin/python activity_demo/train_lstm.py
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "sequences", "activity_data.npz")
MODEL_OUT = os.path.join(HERE, "models", "lstm_model.pt")
CLASSES_OUT = os.path.join(HERE, "models", "classes.json")
REPORT = os.path.join(HERE, "results", "train_report.md")

SEED = 42
TEST_SIZE = 0.25
EPOCHS = 600
PATIENCE = 120      # 早停：验证集 acc 连续这么多个 epoch 没提升就停
LR = 1e-3
HIDDEN = 64
LAYERS = 2      # 导师建议：动作多了层数要加
DROPOUT = 0.3


def temporal_jitter(X, y, classes, rng, noise_std=0.012):
    """每 epoch 重新生成一份"live 管线风格"的扰动副本（关键修复）。

    == 为什么需要它（2026-12-02 live 误判的根因）==
    训练管线和实时管线对同一个动作的"渲染"不完全一致：
      - extract：按视频真实 fps 算 skip，运动量裁剪边界由整段决定
      - live   ：FRAME_SKIP 固定 2，段边界由状态机 START/CALM 触发时机决定
    之前没做这个增强时，LSTM 400 epoch 把 300 个样本的精确 24 帧序列
    背了下来（squat_028 明明在训练集里，走 live 渲染就以 p=0.99 判成
    arms_raised）。RF 靠单特征阈值切分天然抗这种小扰动，所以没坏。
    解法就是把"渲染差异"做成数据增强喂给 LSTM：
      1) 随机掐头/掐尾 0~2 帧（模拟状态机触发时机不同）
      2) 重新均匀重采样回 24 帧（模拟有效帧率/段长不同）
      3) 微小高斯噪声（模拟 YOLO 关键点抖动）
    standing 不掐头尾——它的信息就是"静止"，掐了信息反而失真。
    """
    X = np.asarray(X, dtype=np.float32)
    N, T, D = X.shape
    out = np.empty_like(X)
    ub_idx = {i for i, c in enumerate(classes) if c in ("standing",)}
    for i in range(N):
        F = X[i]
        t0 = 0 if i in ub_idx or y[i] in ub_idx else int(rng.integers(0, 3))
        t1 = 0 if i in ub_idx or y[i] in ub_idx else int(rng.integers(0, 3))
        Fs = F[t0:T - t1] if (T - t1 - t0) >= 6 else F
        m = len(Fs)
        src = np.linspace(0, m - 1, T)
        lo = np.floor(src).astype(int)
        hi = np.minimum(lo + 1, m - 1)
        w = (src - lo)[:, None]
        out[i] = Fs[lo] * (1 - w) + Fs[hi] * w
    out += rng.normal(0.0, noise_std, out.shape).astype(np.float32)
    return out


class LSTMClassifier(nn.Module):
    """LSTM → 对整段输出做平均池化 → dropout → fc。

    == 为什么用平均池化而不是只取终态 h_n（2026-12-02 的教训）==
    旧版只拿最后一帧的 h_n 分类。所有动作的结尾都是"站着"，
    深蹲的判别信息（膝/踝位置变化）在序列中段，得靠 24 步递归
    一路"熬"到终态——数据只有 232 条时熬不住，于是深蹲被自信地
    判成 arms_raised。改成对全部 24 帧的隐状态取平均，每一帧
    看到的腿部姿态都直接参与最终表征，和 RF"每列特征都能切一刀"
    的鲁棒性对齐。实测：终态版 squat live 25/32 → 平均池化版修复。
    """

    def __init__(self, input_dim=36, hidden=64, num_classes=6,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # x: (batch, seq_len=24, feat=36)
        out, _ = self.lstm(x)              # (batch, 24, hidden)
        pooled = out.mean(dim=1)            # 整段轨迹的平均表征
        return self.fc(self.dropout(pooled))


def main():
    if not os.path.exists(DATA):
        print(f"[错误] 找不到 {DATA}，先跑 extract_keypoints.py")
        return

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    d = np.load(DATA, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    classes = [str(c) for c in d["classes"]] if "classes" in d else \
        [f"class{i}" for i in range(int(y.max()) + 1)]
    n_cls = len(classes)

    print(f"[数据] {len(y)} 个样本 ({X.shape[1]} 帧 x {X.shape[2]} 维)，{n_cls} 类")
    for i, c in enumerate(classes):
        print(f"  {c:<16s} {int((y == i).sum()):>3d}")

    # 与 train.py 完全相同的切分逻辑 → 同折、同 test 集，结果可直接对比
    present = int((np.bincount(y, minlength=n_cls) > 0).sum())
    n_test = min(max(present, int(len(y) * TEST_SIZE)), len(y) - present)
    tr, te = train_test_split(np.arange(len(y)), test_size=n_test,
                              random_state=SEED, stratify=y)

    X_tr = torch.from_numpy(X[tr])
    y_tr = torch.from_numpy(y[tr])
    X_te = torch.from_numpy(X[te])
    y_te = y[te]
    print(f"[切分] train={len(tr)}, test={len(te)}（与 RF 同折）")

    # ---- 部分可见性增强（2026-12-07 重构：全类对称化，与 RF 同款）----
    # 现场翻车教训（replay_screen 诊断）：旧版 hold_legs 副本只给 squat/jj
    # → LSTM 把"腿冻结/腿缺失"学成 squat 专属先验（现场一段判 squat 0.99，
    # 实际人在做上肢动作）。对称化：所有缺失形态 6 类等密度投放，
    # squat/jj 副本一份不砍（保遮挡探底），上肢类补齐到同密度。
    from actions import (OVERHEAD_ACTIONS, clip_overhead, hold_legs,
                         mask_legs, mask_ankles, mask_lower, crop_stretch,
                         swap_legs, CROP_STRETCH_RANGE, NO_HIP_ACTIONS,
                         mask_head, mirror_lr, proportion_jitter,
                         arms_arc, y_scale_jitter)
    rng_fill = np.random.RandomState(SEED)
    X_tr_seq = X[tr].astype(np.float32)
    n_tr = len(tr)
    s_all = rng_fill.uniform(*CROP_STRETCH_RANGE, size=n_tr).astype(np.float32)

    blocks = [
        ("hold 冻结版（推理端 hold 补全同构；旧版 squat 专属 → 全类对称）",
         hold_legs(X_tr_seq)),
        ("腿置零版（无历史可 hold）",
         mask_legs(X_tr_seq)),
        ("hold + y 拉伸（裁剪式遮挡）",
         crop_stretch(hold_legs(X_tr_seq), s_all[:, None, None])),
        ("置零 + y 拉伸（裁剪式遮挡）",
         crop_stretch(mask_legs(X_tr_seq), s_all[:, None, None])),
        ("膝留踝零（半可见形态）",
         mask_ankles(X_tr_seq)),
        ("幻觉腿（腿轨迹批内互换）",
         swap_legs(X_tr_seq, rng_fill).astype(np.float32)),
        # ---- v8.7（2026-12-15）新增：只对训练集 300 条自录样本做标签保持变换 ----
        ("头出画（头 5 点置零）",
         mask_head(X_tr_seq)),
        ("头出画 + 髋腿全没（只剩肩/臂/躯干）",
         mask_head(mask_lower(X_tr_seq))),
        ("左右镜像（左右点互换 + x 取反）",
         mirror_lr(X_tr_seq)),
        ("体型/透视比例抖动（x/y 各 ×0.94~1.06）",
         proportion_jitter(X_tr_seq, rng_fill)),
        # ---- v8.8（2026-12-15 晚）：全类 y 向比例域放大 ----
        ("y 向比例压缩/拉伸（×0.78~1.08，机位/镜头透视差异）",
         y_scale_jitter(X_tr_seq, rng_fill)),
    ]
    for desc, blk in blocks:
        X_tr = torch.cat([X_tr, torch.from_numpy(blk.astype(np.float32))])
        y_tr = torch.cat([y_tr, torch.from_numpy(y[tr])])
        print(f"[增强] {desc}: {n_tr} 个（全类）")

    # 髋+腿全没（"只剩上半身"）：只给上肢类 + standing（squat/jj 判别全在
    # 腿/髋，全没 = 该 uncertain，推理端护栏兜底，不造新先验）
    hip_rows = [i for i in tr if classes[y[i]] in NO_HIP_ACTIONS]
    if hip_rows:
        X_tr = torch.cat([X_tr, torch.from_numpy(
            mask_lower(X[hip_rows]).astype(np.float32))])
        y_tr = torch.cat([y_tr, torch.from_numpy(y[hip_rows])])
    print(f"[增强] 髋+腿全没副本 {len(hip_rows)} 个（上肢类+standing 专属）")

    # 头顶出画增强（与 RF 同款）：过头顶类 +2 份腕钳位副本，且每个
    # epoch 经 temporal_jitter 再抖一遍（双保险：既见过钳位形态，
    # 又见钳位+live 渲染差异的组合）。
    rng_aug = np.random.RandomState(SEED)
    clip_rows = [i for i in tr if classes[y[i]] in OVERHEAD_ACTIONS]
    Xc, yc = [], []
    for i in clip_rows:
        for _ in range(2):
            c = rng_aug.uniform(-2.2, -1.0)
            ls = rng_aug.uniform(1.0, 1.25)
            Xc.append(clip_overhead(X[i], c, leg_scale=ls).astype(np.float32))
            yc.append(y[i])
    if Xc:
        X_tr = torch.cat([X_tr, torch.from_numpy(np.stack(Xc))])
        y_tr = torch.cat([y_tr, torch.from_numpy(np.array(yc))])
    print(f"[增强] 头顶腕钳位复制样本 {len(yc)} 个（过头顶类 train 样本×2）")

    # v8.8：arms_raised 的"侧平举 → 斜上举 → 过头直臂"连续形态副本
    arc_rows = [i for i in tr if classes[y[i]] == "arms_raised"]
    if arc_rows:
        Xa = arms_arc(X[arc_rows].astype(np.float32), rng_fill).astype(np.float32)
        X_tr = torch.cat([X_tr, torch.from_numpy(Xa)])
        y_tr = torch.cat([y_tr, torch.from_numpy(y[arc_rows])])
    print(f"[增强] arms_raised 过头弧线副本 {len(arc_rows)} 个（arms_raised 专属）")

    # 验证集从 train 里再切 20%（分层），用于早停——防止 400+ epoch
    # 把训练序列"背下来"（发生过：训练集样本走 live 渲染反而判错）
    tr2, va = train_test_split(np.arange(len(y_tr)), test_size=0.2,
                               random_state=SEED, stratify=y_tr.numpy())
    X_fit, y_fit = X_tr[tr2], y_tr[tr2]
    X_va, y_va = X_tr[va], y_tr[va]
    X_fit_np, y_fit_np = X_fit.numpy(), y_fit.numpy()
    print(f"[切分] fit={len(y_fit)}, val={len(y_va)}（早停用），test={len(te)}（与 RF 同折）")

    model = LSTMClassifier(input_dim=X.shape[2], hidden=HIDDEN,
                           num_classes=n_cls, num_layers=LAYERS,
                           dropout=DROPOUT)

    # 多分类类别权重：只给出现过的类，避免除零
    counts = np.bincount(y_tr, minlength=n_cls).astype(np.float64)
    w = np.zeros(n_cls, dtype=np.float32)
    nz = counts > 0
    w[nz] = len(y_tr) / (nz.sum() * counts[nz])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w))
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    rng = np.random.default_rng(SEED)
    best_va_acc, best_state, no_improve = -1.0, None, 0

    model.train()
    for ep in range(1, EPOCHS + 1):
        # 每轮重新生成 live 风格扰动副本：想背也背不住（防过拟合的核心）
        jit = torch.from_numpy(
            temporal_jitter(X_fit_np, y_fit_np, classes, rng))
        opt.zero_grad()
        loss = criterion(model(torch.cat([X_fit, jit])), torch.cat([y_fit, y_fit]))
        loss.backward()
        opt.step()

        if ep == 1 or ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                va_acc = (model(X_va).argmax(1) == y_va).float().mean().item()
                tr_acc = (model(torch.cat([X_fit, jit])).argmax(1)
                          == torch.cat([y_fit, y_fit])).float().mean().item()
            model.train()
            if va_acc > best_va_acc + 1e-4:
                best_va_acc, no_improve = va_acc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 10
            if ep == 1 or ep % 50 == 0:
                print(f"  epoch {ep:3d}  loss={loss.item():.4f}  "
                      f"train_acc={tr_acc:.3f}  val_acc={va_acc:.3f}"
                      f"  (best={best_va_acc:.3f})")
            if no_improve >= PATIENCE:
                print(f"  [早停] epoch {ep}：{PATIENCE} 轮验证集无提升")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[恢复] 加载验证集最优权重 (val_acc={best_va_acc:.3f})")

    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(X_te), dim=1).numpy()
    pred = prob.argmax(1)
    acc = accuracy_score(y_te, pred)

    labels_present = sorted(set(y_te.tolist()) | set(pred.tolist()))
    names_present = [classes[i] for i in labels_present]
    cm = confusion_matrix(y_te, pred, labels=labels_present)
    report = classification_report(y_te, pred, labels=labels_present,
                                   target_names=names_present, zero_division=0)
    print(f"\n[结果] LSTM Accuracy = {acc:.3f}")
    print(report)

    torch.save({"state_dict": model.state_dict(),
                "input_dim": int(X.shape[2]),
                "hidden": HIDDEN,
                "num_layers": LAYERS,
                "num_classes": n_cls,
                "classes": classes,
                "seq_len": int(X.shape[1])}, MODEL_OUT)
    with open(CLASSES_OUT, "w") as f:
        json.dump({"classes": classes, "seq_len": int(X.shape[1]),
                   "feat_dim": int(X.shape[2])}, f, indent=2)

    with open(REPORT, "a") as f:
        f.write(f"\n\n## LSTM (supervisor-specified temporal model, v2)\n\n"
                f"- Same data, same split as RF (seed={SEED})\n"
                f"- Model: LSTM(input {X.shape[2]} -> hidden {HIDDEN}, "
                f"{LAYERS} layers) -> dropout -> fc({n_cls})\n"
                f"- Input: {X.shape[1]} frames sampled uniformly over one repetition\n"
                f"- Augmentation (2026-12-15): same symmetric blocks as RF "
                f"plus head-masked / head-masked+hip-leg-masked / left-right "
                f"mirrored / proportion-jittered copies of the training clips "
                f"(no frames from the 12-10 evaluation recordings)\n"
                f"- Training: per-epoch temporal-jitter augmentation "
                f"(random 0-2 frame head/tail trim + re-resample + Gaussian "
                f"noise 0.012) simulating the live-path rendering, plus "
                f"validation early-stopping (patience={PATIENCE})\n\n"
                f"Accuracy: **{acc:.3f}**\n\n```\n{report}\n```\n\n"
                f"Confusion matrix (rows=true, cols=pred), labels={names_present}:\n\n"
                f"```\n{cm}\n```\n")
    print(f"[保存] 模型 → {MODEL_OUT}\n[保存] 类别 → {CLASSES_OUT}\n[保存] 报告已追加 → {REPORT}")

    if acc < 0.8:
        print("\n[警告] LSTM 低于 0.8。数据量少时会抖（每类 30~50 次是底线）。")
    else:
        print("\n[通过] live_demo.py --model lstm 可用")


if __name__ == "__main__":
    main()
