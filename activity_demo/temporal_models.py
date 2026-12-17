# -*- coding: utf-8 -*-
"""
temporal_models.py —— A2.3：显式可见性 mask 的时序模型族（TCN / 小 Transformer / LSTM+mask）

== 为什么要做 ==
A2.2 证明「训练时模拟缺失」能把 LSTM/RF 的缺失鲁棒性拉起来，但模型本身
并不知道输入里哪个 0 是「真的坐标 0」、哪个 0 是「关节缺失」。A2.3 对比
非 LSTM 时序模型：把逐关节可见性 mask 显式喂进模型，并在池化/注意力里
屏蔽缺失帧，检验换架构 + 显式 mask 是否能进一步改善缺失条件下的表现。

== 输入约定 ==
X: (B, T=24, 36)。36 维布局同 features.py：17 关节 × (x, y) + 2 腕高列。
缺失约定同 features / missing_aug / eval_corruption：关节不可见 → 该关节
(x, y) 两列精确为 0（腕缺失时腕高列同步为 0）。因此
    joint_mask[b, t, j] = (|x| + |y| > 1e-6)
frame_mask = 该帧至少有一个关节可见（用于池化 / Transformer padding）。
模型实际输入 = concat([X(36), joint_mask(17)]) = 53 维；输出 logits (B, C)。

架构（hidden=64, dropout=0.3，参数量与 A2.2 LSTM 同量级，见 report）：
  - lstm_mask    : 2 层 LSTM(input 53 → hidden 64) → 帧级 mask 平均池化 → fc
                   （与 A2.2 LSTM 唯一差异：mask 输入 + mask 池化；消融对照）
  - tcn          : 输入投影 → 4 个残差块（kernel 3, dilation 1/2/4/8）
                   → mask 平均池化 → fc
  - transformer  : 线性投影 + 可学习位置编码 → 2 层 Encoder（nhead 4,
                   ffn 128, mask 作为 key_padding_mask）→ mask 平均池化 → fc
"""
import numpy as np
import torch
import torch.nn as nn

SEQ_LEN = 24
FEAT_DIM = 36
N_JOINTS = 17
MASK_DIM = N_JOINTS
INPUT_DIM = FEAT_DIM + MASK_DIM          # 53
ARCHS = ("lstm_mask", "tcn", "transformer")


def visibility_mask(x):
    """x: (B,T,36) -> (joint_mask (B,T,17) float, frame_mask (B,T) float)."""
    xy = x[..., :N_JOINTS * 2].reshape(*x.shape[:-1], N_JOINTS, 2)
    joint_mask = (xy.abs().sum(dim=-1) > 1e-6).float()
    frame_mask = (joint_mask.sum(dim=-1) > 0).float()
    return joint_mask, frame_mask


def masked_mean_pool(h, frame_mask):
    """h: (B,T,D), frame_mask: (B,T) -> (B,D)。全缺失帧不计；整段全缺失则退回普通均值。"""
    w = frame_mask.unsqueeze(-1)                       # (B,T,1)
    s = w.sum(dim=1).clamp(min=1.0)                    # (B,1)
    pooled = (h * w).sum(dim=1) / s
    any_valid = (frame_mask.sum(dim=1, keepdim=True) > 0).float()
    return pooled * any_valid + h.mean(dim=1) * (1.0 - any_valid)


class LSTMWithMask(nn.Module):
    """A2.2 LSTM 的 mask 版消融：多喂 17 维可见性 + 掩码池化。"""

    def __init__(self, input_dim=FEAT_DIM, hidden=64, num_classes=6,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim + MASK_DIM, hidden, num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        joint_mask, frame_mask = visibility_mask(x)
        inp = torch.cat([x, joint_mask], dim=-1)
        out, _ = self.lstm(inp)
        pooled = masked_mean_pool(out, frame_mask)
        return self.fc(self.dropout(pooled))


class TCNBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3,
                               padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3,
                               padding=dilation, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x):                 # x: (B,C,T)
        h = self.drop(self.act(self.conv1(x)))
        h = self.drop(self.conv2(h))
        return self.act(x + h)


class MaskedTCN(nn.Module):
    """膨胀卷积 TCN（dilation 1/2/4/8, kernel 3 → 感受野 31 ≥ 24 帧）。"""

    def __init__(self, input_dim=FEAT_DIM, hidden=64, num_classes=6,
                 num_layers=4, dropout=0.3, **_):
        super().__init__()
        self.proj = nn.Conv1d(input_dim + MASK_DIM, hidden, kernel_size=1)
        self.blocks = nn.ModuleList([
            TCNBlock(hidden, dilation=2 ** i, dropout=dropout)
            for i in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        joint_mask, frame_mask = visibility_mask(x)
        h = torch.cat([x, joint_mask], dim=-1).transpose(1, 2)   # (B,53,T)
        h = self.proj(h)                                         # (B,64,T)
        for blk in self.blocks:
            h = blk(h)
        h = h.transpose(1, 2)                                    # (B,T,64)
        h = self.dropout(h)
        pooled = masked_mean_pool(h, frame_mask)
        return self.fc(pooled)


class MaskedTransformer(nn.Module):
    """小 Transformer 编码器（2 层, d_model 64, nhead 4, ffn 128）。

    可见性 mask 的两处用途：① 作为额外输入通道；② 整帧全缺失作为
    key_padding_mask 屏蔽，且不参与平均池化。
    """

    def __init__(self, input_dim=FEAT_DIM, hidden=64, num_classes=6,
                 num_layers=2, dropout=0.3, nhead=4, seq_len=SEQ_LEN, **_):
        super().__init__()
        self.proj = nn.Linear(input_dim + MASK_DIM, hidden)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, hidden))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=nhead, dim_feedforward=hidden * 2,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        joint_mask, frame_mask = visibility_mask(x)
        h = self.proj(torch.cat([x, joint_mask], dim=-1))
        h = h + self.pos[:, :x.shape[1]]
        pad = frame_mask < 0.5                        # True = 屏蔽
        all_pad = pad.all(dim=1, keepdim=True)        # 防止整行全屏蔽 NaN
        pad = pad & (~all_pad)
        h = self.encoder(h, src_key_padding_mask=pad)
        h = self.dropout(self.norm(h))
        pooled = masked_mean_pool(h, frame_mask)
        return self.fc(pooled)


def build_model(arch, input_dim=FEAT_DIM, hidden=64, num_classes=6,
                num_layers=None, dropout=0.3):
    if arch == "lstm_mask":
        return LSTMWithMask(input_dim, hidden, num_classes,
                            num_layers or 2, dropout)
    if arch == "tcn":
        return MaskedTCN(input_dim, hidden, num_classes,
                         num_layers or 4, dropout)
    if arch == "transformer":
        return MaskedTransformer(input_dim, hidden, num_classes,
                                 num_layers or 2, dropout)
    raise ValueError(f"unknown arch: {arch}")


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def save_checkpoint(path, arch, model, classes, config):
    torch.save({
        "arch": arch,
        "state_dict": model.state_dict(),
        "input_dim": config.get("input_dim", FEAT_DIM),
        "hidden": config.get("hidden", 64),
        "num_layers": config.get("num_layers"),
        "dropout": config.get("dropout", 0.3),
        "num_classes": len(classes),
        "classes": list(classes),
        "seq_len": SEQ_LEN,
        "config": dict(config),
    }, path)


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "lstm")
    model = build_model(arch, input_dim=ckpt.get("input_dim", FEAT_DIM),
                        hidden=ckpt.get("hidden", 64),
                        num_classes=ckpt.get("num_classes", 6),
                        num_layers=ckpt.get("num_layers"),
                        dropout=ckpt.get("dropout", 0.3))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def probs_np(model, X, batch_size=512):
    """批量前向 → softmax 概率 numpy。"""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.asarray(X[i:i + batch_size], dtype=np.float32))
            out.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 0), np.float32)
