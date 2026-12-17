# A2.3 — Non-LSTM temporal models + explicit visibility mask (TCN / Transformer / LSTM+mask)

**FYP Track A · 2026-12-17** · 中文审核页：`A2_3_review_zh.html` · 英文技术版：`A2_3_results_en.md`

## 一句话

在 A2.2 完全相同的 75 条 test / 同一训练配方（原增强 + 每 epoch 缺失增强 p_miss=0.75 +
0.5·clean/0.5·缺失验证早停）下，比较显式可见性 mask 的时序模型：
**LSTM+mask / TCN+mask / Transformer+mask** 与 A2.2 LSTM 均把缺失场景做到 ≥0.96；
seed 42 综合分最高的是 **LSTM+mask**（0.986），融合最高 **RF+LSTM_mask**（0.987），
但 **Transformer+mask 在坐标噪声/跳飞下只有 0.81**（mask 只处理缺失不处理错坐标）。
没有一个架构全面碾压——A2.4 的选择空间已收敛到 **RF+TCN 或 RF+LSTM_mask**（见下）。

## 方法（唯一改动 = 架构 + mask）

- **显式可见性 mask**：缺失约定是关节 xy 精确置 0，因此
  `joint_mask[b,t,j] = (|x|+|y| > 1e-6)` → 17 维，与 36 维特征拼接成 53 维输入；
  `frame_mask = 该帧至少一个关节可见` 用于 masked mean pooling；
  Transformer 还把全缺帧作为 `key_padding_mask` 屏蔽。
- **LSTM+mask（消融）**：A2.2 LSTM（hidden 64 × 2）+ mask 输入 + masked pooling，64,134 参数（A2.2 LSTM 59,782）。
- **TCN+mask**：输入投影 + 4 个残差膨胀卷积块（k=3，dilation 1/2/4/8，感受野 31 ≥ 24 帧），102,662 参数。
- **Transformer+mask**：线性投影 + 可学习位置编码 + 2 层 Encoder（d_model 64, nhead 4, ffn 128, pre-norm, dropout 0.3），72,454 参数。
- 训练协议与 A2.2 逐项一致（`base_aug_lstm`、`temporal_jitter`、`augment_missing_batch(p=0.75)`、
  `val_missing_views` 6 视角、patience 120、600 epochs、Adam 1e-3、类别加权 CE、seeds 42/43/44）。
  **实现说明**：A2.3 模型在 Apple MPS 上训练（同一代码/协议；MPS 单 epoch 比 CPU 快约 40×，CPU 上 TCN 600 epoch ≈ 30 min/seed，MPS ≈ 1 min）。A2.2 模型在 CPU 上训练，设备级数值差异可能造成单 clip/0.005 级差别。

## 关键结果

seed 42（macro-F1 @ 75 test clips；基线/A2.2 数字直接来自冻结评测 JSON）：

| 条件 | A2.2 LSTM | LSTM+mask | TCN+mask | Transformer+mask |
|---|---:|---:|---:|---:|
| clean | 1.000 | 1.000 | 1.000 | 0.988 |
| S1 mean gap 10 f (1.06 s) | 0.986 | 0.999 | 0.995 | 0.984 |
| S1 worst cell gap 10 f | 0.975 (left_side) | 0.993 (left_side) | 0.986 (left_arm) | 0.979 (right_side) |
| S3 p=0.10 / 0.25 / 0.50 | 0.978 / 0.989 / 0.950 | 0.983 / 0.994 / 0.965 | 0.998 / 0.997 / 0.960 | 0.983 / 0.990 / 0.978 |
| S1b noise σ=0.30 | 0.963 | 0.977 | 0.970 | **0.810** |
| S1b outlier p=0.20 | 0.961 | 0.977 | 0.975 | **0.801** |
| S2 patch_torso | 0.987 | 0.988 | 0.989 | 0.964 |

多 seed 稳定性（seeds 42/43/44，均值 [min, max]）：

| 模型 | Clean | S1 gap10 mean | S1 gap10 worst | S3 p=0.50 | Noise σ=0.3 | patch_torso |
|---|---:|---:|---:|---:|---:|---:|
| RF (A2.2) | 0.972 | 0.977 | 0.970 | 0.986 | 0.829 | 0.946 |
| LSTM (A2.2) | 1.000 | 0.988 | 0.977 | 0.964 | 0.966 | 0.991 |
| LSTM+mask | 1.000 | 0.998 [0.997,0.999] | 0.993 [0.991,0.993] | 0.968 [0.965,0.969] | 0.972 | 0.996 |
| TCN+mask | 1.000 | 0.996 [0.995,0.997] | 0.988 [0.986,0.991] | 0.970 [0.960,0.981] | 0.964 | 0.996 |
| Transformer+mask | 0.984 [0.975,0.989] | 0.986 [0.984,0.987] | 0.980 [0.978,0.983] | 0.980 [0.978,0.985] | 0.842 | 0.981 |
| RF+LSTM (A2.2 ENS) | 1.000 | 0.989 | 0.975 | 0.970 | 0.964 | 0.991 |
| RF+LSTM_mask | 1.000 | 0.997 | 0.989 | 0.972 | 0.972 | 1.000 |
| RF+TCN | 1.000 | 0.997 | 0.988 | **0.982** | 0.962 | 0.996 |
| RF+Transformer | 0.984 | 0.986 | 0.980 | 0.982 | 0.843 | 0.984 |
| TCN+Transformer | 0.992 | 0.989 | 0.984 | 0.983 | 0.921 | 0.992 |
| RF+TCN+Transformer | 0.992 | 0.989 | 0.984 | 0.984 | 0.905 | 0.988 |

## 诚实记录

- **Transformer+mask 怕「坐标错」不怕「坐标缺」**：S1b noise 0.81 / outlier 0.80（3 seed 均值 0.84），
  mask 只标注缺失，不处理噪声/跳飞；其 clean 也略低（0.988 seed42，3 seed 0.975–0.989）。
  含 Transformer 的融合在 S1b 同步被拖低（RF+Transformer noise 0.843）。
- **mask 消融（同 LSTM 结构）**：mask 输入 + 掩码池化对缺失有小幅稳定收益
  （S1 worst .975→.993，S3 .50 .950→.965，noise .963→.977），但不改变量级；A2.2 的缺失增强才是主要来源。
- **没有单一赢家**：LSTM+mask 在 S1/S3 均值最好；TCN+mask 干净与 S1 与之持平、S3 p=.5 略低但单模型 clean 3 seed 全 1.000；
  Transformer+mask 在 S3 p=.5 最高但 S1b 崩；融合里 **RF+TCN** 与 **RF+LSTM_mask** 在 clean 1.000 的前提下缺失最稳，
  RF+TCN 的 S3 p=.5 多 seed 均值 0.982（最高）。
- 仍是同一人/同一房间/自录、合成置零（无 GT 关键点）、75 条偏易测试；真实环境鲁棒性未测。
- 各架构同量级参数、未做逐架构调参；比较口径是「A2.2 同一配方直接换架构」。

## 复现

```bash
cd /Users/zhangyihan/FYP_Confidence_Pose
.venv/bin/python activity_demo/train_A2_3.py --arch all --seed 42   # → models/*_missing.pt
.venv/bin/python activity_demo/train_A2_3.py --arch all --seed 43
.venv/bin/python activity_demo/train_A2_3.py --arch all --seed 44
for s in 42 43 44; do .venv/bin/python -u activity_demo/eval_A2_3.py --seed $s; done
.venv/bin/python activity_demo/build_A2_3_report.py
```

## 文件

| 文件 | 说明 |
|---|---|
| `A2_3_review_zh.html` | 中文审核页（结论 + 全部表 + 图） |
| `A2_3_results_en.md` | 英文技术版结果（报告素材） |
| `figures/fig_A2_3_temporal_models.{pdf,png}` | 三联图：S1 曲线 / S3 柱 / gap10 均值与最差 |
| `a2_3_long.csv` | 长表：套件/条件/部位 × 全部模型 × baseline / A2.2 seed42 / A2.3 seed42 / 3-seed mean-min-max |
| `a2_3_summary.json` | 机器可读汇总 + 多 seed 稳定性 + 参数量 |
| `eval_missing{_seed43,_seed44}.json` | 完整评测原始输出（含每类 recall） |
| `models/{lstm_mask,tcn,transformer}_missing*.pt` + `meta_*.json` | 3 架构 × 3 seed 模型与训练记录 |
| `train_log.txt` / `eval_log.txt` | 训练/评测日志 |
| `activity_demo/temporal_models.py` | mask 定义 + 三个模型族 + checkpoint 工具 |
| `activity_demo/train_A2_3.py` | A2.3 训练脚本（不覆盖冻结模型） |
| `activity_demo/eval_A2_3.py` | A2.3 评测（复用 `eval_A2_2.evaluate_bundle`） |
| `activity_demo/build_A2_3_report.py` | 报告 + 图 + 汇总生成 |
