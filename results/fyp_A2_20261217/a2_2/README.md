# A2.2 — Missing-aware augmentation retraining (RF + LSTM)

**FYP Track A · 2026-12-17** · 审核页：`A2_2_review_zh.html` · 技术版：`A2_2_results_en.md`

## 一句话

在冻结协议（同一 75 条 test、seed 42、36 维特征、同一模型结构与超参、同一原有增强块）下，
只新增「训练时序关键点缺失增强」，重训 RF + LSTM：
S1 最差格子（整侧缺 10 帧 ≈ 1.06 s，ENS）**0.566 → 0.975**（3 seed：0.970–0.981），
S3 随机每关节帧缺 50%（ENS）**0.357 → 0.961**（3 seed：0.961–0.977），
clean（ENS）**0.989 → 1.000**。

## 方法（唯一改动）

训练折 225 条专用（不引入测试折 / 12-10 录屏任何帧），`activity_demo/missing_aug.py` 四种缺失家族：
1. 单/双部位连续缺口 2–24 帧、随机起点；
2. 整侧/单臂/单腿连续缺 8–24 帧（≈0.8–2.5 s）；
3. 每关节-帧独立缺失 p ∈ {0.10, 0.25, 0.50}；
4. ①+25% 随机缺失叠加。

约定与推理一致：关节缺失 → xy 两列置 0；手腕缺失 → 腕-肩相对高度列(34/35)同步置 0。

- **RF**：每条训练 clip 追加 6 份随机缺失副本（3122 → 4472 训练样本），其余不变。
  （副本数 sweep 4/6/8/10/14：6 在 S1/S3/S1b 最均衡；任何份数都会翻同样的 2 条 clean 边界片段。）
- **LSTM**：每个 epoch 对 75% 的 jitter 副本叠加一次随机缺失；checkpoint 选
  `0.5·val_clean + 0.5·mean(6 个固定缺失验证视角)`；其余不变。
- **等价性检查**：`--no-missing-aug` 对照重训与冻结 baseline 逐条预测完全一致
  （RF 概率 max|diff| = 0.0；LSTM 0/75 条不同）。

## 关键结果（seed 42，macro-F1 @ 75 test clips）

| 条件 | Base RF | New RF | Base LSTM | New LSTM | Base ENS | New ENS |
|---|---|---|---|---|---|---|
| clean | 1.000 | 0.971 | 0.977 | 1.000 | 0.989 | 1.000 |
| S1 mean gap 2 f | 0.999 | 0.974 | 0.955 | 0.998 | 0.982 | 0.997 |
| S1 mean gap 5 f | 0.997 | 0.974 | 0.843 | 0.991 | 0.898 | 0.990 |
| S1 mean gap 10 f | 0.944 | 0.977 | 0.746 | 0.986 | 0.800 | 0.986 |
| S1 worst cell gap 10 f | 0.799 left_side | 0.971 left_leg | 0.517 left_side | 0.975 left_side | 0.566 left_side | 0.975 left_side |
| S3 p=0.10 | 0.998 | 0.977 | 0.819 | 0.978 | 0.871 | 0.982 |
| S3 p=0.25 | 0.945 | 0.978 | 0.538 | 0.989 | 0.570 | 0.989 |
| S3 p=0.50 | 0.585 | 0.987 | 0.349 | 0.950 | 0.357 | 0.961 |
| S1b noise σ=0.30 | 0.798 | 0.832 | 0.952 | 0.963 | 0.953 | 0.963 |
| S1b outlier p=0.20 | 0.988 | 0.988 | 0.956 | 0.997 | 0.959 | 0.994 |
| S2 image clean_paired | 0.989 | 0.971 | 0.977 | 1.000 | 0.989 | 1.000 |
| S2 image patch_torso | 0.947 | 0.947 | 0.902 | 0.987 | 0.934 | 0.987 |

（S2 完整 10 条件、S1 逐部位表、多 seed 稳定性见审阅页。）

## 诚实记录

- **RF 单独 clean 1.000 → 0.971**（macro-F1；acc 0.973）：`biceps_curl_047`（基线 0.41 概率→standing）
  与 `squat_028`（基线 0.50→arms_raised）两条边界片段翻转；ENS/LSTM clean 均 1.000。
- **S2 高斯模糊略降**：blur_3.0 ENS 0.989 → 0.975，blur_5.0 0.974 → 0.971（1–2 条 clip 波动）；
  patch_torso 明显改善（0.934 → 0.987）；亮度/JPEG 持平或更好。
- **S3 p=0.50 的 LSTM 0.950** 仍最难（ENS 0.961 靠 RF 0.987 撑住）。
- 同一人/同一房间、合成置零、无 GT 关键点、75 条偏易测试；真实环境鲁棒性未测（审核后另做）。

## 复现

```bash
cd /Users/zhangyihan/FYP_Confidence_Pose
.venv/bin/python activity_demo/train_missing_aware.py                 # seed 42 → models/
.venv/bin/python activity_demo/train_missing_aware.py --seed 43 --tag missing_seed43
.venv/bin/python activity_demo/train_missing_aware.py --seed 44 --tag missing_seed44
.venv/bin/python activity_demo/eval_A2_2.py --out results/fyp_A2_20261217/a2_2 --tag baseline
.venv/bin/python activity_demo/eval_A2_2.py --rf results/fyp_A2_20261217/a2_2/models/rf_missing.joblib \
        --lstm results/fyp_A2_20261217/a2_2/models/lstm_missing.pt \
        --out results/fyp_A2_20261217/a2_2 --tag missing_seed42
# 43/44 同理（--tag missing_seed43/44）
.venv/bin/python activity_demo/build_A2_2_report.py
```

## 文件

| 文件 | 说明 |
|---|---|
| `A2_2_review_zh.html` | 中文审核页（人话 + 全部表 + 图） |
| `A2_2_results_en.md` | 英文技术版结果（报告素材） |
| `figures/fig_A2_2_missing_robustness.{pdf,png}` | 三联图：S1 曲线 / S1 逐部位 / S3 |
| `a2_2_long.csv` | 长表：套件/条件/部位/模型 × baseline / 3 seeds |
| `a2_2_summary.json` | 机器可读汇总 + 目标对照 + 多 seed 稳定性 |
| `eval_{baseline,missing_seed42,43,44}.json` | 完整评测原始输出（含每类 recall） |
| `models/{rf_missing,lstm_missing}.{joblib,pt}` + `meta_missing.json` | seed 42 新模型与配置 |
| `models/*_seed43.*`, `models/*_seed44.*` | 多 seed 稳定性模型 |
| `activity_demo/missing_aug.py` | 缺失增强模块（4 家族 + 固定验证缺失视角） |
| `activity_demo/train_missing_aware.py` | 重训脚本（RF + LSTM，不覆盖冻结模型） |
| `activity_demo/eval_A2_2.py` | 评测脚本（clean / S1 / S1b / S2 / S3） |
| `activity_demo/build_A2_2_report.py` | 报告 + 图 + 汇总表生成 |
