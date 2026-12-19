# A2.6 与已有工作对照：输入质量门控路由 + 低质量 / 低可信双警示

- 检索日期：2026-12-19（WebSearch：1 次 deep 多源综述 + 4 次 lite 定向；检索词见文末）
- 我们的设计：`activity_demo/quality_gate.py` + `eval_A2_6.py`；10 维无标签图像质量统计 → 标准化 Logistic 门控（225 训练 clips × 14 合成条件，OOF AUC 1.000，阈值 = 负样本 99.5% 分位 = 0.197）→ 触发时把融合权重整体交给 A2.2 RF 成员（`w_route = max(w_rf_m(m), 1.0)`），同时输出 `input_quality_low`（含原因码）与 `confidence_low`（top1<0.60 / margin<0.20 / 成员分歧）。
- 我们的结果（75 条 test，14 条件）：正常+轻档 0/525 误触发、分数 1.000；重档 525/525 触发；重档 7 条件均值 macro-F1 冻结 ENS 0.702 → A2.4 0.726 → **A2.6 0.837**（+0.110 vs A2.4；+0.135 vs 冻结 ENS）；13 条件总均值 0.832 → 0.853 → **0.912**。stack_heavy 0.739→0.935、noise_lowres 0.515→0.871、dark_blur 0.176→0.344；两反例 overexposed 0.988→0.954、stack_heavy_patch 0.906→0.891。警告：`confidence_low` 罩住 64/72 个路由错误；弃答变体覆盖 15–88%、无结论计错更差 → 建议只警示不弃答。

## 1. 检索结论（一句）

**未检索到与 A2.6 端到端同型的已发表工作**：把"无标签输入图像质量"作为姿态/动作识别**融合路由**的独立信号，并在同一门控上给出"输入质量低（带原因）"与"可信度低"两条警示、附弃答代价对照。检索到的四个邻近方向各自只做了一半（见下表）。

## 2. 最接近的已落实工作（截至 2026-12-19 检索）

| 工作（出处） | 设定 | 信号 & 动作 | 报告结果（检索摘要所载） | 与 A2.6 的关键差异 |
|---|---|---|---|---|
| **ExLPose**（Lee et al., CVPR 2023） | 真实极低光 2D 姿态（ExLPose：LL-N/H/E/A, WL） | 重训单模型（LSBN+LUPI）；对比"先增强再估计" | 低光增强（LLFlow/LIME）在 LL-E 上反而掉点；单模型全 split 领先、无额外延迟 | 靠重训吸收退化；不路由、不给警示；AP 口径，不可直接比 |
| **AdvMix / When HPE Meets Robustness**（CVPR 2021） | COCO-C / MPII-C / OCHuman-C（15 腐蚀 ×5 等级） | 训练期对抗增广 + 蒸馏，推理期丢弃发生器/教师 | 自底向上 mPC 39.9→45.4；ResNet-50 rPC 67.9→71.5；报告"模糊/缩放模糊最伤，亮度/天气相对稳" | 同属训练期路线；我们只改推理期策略、不重训；其"模糊最伤心亮度较稳"与我们的重档观察方向一致但条件集不同 |
| **PoseBench**（2025/2026） | 60 个姿态模型 × 3 数据集 × 4 类 10 种污染 | 基准评测，不提出路由 | 结论：SOTA 模型普遍怕常见污染；鲁棒性与干净 mAP 正相关 | 是基准不是方法；说明"评测测什么"已有人做，但"推理时怎么按质量路由"空白 |
| **SR-HRNet**（ACM 2023） | 低分辨率姿态（COCO val） | 超分前端 + β-soft-argmax 重训 | 64×48：HRNet 27.5 → 61.4 mAP | 固定超分前端，非路由；重训；AP 口径 |
| **Elshami et al.**（*Information* 16(11):970, 2025） | 真实退化下的姿态（MediaPipe/OpenPose/AlphaPose） | 显式**退化类型分类器**（亮度/旋转/下采样）→ 套对应复原（亮度/旋转/FSRCNN） | 报告复原何时有效/何时**反噬**（如 FSRCNN 在 66.7% 下采样时误差 2.01→28.94） | 最接近"先判退化再动作"，但动作是复原不是换模型权重；无警示；我们不复原所以无复原反噬风险，且对不适用条件（过曝/叠加遮挡）如实记为反例 |
| **QGDR**（*Frontiers in Medicine* 2026，PMC13259753） | 糖网分级，EyeQ/DDR | IQA 作为**条件变量**驱动专家路由（端到端训练） | 29.85M 参数 / 5.06 GFLOPs；Reject 质量精度 82.21% ≥ Good 80.80%；ECE 0.0228 | 机制最像（质量→路由），但是医学影像、需端到端重训；我们是零重训后置门控 + 可解释原因码 |
| **Gated SRM**（*Sensors* 26(8):2454, 2026） | 遮挡下骨骼-外观时序动作定位（IKEA ASM / THUMOS14） | **姿态置信度**作为注意力 log-bias + 门控融合 | IKEA ASM 朴素融合 19.29 → 门控 21.77 mAP；并记录姿态置信度过度自信/失准 | 门控信号是姿态置信度（模型自身输出），不是独立图像质量；我们两路信号分开，且记录了信心不足的盲区（8/72 漏网） |
| **DRAF-Net**（*Sensors* 26(20):6620, 2026） | 驾驶风险行为 | 12 维骨架质量向量 + 交叉门控 + 独立高风险警示头 | 领域专用，未见公开可比数值 | 唯一同时有"质量向量 + 警示输出"；但骨架质量来自特征层（缺关节/抖动/骨长），非图像质量门控；任务是驾驶行为 |
| **DynPose**（GitHub Aritoria/DynPose） | COCO 2D 姿态效率 | 轻量路由按**样本难度**送小/大模型 | 等 AP 下相对 HRNet-W32 约 50% 加速 | 路由模板相同，但门控变量是难度、目标是省算力；我们目标是退化下保准确率 |
| **OAHPE**（*Sci. Rep.* 2026） | Human3.6M 混合遮挡 3D 姿态 | 遮挡感知路由：可见段剪枝、遮挡段全量 | MPJPE 43.1→43.5 mm，推理 −34.5% | 同上：遮挡→效率；非图像退化→准确率 |
| **DaR-Net / LoRA-IR / MoR-DASR**（2025–2026） | 图像复原（去噪/去模糊/超分） | 退化分类/退化分数 → MoE 路由到复原专家；轻退化跳专家 | 各在复原指标上领先（PSNR/LPIPS 等） | "退化感知路由"的成熟版在**复原域**；我们把它搬到下游识别融合域并闭环到警示 |
| **Blur Gate**（arXiv 2606.25838, 2026） | VLM/OCR 文档管线 | CPU 模糊门控（17 MB、~7 ms）→ 清晰/不确定/模糊→ 路由或重拍 | GoPro Large F1 0.9672→0.9803 | 同为"廉价前门控 + 弃答"，但只做二类模糊、无下游融合权重、无成员分歧信号；我们给的是 10 维多退化 + 原因码 |
| **Khanal & Zhou**（arXiv 2603.15574, 2026）/ **Skeleton-OOD**（ESWA 2025）/ **CrossMax**（AAAI 2024） | 骨骼动作识别域偏移/开放集 | 不确定性/能量分数/校准门控→弃答或OOD拒绝 | 63.2%→1.6% 零样本；50% 覆盖时风险 99.6%（自信地错）；Skeleton-OOD NTU-60 AUROC 85.57% | 关键警示：高 AUROC 检测≠安全决策规则。我们的"弃答变体覆盖掉到 15–88%"同向印证，且我们选择只警示不弃答 |

## 3. 可记录的优越点（站得住，写进论文/答辩时附范围与减弱条件）

1. **闭环空白**（机制层）：在检索范围内，未找到把"无标签输入图像质量"作为姿态+动作识别**融合路由**独立信号、并在同一门控输出双警示的已发表工作。已发表的姿态路由按难度（DynPose）或遮挡（OAHPE）；动作融合门控按姿态置信度（Gated SRM）或骨架质量向量（DRAF-Net）；退化感知路由在复原域（DaR-Net/MoR-DASR/LoRA-IR）。
   - 减弱条件：不排除 2026 年下半年未被检索到的预印本；需在论文 related work 写作时复查。
2. **零重训 + 可测增益**（相对"重训更鲁棒"路线）：不重训 YOLO、不改任何成员模型，仅 10 维手工统计 + 标准化 Logistic（参数 <20）后置接入，在 7 个重档把均值从 A2.4 的 0.726 提到 **0.837**（+0.110；vs 冻结 ENS +0.135）；对比 ExLPose/AdvMix 需重训、Elshami 的复原前端会反噬、QGDR 29.85M 参数端到端训练。延迟只见门控本身（逐帧统计，毫秒级，未破坏 live 路径）。
3. **选择性触发**：正常+轻档 **0/525** 误触发、重档 **525/525** 触发（负样本最高 0.175 vs 阈值 0.197 vs 正样本最低 0.702）。
   - 减弱条件：只在合成 13 条件下成立，真实拍摄有灰区；须用真实跨房间/跨机位录制重标阈值后再宣称。
4. **双警示 + 弃答代价同页披露**：`input_quality_low` 附原因码（过暗/过曝/模糊/噪声/压缩低清），`confidence_low` 在路由后罩住 **64/72** 个错误（8 个漏网：dark_blur 6、stack_heavy_patch 2）；同时给出"置信度低就弃答"的负结果（回答准确率可到 1.000 但覆盖 15–88%，无结论计错反而更差）→ 结论是警示用于人工复核/重拍，不自动弃答。文献中弃答机制多但少同时报弃答代价与路由错误覆盖率。
5. **负结果/失效边界记录**：两处路由伤害（overexposed 0.988→0.954、stack_heavy_patch 0.906→0.891）与最狠条件仍弱（dark_blur 0.344）如实列出——多数路由/门控论文只报平均提升，这类"路由反向伤害"边界对审稿更可信。

## 4. 未占优 / 不可比（必须同页写明）

- **数据集与指标**：我们 300 条 6 类自录、75 条 test，macro-F1；不是 COCO-C / MPII-C / OCHuman-C / ExLPose / PoseBench 的 AP/AR 口径，**不能把 0.837 与任何论文的 mAP 并列比较**。
- **退化来源**：我们是像素合成（亮度/模糊/噪声/压缩/遮挡块）；ExLPose 用真实极低光照片、Elshami 用真实相机退化、PoseBench 覆盖真实污染类别——**真实环境验证缺失**。
- **门控分离度过干净**：OOF AUC 1.000、负最高 0.175 vs 正最低 0.702 是合成条件定义的产物，不代表真实场景；文献（Gym2D 2026）明确警告"高 AUROC 检测器≠安全决策规则"。
- **无公开基准复现**：未在任一公开腐蚀基准上跑我们的门控+路由（也缺少第二套可路由的姿态/时序模型是上线前提）。
- **路由方向由同套 test 观察启发**：A2.6 的"重档交给 RF"来自 A2.5 在同一 75 条 test 上的发现，属同一套合成条件的验证，**偏乐观**；要变成可发表级证据需独立录制集或留出条件。

## 5. 下次要在"数字上真的胜过论文"还缺什么（可选项）

1. 录一组换房间/换光/换机位/换人的真实 clips（≥100 条），只用于测试，重标门控阈值与 FPR/触发率；给出 risk–coverage 曲线，与"无门控冻结 ENS / always-RF / 弃答"四个策略同表。
2. 在 COCO-C / PoseBench 的腐蚀子集上做机制复现（哪怕用现成两个 pose 模型 + 同类统计门控），把结论从自录数据推到公开基准。
3. 把"质量→路由"与"置信度→弃答"做成两阶段，报 ECE / AURC 等校准指标，直接与 Khanal & Zhou 的风险–覆盖曲线对话。

## 检索词（可复现）

- deep：`degradation-aware gating/routing for human pose estimation and action recognition; image quality estimate before inference switch model adjust fusion weights confidence warnings abstention`
- lite：`degradation-aware vision model routing test-time image quality no-reference IQA gating`
- lite：`human pose estimation degradation robustness low-light blur JPEG noise benchmark confidence warning`
- lite：`"pose estimation" image quality classification route switch model degradation type gating network test-time`
- lite：`input quality aware model routing classifier selection test-time distribution shift image quality gate abstention warning`

> 注：上表数字来自 WebSearch 摘要，写入论文前需回原文 PDF/仓库复核一遍具体数值与实验设定。
