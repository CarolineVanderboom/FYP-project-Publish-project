# COMP3050 Interim Report 评分与审查报告

- 被评报告：`COMP3050_Interim_Report_YihanZhang_20616645.pdf`（**v2 修订版：21 页，声明字数 4,723**；v1 为 20 页 / 4,468）
- 依据：`FYP-Interim-Report-Rubric.pdf`（8 项，合计 100%）、`2627-FYP-Interim_Report_Issue_Sheet-2.pdf`
- 横向参照：`example-interim report/` 下 4 篇范例（Counting / MR / Phobia / Fraud-Detection）
- 审查日期：2026-12-16（初评 + 同日修订版复评）

---

## 0. v2 修订版复评（最新结论）

**总分：约 79 / 100（一等 I-C 上沿，紧贴 I-B 门槛 80；合理区间 76–82）**，较 v1 的 77.5 提升约 1.5 分。

已核实修复项（逐页目检 + 文本比对）：

| 初评问题 | 状态 | 核实结果 |
| --- | --- | --- |
| P0 封面邮箱占位符 | ✅ 已修 | 封面已填 `scyyz32@nottingham.edu.cn`，无任何占位符 |
| 缺 Abstract | ✅ 已补 | 第 2 页新增约 195 词摘要，覆盖方法、关键数字（1.000/0.973、0/8→6/8、98.1%）、局限与 Gate A 计划；字数计入后 4,723 仍 < 5,000 |
| [3] HRNet 标题/出处错配 | ✅ 已修 | 已改为 CVPR 2019 正确标题 "...for Human Pose Estimation"，保留 5693–5703 |
| [15] BATL 5.2 ms 缺限定 | ✅ 已修 | 已补 "BATL network alone… OpenPose accounts for 99.7% of the 1.574 s runtime" |
| [5][7][18] 缺页码 | ✅ 已补 | 2637–2646 / 13035–13045 / 290–299 |
| Fig 3.1 文字溢出、注记过小 | ✅ 已修 | 所有节点文字已收进框内，说明分两行、字号略增大，可读 |
| Table 2.1 列宽/断词 | ✅ 基本修好 | 列宽重排，UAV-Human / JHMDB 不再硬断；仅剩单元格偏紧凑（非缺陷） |
| Table 6.1 表头、Gantt 图注 | ✅ 已修 | "Likelihood / Impact" 分行显示；图注改 "orange hatched bars" |

复评后分项：C1 80 / C2 77 / C3 83 / C4 77 / C5 77 / C6 85 / C7 80 / C8 74 →
加权 8.0 + 7.7 + 8.3 + 15.4 + 15.4 + 8.5 + 12.0 + 3.7 = **79.0**。

仍存在的唯一实质短板（内容层，非本轮修订能解决）：**已完成工作的实证体量偏小**——单受试者 300 段自录 + 回放一致性，无公开数据集或关节级实验；第 5 章方案占比高。这会把 C4/C5 压在 77 附近，也是总分卡在 79、未稳进 80+ 的主因。若不改内容，交前已无必须修改项；可选微调仅剩：Fig 3.1 灰字注记可再深一点颜色、Table 2.1 "Calibration error" 换行可接受。

以下 §1–§6 为 v1 初评存档（分数为修订前）。

---

> 分数口径假设：Zero <40；F-2/F-1 <40；III = 40–49；II-2 = 50–59；II-1 = 60–69；I-C = 70–79；I-B = 80–89；I-A = 90–100。

---

## 1. 结论速览（v1 初评存档）

| 项目 | 结果 |
| --- | --- |
| 加权总分（估计） | **77.5 / 100 → 约 78** |
| 等级带 | **一等（I-C），贴近 I-B 下沿** |
| 合理波动区间 | 74–80（取决于评卷人对"计划多于实证"的容忍度） |
| 引用真实性结论 | **25/25 条真实存在、25/25 条均在正文被引用；0 条幻觉文献；1 条书目信息错配（[3] HRNet）** |
| 必须提交前修复 | 封面邮箱仍为占位符 `[insert university e-mail]`（Issue Sheet 必填项） |

总评：这是一份结构完整、论证聚焦、反思质量显著高于平均水平的 interim report。最大优点是"问题—缺口—方法—门控—风险"闭环清晰；最大短板是**已完成工作的实证体量偏小**（单受试者 300 段自录数据 + 回放一致性，尚无公开数据集或关节级实验），第 5 章的前瞻方案占比高。按现行 rubric 对 understanding / justification / reflection / project management 的权重，它仍能稳居一等下段。

---

## 2. 分项评分（按 Rubric）

| 准则（权重） | 命中档位 | 分数 | 加权 | 评分理由（对照 rubric 描述） |
| --- | --- | --- | --- | --- |
| C1 Aim(s) and Objectives (10%) | I-C / 接近 I-B | 78 | 7.8 | Aim 一句话界定清楚（轻量关节级可靠性估计 + 短缺口恢复，不重训姿态估计器、不需大规模标注）；O1–O5 具体、可检验、含指标与交付物，并在 3.6 与 RQ/Hypothesis 中闭环映射。可挑之处：O2–O4 尚未开始，目标混合了"已完成基线"与"未来计划"，但作为 interim 合理。 |
| C2 Breadth of knowledge (10%) | I-C（Very Good） | 76 | 7.6 | 四个小节覆盖 2D 姿态与置信度校准、骨架动作识别、缺失/损坏关键点三类策略、比较矩阵与 gap；文献新（ICML 2024、2026 年 Scientific Reports/Pattern Recognition/Informatics/Neurocomputing），且每条都显式连回本项目。限制：综述偏紧凑（约 2.5 页、25 条），对姿态置信度校准只深挖 CCNet，未展开其他置信度语义/遮挡感知姿态估计，距 rubric I-B 的 "extensive review" 还有距离。 |
| C3 Quality & usage of sources (10%) | I-B 下沿 | 80 | 8.0 | 25 条全部来自顶会/顶刊/出版社（CVPR/ICCV/ECCV/ICML/NeurIPS/AAAI/TPAMI/Sci Rep/Neurocomputing/PR），全部在正文有对应引用，引用方式规范（数字上标 + 表格出处说明"figures as reported by the authors"），无网页过度依赖（仅 Ultralytics 官方仓库，作为软件引用可接受）。扣分：reference [3] 标题与会议/页码错配（见 §4），部分会议条目缺页码。 |
| C4 Understanding of methodologies (20%) | I-C | 77 | 15.4 | 基线管线（YOLO11s-pose→几何护栏→有界保持→事件分段→24×36→RF/LSTM 融合）与前瞻方法（逐关节特征、误差事件定义、isotonic 校准、可靠性加权混合公式 5.2、缺失掩码、退化协议、Gate A）都解释得可跟随，体现概念 + 实践理解；公式清晰、变量有定义。扣分：前瞻方法尚未经实现验证，部分细节（如特征 z_k 的具体取值方式、mask 下游接法）仍停留在方案层面。 |
| C5 Justification of methodologies (20%) | I-C | 76 | 15.2 | 关键选择均有文献/实证依据：YOLO 对比 MediaPipe 的实际取舍；RF 小数据稳定 + LSTM 时序建模的互补；CCNet 作为校准基线；zero-fill/线性插值/有界保持/生成式补全作为分层基线；退化族沿用 Cormier et al.；选 Penn Action 并预判 13→17 关节映射与覆盖率风险；设 Gate A 的否决条件（AUROC>0.95 即 pivot）。扣分：部分前瞻设计（LR/MLP 容量上限、isotonic 验证划分、h0≈2、G=4–8 帧）给了理由但未给出更充分的先验证据或文献支撑；对文献的批判性比较主要通过 Table 2.1 完成，深度有限。 |
| C6 Reflection on original workplan (10%) | I-B / I-A 之间 | 85 | 8.5 | 同时满足 I-C 与 I-A 的加分描述：有可度量结果（300 clips、1.000/0.973、98.4%、54 段、4 次弃权），有学习收获（measure before theorising / fix evaluation before method / document boundaries / fail fast at a gate），并有项目级风险登记表（可能性/影响/缓解/状态）。扣分：对"原计划时间表偏差"的反思可再具体到阶段里程碑。 |
| C7 Project management (15%) | I-B | 80 | 12.0 | 原计划 vs 实际 Gantt（图 6.1）清晰，偏差原因具体（规则迭代消耗时间、导师 12 月指导意见导致 scope 调整），后续分阶段计划含 Gate A/B/C 决策点与缓冲，风险登记表持续更新，且明确每周组会复核。扣分：无会议记录/里程碑证据附件；"takes a leading role in meetings" 在文中体现为接受导师方向调整，主导性证据稍弱。 |
| C8 Technical writing skills (5%) | II-1 | 68 | 3.4 | 长度控制好（4,468 < 5,000 建议上限，正文 16 页），结构清楚、术语一致、图表编号规范、极少错别字。扣分项：封面邮箱占位符；Fig 3.1 框内文字溢出/注记字号过小；Table 2.1 列宽偏挤（UAV-Human 断成 "UAV-/Human"）；Table 6.1 表头 "Likelihood impact" 换行无分隔；Gantt 图注写 "orange dashed bars" 而图例为橙色斜线填充。 |
| **合计** |  |  | **77.5** | 一等（I-C），I-B 下沿 |

---

## 3. 与四篇范例的横向对比

| 维度 | 本报告 | Counting (2024) | MR (2024) | Phobia (2024) | Fraud-Detection (2024) |
| --- | --- | --- | --- | --- | --- |
| 页数 / 正文规模 | 20 页；声明 4,468 词 | 21 页；提取约 4.3k 词 | 14 页；约 2.9k 词 | 34 页；约 6.4k 词（含大量附录） | 30 页；约 4.0k 词 |
| 参考文献数 | 25 | 27 | 21 | 30 | 55 |
| 摘要 | 无（Issue Sheet 未强制） | 有 | 无 | 有 | 无 |
| 已完成工作的实证深度 | 中：单受试者 300 段 + 回放协议 + 漏检/遮挡探针；无公开集、无关节级实验 | 高：完整方法 + FSC-147/CARPK 对比 + 消融 + 可视化 | 低-中：设计与实现为主，实验尚未开展 | 中-高：需求规格 + 实现 + 多设备/多素材测试 | 高：两种 RL 过采样方法 + 五个数据集初步结果 + 附录 |
| 文献综述 | 紧凑但精准，gap 收束强（比较矩阵） | 完整（计数任务分类） | 偏短 | 较广（含工业调研） | 很广（55 条） |
| 前瞻计划 / 风险 | 最强：RQ + H1–H3 + 基线矩阵 + Gate A/B/C + 风险登记表 | 较强：修订时间线 + 反思 | 较弱：仅更新时间线 | 中：风险与优先级表 | 中：进度与反思章节 |
| 项目反思 | 很强，有可度量结果与教训 | 强（计划 vs 实际逐条） | 中（工具链问题 + 调整） | 中 | 中 |
| 写作与排版 | 良好，少数图表偏挤 | 很好 | 好 | 很好 | 很好 |
| 相对位置 | 与 Counting/Fraud 同处第一梯队下段；分析框架与反思优于 MR，实证体量小于 Counting/Fraud | 范例中的强标杆 | 规模较小、偏设计叙述 | 工程规格与测试最完整 | 文献与实验体量最大 |

**对比结论**：你的报告在"研究问题意识、方法论证链条、风险管理与反思"三项上不输范例，甚至比 MR 范例更严谨；差距在于**已完成结果的厚度**：Counting/Fraud 都拿出了完整方法与多组实验/初步结果，而你目前主要是基线回放 + 一致性验证，核心贡献（关节级可靠性、恢复、弃权）仍是计划。作为 interim 这是可接受的（Issue Sheet 明确要求 outline + progress update + draft content），但若评卷人按"实证进展"权重打分，C4/C5 存在下修到 70–72 的空间，总分落点会到 74–75。因此**当前 77–78 是合理中枢，74–80 是合理区间**。

---

## 4. 引用真实性严格审查

审查方法：逐条核对作者、标题、会议/期刊、卷期页码，并与出版社页面 / PMLR / CVF / DBLP / Nature / MDPI 记录比对；同时核对正文中引用这些文献时给出的数字与结论。

### 4.1 总览

- 25 条参考文献**全部真实存在**，均可定位到 DOI/官方页面。
- 25 条**全部在正文中有对应引用**（无"列而不引"）。
- **未发现幻觉文献、拼接作者、虚构卷期或伪造 DOI**。
- 有 1 条书目信息内部错配（[3]），2 条会议条目缺页码（[5][7] 等少量，非硬伤），其余关键数字引用与原文一致。

### 4.2 逐条核验

| # | 文献 | 核验结论 | 备注 |
| --- | --- | --- | --- |
| [1] | Toshev & Szegedy, DeepPose, CVPR 2014, 1653–1660 | ✅ 真实 | 页码正确 |
| [2] | Newell et al., Stacked Hourglass, ECCV 2016, 483–499 | ✅ 真实 | |
| [3] | Sun et al., "Deep High-Resolution Representation Learning for Visual Recognition", CVPR 2019, 5693–5703 | ⚠️ 真实作者，但**标题与出处错配** | 该标题是 TPAMI 2020 (42(10):3344–3364) 的标题；CVPR 2019 页码 5693–5703 对应论文标题为 "Deep High-Resolution Representation Learning for **Human Pose Estimation**"。需二选一改齐 |
| [4] | Cao et al., OpenPose, CVPR 2017, 7291–7299 | ✅ 真实 | |
| [5] | Maji et al., YOLO-Pose, CVPRW 2022 | ✅ 真实 | CVPRW 2022, pp. 2637–2646（可补页码） |
| [6] | Yan et al., ST-GCN, AAAI 2018, 7444–7451 | ✅ 真实 | |
| [7] | Duan et al., PoseC3D / "Revisiting Skeleton-based Action Recognition", CVPR 2022 | ✅ 真实 | 可补页码 13035–13045 |
| [8] | Gu et al., "On the Calibration of Human Pose Estimation", ICML 2024, PMLR 235:16530–16547 | ✅ 真实 | 四作者、卷页全对；正文 "AP up to 1.4 points" 与原文一致 |
| [9] | Ultralytics YOLO11 仓库 | ✅ 真实（软件引用） | GitHub 可访问；建议注明具体 release/commit 与访问日期（已有 Accessed December 2026） |
| [10] | Lin et al., MS COCO, ECCV 2014, 740–755 | ✅ 真实 | |
| [11] | Guo et al., ICML 2017, PMLR 70:1321–1330 | ✅ 真实 | |
| [12] | Kendall & Gal, NeurIPS 30, 2017 | ✅ 真实 | |
| [13] | Liu et al., NTU RGB+D 120, TPAMI 42(10):2684–2701, 2020 | ✅ 真实 | |
| [14] | Carreira & Zisserman, CVPR 2017, 6299–6308 | ✅ 真实 | |
| [15] | Al-Otaibi et al., Scientific Reports 16:20271, 2026 | ✅ 真实 | DOI 10.1038/s41598-026-50771-0；正文 146 clips / 93.33% / 3.57M / 5.2 ms 均与原文一致，但 **5.2 ms 是 BATL-only 推理**，原文端到端 1.574 s（OpenPose 占 99.7%）；正文未注明此限定，建议补一句避免断章取义 |
| [16] | Breiman, Random Forests, Mach Learn 45(1):5–32, 2001 | ✅ 真实 | |
| [17] | Hochreiter & Schmidhuber, Neural Computation 9(8):1735–1780, 1997 | ✅ 真实 | |
| [18] | Cormier et al., WACVW 2024 | ✅ 真实 | 标题大小写与官方略有差异（The/CVF 风格），pp. 290–299；"+4.63 accuracy" 与原文一致 |
| [19] | Che et al., GRU-D, Scientific Reports 8:6085, 2018 | ✅ 真实 | |
| [20] | Wu et al., Neurocomputing 623:129433, 2025 | ✅ 真实 | DOI 10.1016/j.neucom.2025.129433，作者/卷页对应无误 |
| [21] | Lu et al., Pattern Recognition 169:111885, 2026 | ✅ 真实 | DOI 10.1016/j.patcog.2025.111885 |
| [22] | Yun et al., Informatics 13(9):140, 2026 | ✅ 真实 | DOI 10.3390/informatics13090140；正文 61.01→65.00、42.63→50.31 与原文一致 |
| [23] | Geifman & El-Yaniv, SelectiveNet, ICML 2019, PMLR 97 | ✅ 真实 | |
| [24] | Hendrycks & Gimpel, ICLR 2017 | ✅ 真实 | |
| [25] | Zhang et al., Penn Action, ICCV 2013 | ✅ 真实 | 2,326 段/15 类/13 关节表述正确 |

### 4.3 正文数字与文献一致性抽查

- CCNet "AP up to +1.4 points" ✔；BATL "93.33% (5-fold)", "3.57M", "5.2 ms / 30 frames" ✔（限定见上）；Skelbumentations "+4.63 accuracy on UAV-Human" ✔；CRR "+3.99 / +7.68" ✔；Penn Action 规模与设定 ✔。
- 未发现张冠李戴（把 A 论文的结果写给 B）的情况。

---

## 5. 提交前修改清单（按优先级）

**P0（必须改，否则直接违反 Issue Sheet）**
1. 封面 `\studentemail` 仍为 `[insert university e-mail]` → 改为真实学校邮箱并重新编译（`main.tex` 第 45 行）。
2. 确认 PDF 为最终编译版本（当前 PDF 生成时间与 tex 修改时间接近，改后重导）。

**P1（影响引用与图表专业度）**
3. 修 reference [3]：二选一——改为 CVPR 2019 标题 "...for Human Pose Estimation"（保留 5693–5703），或改为 TPAMI 2020 标题 + 42(10):3344–3364。
4. Fig 3.1：`36-d body-scale normalised features` 与 `RF + LSTM probability fusion` 文字溢出框外，缩小字号/加宽节点；图下灰色说明字号过小，建议提至 `\footnotesize`。
5. Table 2.1：加宽 Data/Degradation 列，避免 "UAV-/Human"、"incomplete/skeletons" 硬断词；"Skelbumentations [18]" 与 "JHMDB" 分列排版。
6. [15] 补充 "BATL-only inference" 限定，避免把 5.2 ms 读成千帧端到端延迟。

**P2（可选加分）**
7. 补一段 Abstract（约 150–200 词）置于目录前，与 Counting/Phobia 范例对齐，便于评卷人 30 秒抓住贡献。
8. 在 3.5 或第 4 章明确"98.4% 属管线一致性、非泛化精度"已说明，可再补一句 RF/LSTM 单受试者结果的外推边界；如时间允许补一张失败案例/混淆矩阵小表，增强"完成工作"的实证观感。
9. 统一表 6.1 表头为 "Likelihood / Impact"，图 6.1 图注改为 "orange hatched bars"。
10. 参考文献补 DOI（可选）；[5][7] 补页码。

---

## 6. 一句话建议

在 12-22 15:00 截止前，**优先修掉封面邮箱和 [3] 错配、Fig 3.1 与 Table 2.1 的排版问题**；内容层面无需大改，若还有半天时间，补一个 200 词摘要 + 一小段"已完成工作的边界"说明，即可把这份报告稳稳落在 78–80 区间。
