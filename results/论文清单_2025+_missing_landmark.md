# Missing Landmark 论文清单（2025 年起 · 顶会优先）

> 检索日期：2026-12-11。检索口径：2025-01 至今，优先 CVPR / ICCV / NeurIPS，辅以 WACV / 顶刊。
> **核实等级**：
> - ✅ 已核实 = CVF Open Access / papers.nips.cc 官方页面拿到完整著录（作者、页码、年份）
> - 🟡 较可靠 = 检索索引（Google Scholar 著录含页码）+ 论文解读站一致，未读原文
> - ⚠️ 待核实 = 仅见于聚合站/博客，venue 未在官方页面确认，**引用前必须核**
> 本清单只保证"论文存在且方向对"，**数字与结论未逐一读原文核对**，写进论文前须读 PDF。

---

## 0. 先分清三个被混在一起的问题

导师问 "missing landmark detection"，但文献里这是三条不同的线，混着读会白读：

| 子问题 | 定义 | 代表工作 | 对我们 |
|---|---|---|---|
| **A. 缺失/不可见判定** | 判断某关键点是否可信（visibility / presence） | ProbPose (CVPR'25)、EvaPose (CVPR'26)、ORFormer (WACV'25) | 我们的 conf 门控就在做这件事，但用的是 YOLO 原始 conf（未校准） |
| **B. 缺失补全** | 预测缺失点的位置 | HiPART (CVPR'25)、DPoser-X (ICCV'25)、Di²Pose (NeurIPS'24) | 我们的 hold 补全是最低配版本，要升级的就是这条 |
| **C. 缺失下仍能识别** | 不补，直接鲁棒识别 | GFP (ICCV'25)、Grounding FM+3D pose (NeurIPS'25)、MSPAST-GCN (EAAI'25) | 我们的"分流/拒判"属于这条，但没人做在线路由 |

**结论：我们的架构 = A 的判据 + B 的补全 + C 的兜底三者串成因果链**——这正好解释了为什么单看任何一篇都觉得"我们没创新"。

---

## 1. P0：必读三篇（决定论文 method 怎么写）

### 1.1 EvaPose / Egocentric Visibility-Aware HPE — CVPR 2026 🟡
- arXiv 2602.23618；数据集 Eva-3M（3.0M 帧，435K 帧带 visibility 标注）
- **做什么**：显式预测每个关节的 visibility 分数，用 visibility 加权 loss，并用 VQ-VAE 姿态先验约束不可见点；可见点 MPJPE 49.8→34.2mm。
- **为什么必读**：它的核心主张就是我们的哲学——"**visibility 不是副产品，是一等公民**"。我们 v8 系列整套 conf 门控（腿部 fresh 占比、肩 y 行程、分流）本质是手工版 visibility-aware 决策。
- **对我们的直接启发**：给 YOLO 特征加一个轻量 **visibility head**（17 维二分类），比用原始 conf 做阈值门控更稳——这是我们 v8.6 之后最值得做的一次结构升级，且 300 样本可训（二分类比动作分类简单）。
- **读时回答**：① visibility 标签怎么来的（人工标注还是阈值生成）？② 加权 loss 具体形式？③ 去掉 visibility 组件后可见点误差涨多少（它报了 45.8→53.5mm，我们要的就是这种消融格式）？
- **风险**：egocentric 场景 + SMPL + 大数据，不能照搬；只取"visibility 显式建模 + 加权"两件事。

### 1.2 ProbPose — CVPR 2025, pp. 27124-27133 ✅
- Purkrabek & Matas。每个关键点输出：激活窗内**校准过的 presence 概率** + 窗外概率 + visibility 预测；提出 CropCOCO 数据集与 Ex-OKS 指标（把 OKS 扩展到画面外点）。
- **为什么必读**：两件事直接可用——① **"点出画/被裁"是它专门定义的评测问题**，我们 `sim_occlusion.py` 裁 30% 的探底协议本质就是它的 out-of-image 场景，可以直接引它的 Ex-OKS 做更规范的指标；② 它证明**热图 conf 未校准**（uncalibrated），这正是我们 CONF_MIN=0.45 需要拍脑袋标定的原因。
- **读时回答**：① presence 概率怎么校准（用什么监督）？② Ex-OKS 公式能否直接套我们的裁剪探底？③ 它给 out-of-image 点的增益在 OCHuman 上多少？
- **价值**：把"我们的 conf 阈值是拍的"升级成"我们的 conf 不可靠，故做校准/或多信号融合"——论文里这是加分不是减分。

### 1.3 GFP（Towards Efficient General Feature Prediction in Masked Skeleton Modeling）— ICCV 2025, arXiv 2509.03609 🟡
- **做什么**：masked skeleton modeling 不再重建关节坐标，改为预测多尺度**高层语义特征**；训练比标准 masked 建模快 6.2×。
- **为什么必读**：这是我们"masked 自监督补全（方案 A）"的最新参照。它说明纯坐标重建（我们原计划）**语义监督弱**——但注意它的目标是表征学习，不是补全精度。
- **关键判断**：我们要的是"补出来的坐标准不准"，不是"表征好不好"，所以**不能用 GFP 替代方案 A，但可以把它当对比论证**：说明我们选坐标级重建是为了直接喂下游分类器。
- **读时回答**：它的 mask 比例与 mask 策略（关节级/帧级）是多少？在 NTU 上需要多少样本？

---

## 2. P1：补全方法谱系（B 线，写 related work 用）

### 2.1 HiPART — CVPR 2025, pp. 16807-16817 🟡
- Hierarchical Pose AutoRegressive Transformer：把稀疏 2D 姿态**生成式稠密化**，用自回归 transformer 补出密集 2D pose，再 lift 到 3D，专治遮挡。
- **对我们**：证明"生成式补 2D 表征再判"这条路成立；但它是 2D→3D lifting 的前置模块，参数量大。
- **踩点**：它需要"稠密 2D 真值"监督（数据集自带），我们只有 17 点 → 不可直接搬。

### 2.2 DPoser-X — ICCV 2025 Oral ⚠️（venue 待核实）
- 扩散式人体姿态先验，**即插即用**，可做姿态补全（含被遮挡的手部）、稀疏/含噪关键点恢复。
- **对我们**：如果论文要做"生成式补全"对比，它是最强的先验型 baseline；但它只保证"人体学合理"，不保证"符合当前动作时序"——正是我们时序补全的差异化点。

### 2.3 Di²Pose — NeurIPS 2024 🟡（**2024，不合"2025 起"口径，仅作补充**）
- 离散扩散 + 姿态量化，把搜索空间限制在物理可行姿态，专攻遮挡 3D HPE（H36M / 3DPW-Occ）。

### 2.4 EgoForce — NeurIPS 2026 🟡
- Diffusion Forcing + **噪声鲁棒插补**，严格因果/流式约束下在线重建全身运动，处理稀疏、噪声、间歇观测。
- **为什么值得一看**：它是**唯一把"在线/流式"当第一约束的**（我们的事件驱动 + 逐帧补全正是这个场景）。它的"时间非对称噪声调度"思想可以解释我们"为什么不能等未来帧"。
- **踩点**：diffusion 多步推理，延迟不可能满足我们 <1s 首报。

### 2.5 Ego-HMB — NeurIPS 2026 ⚠️
- 从两端点第一人称图生成中间 3D 运动的"motion bridging"（in-betweening）。思路可借，场景不适用（我们单目固定相机）。

---

## 3. P1：缺失下的识别（C 线，写 related work + 对比）

### 3.1 Grounding Foundational Vision Models with 3D Human Poses — NeurIPS 2025, arXiv 2511.05622 🟡
- V-JEPA 2 视觉特征 + CoMotion 3D 骨架 交叉注意力融合，在**高遮挡**动作识别基准（UCF-19-Y-OCC）上超单模态。
- **对我们**：这是"多模态融合抗遮挡"的最新代表，也是我们**必须解释为什么不走多模态**的靶子（理由：边缘部署、单目、无 3D 真值、300 样本）。
- **踩点**：它需要 3D 骨架（CoMotion 预测），我们是 2D + 轻量模型。

### 3.2 MSPAST-GCN — Engineering Applications of AI 2025 ✅（期刊，非顶会）
- 多流部位感知 ST-GCN + Input Inhibition（处理不完整骨架）+ 预测分数抑制。
- **对我们**：**最接近"我们做的事"的期刊工作**——抑制不可靠输入而非补全。必须引、必须写差异（它抑制特征，我们做在线路由 + 拒判 + 可解释提示）。

### 3.3 VOccl3D — ICCV 2025, pp. 7350-7360 ✅
- 真实遮挡视频 benchmark（3D pose+shape），并**微调 YOLO11** 提升遮挡下检测，构建端到端遮挡鲁棒系统。
- **为什么重要**：① 它是"遮挡 benchmark"的现成引用；② 它明确用了 YOLO11 做遮挡下检测——与我们同底座，引用它可支撑"我们为何也要处理检测端缺失"。
- **用法**：intro 里"遮挡是公认未解问题"的最佳引证。

---

## 4. P2：邻域参考（一句话带过即可）

| 论文 | venue | 一句话 | 用途 |
|---|---|---|---|
| ORFormer | WACV 2025 ✅ | 人脸关键点：检测不可见区域并从可见部分恢复特征（messenger token） | "先判可见性再恢复"的跨领域先例，可引 1 句 |
| PoseFuse3D-KI | NeurIPS 2025 ✅ | 3D 引导的人体关键帧插值（视频帧级） | in-betweening 的 SOTA 参照，说明"帧级生成"与我们"骨架级补全"的区别 |
| PHAC | CVPR 2026 ✅ | 可提示的人体非模态补全（图像级） | amodal completion 线，仅背景 |
| SCNCF | ESWA 2025 ✅ | 置信反馈 + 强相关节点推被遮挡关节，低分输出打回重算 | 期刊级"confidence feedback"先例，与我们的拒判/重判机制可对照 |
| Hand Visibility Detector | venue 待核实 ⚠️ | 把"逐关节可见性估计"独立成任务，冻结主干 mAP 0.931 | 若要做 visibility head，这篇是可行性证据 |
| ComPose | CVPR 2026 ✅ | 物体（非人体）姿态补全 | 不适用，仅说明 completion 是热门范式 |

---

## 5. 三段式结论（写论文可直接用）

1. **A 线（判定）已成熟**：visibility/presence 被显式建模（ProbPose 校准 presence、EvaPose 把 visibility 当一等公民）。→ 我们不该再声称"用 conf 做门控"是创新，而应声称"**我们把这套判据接到在线决策上**"。
2. **B 线（补全）走生成式/大模型**：HiPART、DPoser-X、Di²Pose、EgoForce 全是 diffusion/自回归 + 大数据。→ **300 样本 + 边缘延迟**这个约束下，轻量时序插补（方案 A）是合理且必要的选择，不是退让。
3. **C 线（识别）走多模态融合**：Grounding+3D pose、MSPAST-GCN。→ 我们要写清"不融合的理由"，并把"**补→绕→拒 的在线因果链**"作为唯一没人占的位。

**空位依然成立**，但表述必须改：不是"我们发现缺失要处理"，而是"**现有工作分别解决判定、补全、鲁棒识别，但没有把它们串成运行时决策**"。

---

## 6. 阅读顺序与时间盒（建议）

| 顺序 | 论文 | 时长 | 产出 |
|---|---|---|---|
| 1 | ProbPose (CVPR'25) | 半天 | 决定我们用不用 Ex-OKS 评测、conf 是否要校准 |
| 2 | EvaPose (CVPR'26) | 半天 | 决定要不要加 visibility head（我倾向：加，v9 做） |
| 3 | GFP (ICCV'25) | 2 小时 | related work 里"masked 建模"这一段写准 |
| 4 | VOccl3D (ICCV'25) + MSPAST-GCN (EAAI'25) | 各 1 小时 | intro/related work 引证 + 差异化句 |
| 5 | EgoForce (NeurIPS'26) | 1 小时 | 支撑"在线/因果"约束的正当性 |

读法不变：**每篇只回答清单里给它列的问题**，读完答不上就是没读。

---

## 7. 待办（本清单派生）

- [ ] 核对 ⚠️ 标记论文的最终 venue（DPoser-X、Ego-HMB、Hand Visibility Detector）
- [ ] 读 ProbPose 后：把 `sim_occlusion.py` 的指标从"判对段数"升级为可报 Ex-OKS 的口径
- [ ] 读 EvaPose 后：评估 visibility head 的可行性与标注成本（我们可自动生成标签：conf 阈值 + 人工抽检）
- [ ] 等导师论文包，若与本文冲突以他的为准
