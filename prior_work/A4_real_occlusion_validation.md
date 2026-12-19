# A4 与已有工作对照：12-10 真实录屏缺失/遮挡验证（冻结 v8.11 基线 vs A2.6 缺失感知链）

- 检索日期：2026-12-19（WebSearch：1 次 deep 多源综述 + 2 次 lite 定向；检索词见文末）
- 我们的完成物（A4.1）：
  - `activity_demo/eval_A4_real_occlusion.py`：把 12-10 两段真人双人录屏（`录屏2026-12-10 19.41.00.mov` 1941，146.4 s / 1810 帧 / 12.36 fps；`录屏2026-12-10 19.32.12.mov` 1932，163.8 s / 2064 帧 / 12.6 fps）裁 live 窗口（`WIN_1210=(0,66,3024,1964)`）后**同一帧只跑一次** YOLO 检测 / 幽灵过滤 / KeypointGuard / PersonCarry，把同一份 `kps_fed` 同时喂给两个独立 `PersonTracker`：
    - `both` = 冻结 v8.11 基线（RF + LSTM 平均 + 上半身专用头，与历史 `multi_person_live_1941.json` 逐项一致）；
    - `missing` = A2.6 `GatedMissingFusion`（A2.4 RF(A2.2)+LSTM_mask(A2.3) 缺失自适应融合 `w_rf(m)` + 在线质量门控 + `conf_low` 警示，`--model missing`）。
    - 每条终判段记录 `seg_stats`（`m_full`/`m24`/`vis_upper/anchor/wrist/lower/head`/`per_joint`）、`diag`（`pred/top/margin/conf_low/pred_rf/pred_lm/w_route/m/q_prob/gate_low`）；逐帧记录 `kp_profile` 与 `episodes`（关节缺失区间，gap 2 帧 / 按 fps 换算时间）。
  - `activity_demo/audit_A4_compare.py`：断言两模型段数/pid/t_end/seg_len 一致 → 逐段差异表 + 人工抽帧真值（`GT` 表内附证据描述）+ 分层统计 + 护栏/门控统计 → `results/fyp_A4_20261219/a4_audit.json/.txt`；证据抽帧 9 张在 `results/fyp_A4_20261219/stills/`。
  - 数据红线：两段录屏**只评测不训练**，冻结模型/特征/阈值均未改。
- 我们的结果（真实录屏，非合成退化）：
  - **1941**（54 段，both/missing 去重均 54、同段边界）：判定差 **3** 段 = 救回 1（#2 P2 @6.15 s，abstain→correct）+ 退化 2（#25 P1 @68.26 s、#53 P2 @129.56 s，correct→abstain）；护栏差 7 段；门控 **0 帧**触发（max q_prob 0.1319 < 0.197）；missing `conf_low` 20/54；KeypointGuard 顶替 160 人帧、carry 79；episodes P1 7 个（814 帧，最长 67.0–99.5 s 402 帧）/ P2 3 个（762 帧，最长 100.0–132.6 s 380 帧）。
  - **1932**（73 段，去重 both 69 / missing 68；missing 多 1 次重复播报 #56 maxseg）：判定差 **6** 段 = 救回 1（#57 P1 @115.44 s，abstain→correct）+ 退化 3（#26 P2 @51.97 s、#31 P2 @61.01 s，abstain→wrong；#54 P1 @110.04 s，correct→wrong）+ 两模型同错 1（#37 P2 @78.94 s，wrong→wrong）+ 混合真值 1（#40 P1 @87.03 s，both squat / missing uncertain，GT 为站立+深蹲+开合跳长段，无单一标签）；护栏差 7 段；门控 **0 帧**触发（max q_prob 0.0939）；missing `conf_low` 41/68；KeypointGuard 199 人帧、carry 57；episodes P1 9 个（1260 帧，最长 0.1–50.0 s 630 帧）/ P2 5 个（1022 帧，最长 0.6–50.8 s 626 帧）。
  - **合计 127 段**：判定差 9 段 —— 救回 2（abstain→correct）、退化 5（correct→abstain 2、correct→wrong 1、abstain→wrong 2）、两模型同错 1、混合 1。
  - 分层（基线段内缺失率 m）：1941 m=0 23 段 diff 1 / 0<m<0.30 21 段 diff 0 / m≥0.30 10 段 diff 2；1932 m=0 19 段 diff 3 / 0<m<0.30 35 段 diff 3 / m≥0.30 15 段 diff 0。**差异多数落在 m=0 或 m<0.30 段**（`w_route` 恒 0.50），不是缺失加权机制本身切换产生，而是重训成员在"干净但贴镜头/半身"输入上的聚合概率门槛（CONF_MIN=0.45 / 0.60）边界与护栏（`arms-still` / `press-no-overhead` / `routed-upper-head`）交互。
  - **结论（诚实）**：A2.6 缺失感知链在 12-10 真实录屏上**没有**整体优于冻结 v8.11（退化 5 段 vs 救回 2 段，且新增 2 段错答）；门控在两段真实桌面录屏上 0 误触发。

## 1. 检索结论（一句）

**"合成缺失去噪/遮挡增广在公开基准上有效、但迁移到真实遮挡会掉"在文献里已有明确结论**（UCF-19-Y-OCC、OccludeNet、Gym2D 等），我们检索范围内**未见**同型做法：把"冻结基线 vs 缺失感知融合链"放在**同一段真实录屏、同一帧、同一套切段/护栏**下逐段对账，并把救回/退化/新增错答/两模型同错/混合真值 + 护栏变化 + 门控误触发 + 抽帧证据一起报告。因此 A4 的贡献定位是**评测/审计口径 + 带证据的负结果**，不是算法上胜过文献。

## 2. 最接近的已落实工作（截至 2026-12-19 检索）

| 工作（出处） | 设定 | 报告结果（检索摘要所载） | 与 A4 的关键差异 / 对照点 |
|---|---|---|---|
| **RA-GCN**（Song et al., IEEE TCSVT 2020；CVPRW 2019 雏形） | 骨架动作识别，训练期随机激活部位/帧（dropout） | NTU-60 上训练期做部位/帧删除，极端删帧下大幅掉点（摘要：80.7→24.0 量级），加 RA 后明显回升 | **合成**删除 + 公开数据集 + 单模型；不涉及真实录屏里"冻结基线 vs 互补链"逐段对账 |
| **PoseConv3D**（Duan et al., CVPR 2023） | 3D-CNN 骨架识别；FineGYM 随机删点 p=0→1 | 随机删点比例升到 1 时 3D-CNN 掉 <1%，GCN 掉 14.3%；"鲁棒训练"在干净数据上 −1.1% | 同：合成缺失；结论是模型族差异，不是真实遮挡验证 |
| **SHARDeg**（丢帧强度基准） | NTU-120 上按丢帧强度矩阵评测 5 类模型（GCN/Transformer 等） | 系统报告不同架构随丢帧强度的退化曲线 | 合成丢帧、公开集；无逐段人工真值与弃答/护栏分解 |
| **UCF-19-Y-OCC**（NeurIPS 2023 Datasets & Benchmarks） | 真实遮挡视频动作识别基准 | 结论：遮挡数据增广有帮助，但**不能很好泛化到真实世界遮挡** | 视频级 RGB 动作识别，不是骨架事件驱动；**结论方向与我们的负结果一致**，但任务/指标/规模不同，不可并排比数字 |
| **OccludeNet**（真实遮挡动作识别，2023/2024） | 真实遮挡基准 + 合成遮挡训练对照 | 合成遮挡训练峰值约 24.53% | 同上；非骨架缺失融合路线 |
| **NTU `samples_with_missing_skeletons`（179 样本）+ ROC-GCN** | 唯一接近"真实骨架缺失"的公开小子集 | ROC-GCN 相对基线 +3.36 pp | 只有 179 样本、NTU 采集；无同帧双模型对账，无弃答/护栏代价 |
| **IKEA ASM**（装配动作基准） | 真实装配场景、OpenPose 关键点 | OpenPose PCK 52.6%，遮挡/自遮挡是关键点低质量主因 | 任务域（装配）与指标（PCK）不同；说明真实遮挡下关键点质量差是公共问题 |
| **UAV-Human**（CVPR 2021） | 无人机视角动作识别（数据需申请/NDA） | 遮挡/小目标/视角变化是主要难点 | 数据不可自由获取、任务口径不同，无法同口径比较 |
| **Gated SRM**（Sensors 2026）/ **HGCL** / **E-STGCN** | 遮挡/低质量骨架的门控/图/时序方法 | 在遮挡基准上各自涨点；Gated SRM 记录姿态置信度失准现象 | 方法层、报基准均值；未见"冻结基线 vs 缺失链"在真实录屏的逐段救回/退化报告 |
| **Gym2D / Khanal & Zhou**（2026） | 骨架动作真实域评估 / 风险–覆盖 | NTU→真实零样本 1.6%；50% 覆盖风险 99.6% | 用于警示"基准数字≠真实"（与 A2.6 记录复用） |
| **PartialVisGraph**（CVPR 2024） | 相机视场（FoV）模拟：出画/部分可见的骨架图方法 | 针对模拟 FoV 缺失设计图结构 | 仍是**模拟**出画；我们的 episodes（贴镜头/头腿出画/半身）是真实录屏分布 |

## 3. 对齐口径

- **可比**：无。A4 的 127 段来自两段自录桌面录屏（同一房间、同一对人、同一天、12.4 fps），指标是逐段判定（正确/弃答/错答/护栏/门控），不是公开基准的 accuracy/macro-F1/mAP/PCK。
- **仅机制/评测口径对照**：①"合成缺失鲁棒→真实遮挡退化"这一结论方向（与 UCF-19-Y-OCC、OccludeNet、Gym2D 一致）；②"真实缺失基准极小、多为合成扰动"（NTU missing 179 样本 vs 我们的 127 段）；③"置信度/质量门控 + 拒判代价"（与 Gated SRM、Khanal & Zhou 的警示一致）。
- **不可比**：所有具体数字（RA-GCN / PoseConv3D / SHARDeg / OccludeNet / NTU missing 等）与我们的逐段计数不可并排。

## 4. 可记录的优越点（站得住，附证据/范围/减弱条件）

1. **同帧双模型逐段对账 + 正负结果全量分解（评测口径空白）**：同一份检测/顶替/接力后的关键点同时喂两个独立跟踪器，保证两模型段边界、pid、段长完全一致，差异只来自模型；对 127 段逐条给出救回/退化（correct→abstain、correct→wrong、abstain→wrong）/两模型同错/混合真值，并附护栏变化 14 段、门控误触发、`conf_low` 20/54 与 41/68、逐帧 episodes 与 9 张抽帧证据。
   - 证据：`results/fyp_A4_20261219/a4_audit.json/.txt`、`a4_eval_{1941,1932}.json`、`stills/`、`README.md`。
   - 适用范围：12-10 19:41（54 段）与 19:32（73 段）两段录屏。
   - 减弱条件：非公开基准，样本 2 段/127 段；GT 为人工抽帧判定，长段 #40 无单一标签；第二段 1932 是首次在 v8.11 链上重跑，无同链历史对照。
2. **带抽帧证据的"合成鲁棒→真实退化"负结果，并定位差异来源**：A2.2–A2.6 在合成扰动上 clean/S1 0.989–1.000、重档 7 条件均值 0.837（A2.6），但在真实录屏上 9/127 段变判、退化 5 段（其中 #26/#31 由弃答变新错答、#54 由正确变错答）、仅救回 2 段；并指出差异集中在 m=0（4/9）与 0<m<0.30 段（3/9），不是缺失加权本身，而是聚合概率门槛与护栏在贴镜头/半身输入上的交互。这与 UCF-19-Y-OCC"增广有助但不泛化到真实遮挡"、Gym2D"NTU→真实 1.6%"同向，属于少数带逐段真值/抽帧证据的负结果。
   - 证据：`a4_audit.txt` 差异 9 段明细 + `stills/` 对应 9 段（#2/#25/#53、#26/#31/#37/#40/#54/#57）。
   - 适用范围：仅这两段录屏、这条 A2.6 链（seed42）；不证明合成鲁棒方法一概无效，也不能把退化全部归因于"遮挡"（episodes 主因是贴镜头/头腿出画/半身）。
   - 减弱条件：未做 A4.2 受控手/物遮挡录制；差异段数小（9），未做多人独立标注与置信区间。
3. **门控在两段真实录屏上 0 帧误触发（补充实测，不单独作优势）**：1941 max q_prob 0.1319、1932 0.0939，均 < 阈值 0.197，0 帧 `gate_low`。仅为桌面 mov 录屏（非摄像头码流、非 mp4v 重编码），按 §README 红线不能宣称"真实场景零误触发"。

## 5. 未占优 / 不可比（必须同页写明）

- **整体结论未占优**：A2.6 缺失链在真实录屏上退化（5）多于救回（2），另有 1 段两模型同错、1 段混合；**不能声称在真实录屏上优于冻结 v8.11**。
- **无公开基准 / 不同口径**：127 段自录桌面录屏 vs RA-GCN/PoseConv3D/SHARDeg 的 NTU/FineGYM、UCF-19-Y-OCC/OccludeNet、IKEA ASM PCK、UAV-Human；数字不可比。
- **"合成→真实不迁移"不是我们发现**：文献（UCF-19-Y-OCC、OccludeNet、Gym2D）早已报告，A4 只是用自己的管线复述并给出了逐段证据。
- **无受控遮挡录制（A4.2 未做）**：无法把退化/救回单独归因于手/物遮关节；现有 episodes 主要是贴镜头（头/踝出画）、半身、离场。
- **样本与标注限制**：两段同一房间/同两人/同一天；GT 为人工抽帧，部分长段多动作混合（#40）；1932 首次在 v8.11 链重跑；单 seed（seed42），无 3-seed 方差。
- **真实码流未验**：门控只在桌面录屏上 0 误触发；真实摄像头/换房间/重编码码流下的阈值重标与误报率仍缺。

## 6. 若要在"数字上真的胜过"还缺什么

1. **A4.2 受控遮挡录制**（5–10 条：手/物遮肩、肘、腕、膝等关节，记录遮挡区间，≥2 人不同动作），把"遮挡"与"半身/贴镜头/离场"分离后再评。
2. **第二轮独立真实双人录屏**（≥5–10 段、换房间/光照/机位/人），并做双人独立标注 GT（至少 2 人标注 + 一致性），给出逐段救回/退化 + 置信区间。
3. **在公开真实遮挡基准上复现**（UCF-19-Y-OCC / OccludeNet，或 NTU `samples_with_missing_skeletons`）：同数据集同指标 macro-F1/accuracy，才能与文献数字并列。
4. **先修边界再比**：让缺失链在 m=0 段与冻结 v8.11 逐段等价（合成 clean test 100% 一致回归），只保留"确实由缺失机制产生的变化"，再做真实录屏对照；否则差异只是聚合门槛/护栏噪声。
5. 真实摄像头/重编码码流上重标门控阈值并报误报/触发率（risk–coverage 曲线）。

## 检索词（可复现）

- deep：`Survey prior published work and open-source evaluations on skeleton/pose-based human action recognition robustness to missing or occluded keypoints, specifically comparing synthetic joint/frame dropout or synthetic occlusion training against real-world occlusion or real video evaluation, including reported synthetic-to-real gaps, real occlusion benchmarks, half-body or out-of-frame keypoint handling, and confidence-based rejection/abstention, noting datasets, metrics and limitations.`
- lite：`skeleton action recognition occluded keypoints real occlusion synthetic dropout sim-to-real gap`
- lite：`pose-based action recognition missing keypoints confidence rejection abstention real video evaluation`（本轮返回空）

> 注：上表数字来自 WebSearch 摘要，写入论文前需回原文 PDF/仓库复核具体数值与实验设定。
