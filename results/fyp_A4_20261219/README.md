# FYP Track A / A4 —— 12-10 真实录屏缺失/遮挡验证（2026-12-19）

状态：A4.1 已产出，等用户审核；**未改模型/特征/阈值/训练数据**（冻结基线 v8.11 + A2.6 `--model missing` 原样复用；两段录屏**只评测不训练**）。
A4.2（受控遮挡录制 5–10 条手/物遮关节，或引用 image-level patch 结果）**本步未做**，按清单"若 Asad 要"再补。

## 这一步做什么

清单 A4：**真实缺失/遮挡验证（FYP 的 evidence）**——
A4.1 用 12-10 真实录屏里已有的遮挡 / 半身 / 贴镜头片段，在改动前后对比（哪些段被救 / 变差），输出审计表。

做法：同一帧只跑一次 YOLO 检测 / 幽灵过滤 / KeypointGuard / PersonCarry，把同一份 `kps_fed` 同时喂给两个独立的 `PersonTracker`：
- `both` = **冻结 v8.11 基线**（RF + LSTM 平均 + 上半身专用头；1941 输出与历史 `results/metrics/multi_person_live_1941.json` 逐项一致：54 段、去重 54、routed-upper-head 10、press-no-overhead 5、pool-fail 2、uncertain 4、standing 6/arms 10/curl 17/press 7/squat 6/jj 4）；
- `missing` = **A2.6 缺失感知链**（A2.2 RF + A2.3 LSTM+mask 的 A2.4 缺失自适应融合 `w_rf(m)` + 在线质量门控 `OnlineQualityGate` + `conf_low` 警示，seed42）。

两个跟踪器的检测、跟踪、切段、护栏输入完全相同 → **差异只来自模型**。每段记录 `m_full`（全段平均缺失率）、`m24`、`vis_*`、`diag`（成员预测 / `w_route` / `conf_low` / `q_prob`）；逐帧记录 17 点可见性画像与关节缺失 episodes；差异段逐条抽帧人工判 GT（抽帧证据在 `stills/`）。

## 审计表（主表）

| 项目 | 19:41（1941） | 19:32（1932，首次在 v8.11 链上重跑） |
|---|---:|---:|
| 视频 / 时长 / 总帧 / 帧率 | `录屏2026-12-10 19.41.00.mov` / 146.4 s / 1810 帧 / 12.36 fps | `录屏2026-12-10 19.32.12.mov` / 163.8 s / 2064 帧 / 12.6 fps |
| 帧抽样（自动 `frame_skip` / `stride`） | 1 / 1 | 1 / 1 |
| 终判段数（both 去重 / missing 去重 / 总） | 54 / 54 / 54 | 69 / 68 / 73 |
| 重复播报（both / missing） | 0 / 0 | 4 / 5（missing 多 #56 maxseg 续段 1 次） |
| **判定差** | **3** | **6** |
| — 救回（abstain→correct） | 1（#2 P2 @6.15 s） | 1（#57 P1 @115.44 s） |
| — 退化 | 2（#25、#53 correct→abstain） | 3（#26、#31 abstain→wrong；#54 correct→wrong） |
| — 两模型同错（wrong→wrong） | 0 | 1（#37 P2 @78.94 s） |
| — 混合真值（单标签 vs 弃答） | 0 | 1（#40 P1 @87.03 s） |
| 护栏差段数 | 7 | 7 |
| 质量门控触发帧 / max q_prob（阈值 0.197） | 0 / 0.1319 | 0 / 0.0939 |
| missing `conf_low` 段数 | 20 / 54 | 41 / 68 |
| KeypointGuard 顶替（人·帧） | 160 | 199 |
| PersonCarry 接力（人·帧） | 79 | 57 |
| episodes 缺失区间（P1 / P2） | P1 7 个·814 帧（最长 67.0–99.5 s，402 帧）；P2 3 个·762 帧（最长 100.0–132.6 s，380 帧） | P1 9 个·1260 帧（最长 0.1–50.0 s，630 帧）；P2 5 个·1022 帧（最长 0.6–50.8 s，626 帧） |
| **结论** | 救回 1 / 退化 2 | 救回 1 / 退化 3 / 两错 1 / 混合 1 |

**合计 127 段**：判定差 9 段（救回 2、退化 5、两模型同错 1、混合 1）。**missing 链在这两段真实录屏上没有整体优于冻结 v8.11**，且新增 2 段错答（#26、#31）。

## 逐段判定差异（9 段，人工抽帧 GT）

| 视频 | # | 人 @ t_end | 段长 | m_full | 冻结基线 both | missing 链 | 人工 GT（抽帧证据） | 结果 |
|---|---|---:|---:|---:|---|---|---|---|
| 1941 | 2 | P2 @6.15 s | 25 | 0.3647 | uncertain 0.494（raw curl） | **standing 0.555**（raw squat，routed-upper-head） | standing（4.1–6.1 s 双臂下垂站立，cy Δ0.028；头/踝出画） | **rescued**（abstain→correct） |
| 1941 | 25 | P1 @68.26 s | 27 | 0.0 | **standing 0.5787**（raw standing） | uncertain 0.5762（raw curl，arms-still） | standing（66.1–68.3 s 静止站立、双臂垂放） | **degraded**（correct→abstain） |
| 1941 | 53 | P2 @129.56 s | 29 | 0.4118 | **biceps_curl 0.5694**（raw press，press-no-overhead） | uncertain 0.3737（raw press，无护栏） | biceps_curl（127.1–127.7 s 屈肘抬手至肩侧） | **degraded**（correct→abstain） |
| 1932 | 26 | P2 @51.97 s | 34 | 0.0796 | uncertain 0.5263（raw squat） | **squat 0.765**（raw squat 同判，聚合概率过 0.45） | standing（49.2–52.0 s 站立不动，cy Δ0.049） | **degraded**（abstain→wrong） |
| 1932 | 31 | P2 @61.01 s | 29 | 0.0 | uncertain 0.3618（raw press） | **biceps_curl 0.5927**（raw curl） | standing（58.7–60.9 s 站立、双臂垂放） | **degraded**（abstain→wrong） |
| 1932 | 37 | P2 @78.94 s | 79 | 0.0 | shoulder_press 0.4875（raw press） | jumping_jack 0.5332（raw jj） | arms_raised（72.4–75.6 s 双臂直举过头→放下；踝 y 恒 0.95、膝距 0.06，无跳） | **both_wrong**（wrong→wrong） |
| 1932 | 40 | P1 @87.03 s | 142 | 0.0824 | squat 0.6233（raw squat） | uncertain 0.5294（raw jj） | mixed（75.5–87.0 s 长段含站立 + 深蹲 79.6–80.4 s + 开合跳 83.6–84.4 s，无单一真值） | **ambiguous**（单标签 vs 弃答） |
| 1932 | 54 | P1 @110.04 s | 98 | 0.1837 | **arms_raised 0.5638**（raw squat，routed-upper-head） | biceps_curl 0.7947（raw curl） | arms_raised（104.7–106.5 s 双臂直举过头/侧平举，无屈肘） | **degraded**（correct→wrong） |
| 1932 | 57 | P1 @115.44 s | 16 | 0.0 | uncertain 0.4276（raw standing） | **biceps_curl 0.6277**（raw curl） | biceps_curl（113.7–115.3 s 双臂屈肘抬至肩高再放下，弯举一次） | **rescued**（abstain→correct） |

抽帧证据：`stills/1941_seg{2,25,53}_*.jpg`、`stills/1932_seg{26,31,37,40,54,57}_*.jpg`。

**读法（关键）**：9 段中 7 段 `m_full` 为 0 或 <0.30（`w_route=0.50`），差异不是缺失加权机制切换产生，而是重训成员（A2.2 RF / A2.3 LSTM+mask）在"干净但贴镜头 / 半身"输入上的聚合概率门槛（0.45 / 0.60）边界与护栏交互：例如 #26 两模型 raw 都判 squat，missing 聚合概率过 0.45 就从弃答变错答；#25/#31/#54/#57 则是 missing 的 raw 与基线的 raw 不同（成员在非缺失分布上行为不同）。

## 护栏差异（14 段，判定大多未变）

| 视频 | 段 | 基线护栏 → missing 护栏 | 判定变化 |
|---|---|---|---|
| 1941 | #2 P2 @6.15 s | None → routed-upper-head | uncertain → standing（救回） |
| 1941 | #25 P1 @68.26 s | None → arms-still | standing → uncertain（退化） |
| 1941 | #28 P1 @73.35 s | None → routed-upper-head | curl → curl（同判） |
| 1941 | #30 P1 @75.70 s | None → routed-upper-head | curl → curl（同判） |
| 1941 | #38 P1 @92.04 s | None → routed-upper-head | curl → curl（同判） |
| 1941 | #42 P2 @103.52 s | None → arms-still | uncertain → uncertain（同判） |
| 1941 | #53 P2 @129.56 s | press-no-overhead → None | curl → uncertain（退化） |
| 1932 | #42 P1 @89.73 s | routed-upper-head → None | curl → curl（同判） |
| 1932 | #45 P2 @93.70 s | routed-upper-head → None | curl → curl（同判） |
| 1932 | #47 P2 @98.46 s | routed-upper-head → None | curl → curl（同判） |
| 1932 | #51 P1 @104.88 s | routed-upper-head → None | curl → curl（同判） |
| 1932 | #52 P1 @107.42 s | routed-upper-head → None | curl → curl（同判） |
| 1932 | #54 P1 @110.04 s | routed-upper-head → None | arms_raised → curl（退化） |
| 1932 | #55 P2 @114.01 s | None → arms-still | uncertain → uncertain（同判） |

## 分层统计（按基线段内缺失率 `m_full`）

| 层 | 1941：段数 / 判定差 / missing `conf_low` / both uncertain | 1932：段数 / 判定差 / missing `conf_low` / both uncertain |
|---|---|---|
| m = 0 | 23 / 1 / 3 / 0 | 19 / 3 / 9 / 1 |
| 0 < m < 0.30 | 21 / 0 / 11 / 1 | 35 / 3 / 19 / 1 |
| m ≥ 0.30 | 10 / 2 / 6 / 2 | 15 / 0 / 13 / 3 |

## 真实缺失形态盘点（不是合成退化）

- **1941**：episodes 的"低可见"（v<17 点或肩/髋/腕<0.30）集中在 **贴镜头 / 出画**：P1 最长 67.0–99.5 s（402 帧，膝/踝/耳低）、P2 最长 100.0–132.6 s（380 帧，肩/髋等 16 点低，整个人贴近镜头）；另有 0–28.6 s / 0–30.4 s 贴镜头段。KeypointGuard 顶替 160 人·帧、PersonCarry 接力 79 人·帧。
- **1932**（本轮首次在 v8.11 链上跑）：P1 9 个 episodes 共 1260 帧（最长 0.1–50.0 s 630 帧，踝/耳/眼/膝/鼻/右髋低）；P2 5 个共 1022 帧（最长 0.6–50.8 s 626 帧，含肩/髋/肘/腕）；KeypointGuard 199、carry 57。
- 两段**真实手/物遮关节**只有极短片段（1941 22.9–23.3 s P1 手臂扫过 P2 左肩 6 帧，已在 v8.11 审计），长 episodes 本质是贴镜头/半身/出画，不是遮挡。因此 A4.1 评的是"真实录屏的缺失形态谱"，不是受控遮挡。
- 质量门控在两段均 **0 帧触发**（max q_prob 0.1319 / 0.0939 < 阈值 0.197）→ A2.6 与 A2.4 在这两段上等价（`--no-gate` 结果相同）。missing 链的 `conf_low` 警示在 20/54 与 41/68 段触发（设计内：低缺失 + 成员不一致时提示，不代表判错）。

## 看结果时要记住的（诚实局限）

1. **负结果**：missing 链退化 5 段（含 2 段新错答 #26/#31、1 段由对变错 #54），只救回 2 段（#2/#57）→ **不能声称在真实录屏上优于冻结 v8.11**。
2. **GT 人工抽帧**：9 段差异段按抽帧人工判 GT（证据图在 `stills/`）；#40 长段含多种动作，无单一标签（记 ambiguous）；1932 是首次在 v8.11 链上重跑，没有同链历史对照。
3. **差异来源**：多数差异段 m=0/低 m，来自重训成员在"干净但贴镜头/半身"输入上的概率门槛与护栏交互，而非缺失加权（`w_route=0.50`）——A2.2/A2.3 成员在非缺失分布上相对冻结模型有偏移。
4. **样本小**：仅 2 段录屏（127 段、9 差异段）、同一房间/同两人/同一天、单 seed（seed42）。
5. **无 A4.2 受控遮挡录制**：不能把退化/救回归因于"遮挡"本身。
6. **门控只在桌面 mov 录屏上验证**（非摄像头码流、未重编码）→ 0 误触发不能外推为真实场景零误触发。

## 与已有工作对比（用户定规，2026-12-19）

记录在 `prior_work/A4_real_occlusion_validation.md`（1 deep + 2 lite 检索）：
- 文献同向结论：UCF-19-Y-OCC（NeurIPS 2023）"遮挡增广有帮助，但不能很好泛化到真实世界遮挡"；OccludeNet 合成遮挡训练峰值约 24.53%；Gym2D NTU→真实零样本 1.6%；NTU `samples_with_missing_skeletons` 仅 179 样本（ROC-GCN +3.36 pp）。同类鲁棒工作（RA-GCN、PoseConv3D、SHARDeg 等）多在合成删除上评测。
- **可记录优越点 2 条**：① 同帧双模型逐段对账 + 正负结果全量分解（救回/退化/新错答/两错/混合 + 护栏变化 + 门控 + 抽帧证据），检索范围内未见同型做法；② 带抽帧证据的"合成鲁棒→真实退化"负结果并定位差异来源（m=0/低 m 段门槛与护栏交互，非缺失加权）。
- **补充实测（不作优势）**：门控在 2 段真实桌面录屏 0 帧误触发（范围极窄）。
- **未占优/不可比 6 项**：整体未占优（退化多于救回）、无公开基准/口径不同、"合成不迁移真实"非新发现、无受控遮挡录制、样本与标注限制、真实码流未验。

## 文件与复现

| 文件 | 说明 |
|---|---|
| `activity_demo/eval_A4_real_occlusion.py` | **新增**：A4 双模型同帧逐段对账评测（同一次检测/顶替/接力，同份 `kps_fed` → 两个独立 tracker；段级 `seg_stats`/`diag`、段级护栏/duplicate、逐帧可见性画像、episodes、门控统计） |
| `activity_demo/audit_A4_compare.py` | **新增**：读 `a4_eval_*.json` → 一致性断言 + 人工抽帧 GT 表 + 差异/护栏/分层/门控统计 → `a4_audit.json/.txt` |
| `a4_eval_1941.json` / `a4_eval_1932.json` | 评测原始落盘（含全部段与 1810 / 2064 帧画像） |
| `a4_eval_1941.log` / `a4_eval_1932.log` | 运行日志（`.log` 默认为 gitignore，本机可查） |
| `a4_audit.json` / `a4_audit.txt` | **审计表**（主表数字 + 差异明细 + 抽帧证据文字） |
| `stills/1941_seg{2_P2_rescued,25_P1_degraded,53_P2_degraded}.jpg`、`stills/1932_seg{26_P2_new_wrong,31_P2_new_wrong,37_P2_both_wrong,40_P1_mixed,54_P1_degraded,57_P1_rescued}.jpg` | 9 段差异的抽帧证据（原录屏裁剪 + 当时烧录 HUD） |

```bash
cd /Users/zhangyihan/FYP_Confidence_Pose

# 1) 19:41 录屏对账（155.8 s）
.venv/bin/python activity_demo/eval_A4_real_occlusion.py \
    "/Users/zhangyihan/Desktop/录屏2026-12-10 19.41.00.mov" \
    --tag 1941 --json results/fyp_A4_20261219/a4_eval_1941.json

# 2) 19:32 录屏对账（207.9 s；首次在 v8.11 链上重跑）
.venv/bin/python activity_demo/eval_A4_real_occlusion.py \
    "/Users/zhangyihan/Desktop/录屏2026-12-10 19.32.12.mov" \
    --tag 1932 --json results/fyp_A4_20261219/a4_eval_1932.json

# 3) 审计表（读两份 json + 人工抽帧 GT；输出到本目录 a4_audit.json/.txt）
.venv/bin/python activity_demo/audit_A4_compare.py
```

抽帧证据来自原录屏（`/tmp` 临时拼图已清理；如需重抽可对差异段 `t_end` 前后按 0.4 s 步长截 `WIN_1210` 裁剪）。

## 下一步

- 等用户审核 A4。通过后按清单：**A5 可选扩展（新动作 / IoT，需确认，不默认做）→ A6 收尾与交付**；**A4.2 受控遮挡录制仅在 Asad 要求时做**。
- 若想让 A4 在"数字上真的胜过"文献：补 A4.2 受控手/物遮挡录制、第二轮独立双人录屏 + 独立标注、在 UCF-19-Y-OCC / OccludeNet / NTU missing 子集上同口径复现；并先修"m=0 段与冻结 v8.11 逐段等价"的边界行为后再比。
