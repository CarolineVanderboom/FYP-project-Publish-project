# DESIGN.md — 周进展汇报（FYP Weekly Update for Asad）

## 全局视觉约定

### ① 画布与安全区
- 画布 1280×720
- 学术母版：顶部深蓝标题条高 80px（全宽通铺）；内容区 padding 左右 60px；页脚 y=670 带（高 30px）
- 封面 / 结束页不带顶条与页脚

### ② 配色（学术宝蓝 + 白底，兜底方案）
| 槽位 | Hex | 用途 |
|---|---|---|
| 主色 | #1E4FA8 | 顶条底、编号块、强调 |
| 辅色 | #3D7BD9 / #E8EFF8 | 描边、浅蓝横幅/卡底 |
| 强调色 | #D9534F | 关键发现/异常（每页 ≤2 处） |
| 正文色 | #1A2230 / #4A5568 / #8B97A8 | 深墨/中灰/浅灰 |
| 底色 | #FFFFFF | 页面主底 |
| 线框 | #D6DCE5 / #E5E7EB | 卡片描边、表格分隔线 |

### ③ 字体系统
- 英文/数字：Arial（全篇唯一西文族）；中文兜底思源黑体
- 字号阶梯：顶条主标 32-36 Bold 白 / 卡片小标 22-24 Bold / 正文 20-22 / 表格 16-18 / 图表标签 14-16 / 页脚 14

### ④ 视觉母题
- 每个内容页：顶部深蓝标题条（左主标白字 + 右侧章节英文小字）+ 页脚（左项目名 + 右页码 NN / 09）
- 编号块统一：主蓝实色小方块 + 白字编号（01/02/03）

### ⑤ 配图清单
- 无位图素材（学术周报、数据驱动）。视觉载体 = 表格 / 流程链 / KPI 巨数字 / 柱状图（Chart 组件）

### 语言
- 正文英文（现场讲给 Asad）；语言平实、论断带依据、主动交代局限；不编造数字。

---

## 页面清单（9 页，无目录/章节页：每章仅 1 页）

| # | title | type | role/rhythm | layout | visual | visual_role | anti_pattern | description |
|---|---|---|---|---|---|---|---|---|
| 1 | Cover | cover | hero/peak | 居中主标 | — | — | 禁数据指标、禁页脚 | Weekly Progress Update + 副题（pipeline rebuild & live debugging）+ FYP/Supervisor/日期 |
| 2 | TL;DR — What changed since last meeting | content | supporting/valley | KPI 三联数 + 双栏要点 | KPI 巨数字 | anchor | 禁等宽卡片横排堆满 | 232 samples/6 actions/<1s 三巨数字；下方两栏：系统侧（重构+实时demo+融合模型）、方法侧（离线复现+全量回归） |
| 3 | Last meeting's requirements — all delivered | content | supporting/valley | 检查表（Table 5 行）+ 底部结论条 | Table | evidence | 表格禁整行底色 | 5 条要求逐条 ✅ + 证据；底部结论条一句话 |
| 4 | Live demo — three design decisions | content | supporting/valley | 三栏卡片（白底描边+编号块） | FAIcon 编号卡 | evidence | 禁深蓝实卡并列、禁圆角饱和底 | ① event-driven segmentation（与训练同构）② two-tier latency ③ confidence-aware gating；底部结论条 |
| 5 | Debug methodology: reproduce → locate → fix → regression | content | supporting/valley | 顶部浅蓝横幅 + 8 行问题表 | Table（问题→根因→修复） | evidence | 表格禁加粗滥用 | 方法论横幅一句话 + 8 个 bug 精简表（16px） |
| 6 | Case study: the wrist out-of-frame bug | content | hero/peak | 四步流程链（症状→排查→根因→修复）+ 右侧关键数字 | 流程链 + 红色关键发现 | anchor | 禁止把根因句埋进正文段落 | 肩推全身误判故事；根因句用红色强调；修复后 12/12 |
| 7 | Results & limitations | content | supporting/valley | 左柱状图（offline acc）+ 右局限清单 | Chart(barChart) | evidence | 禁饼图 | RF 96.6 / LSTM 93.1 柱图；右侧 242 段回归 + 4 条局限（诚实声明） |
| 8 | Next steps & one question | content | supporting/valley | 上问题横幅（深蓝）+ 下两栏任务清单 | 深蓝横幅 + 列表 | evidence | 禁三大优势对称罗列 | 关键问题（crime→exercise 转向确认）+ demo 条件补录/走路测试集/换人验证 |
| 9 | Ending | ending | hero/peak | 居中致谢 + demo 一句话 | — | — | 禁致谢塞进内容页 | Thank you + live demo ready（fusion 默认模式） |
