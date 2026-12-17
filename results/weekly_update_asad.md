# Weekly Update — 从上次组会到现在做了什么

> 给自己看的讲稿版：每节先一句中文（自己理解用），再一句英文（可以直接说给 Asad 听）。
> 数据口径：232 个视频样本 = 232 次完整动作，单人（我自己）、同一房间；
> 切分 train=174 / test=58，分层随机、seed=42，RF 和 LSTM 用同一折，可直接对比。

---

## 1. 一句话总览

**中文**：按您上次的要求把整个 pipeline 重构了：按"一次动作 = 一个样本"录制和训练，扩到 6 个动作，导出 CSV，LSTM 加到 2 层，并做出了实时摄像头 demo，延迟达标（首次反馈 <1s）。之后大部分时间花在实测 debug 上，修掉了一整批实时误判问题。

**English**: "I rebuilt the pipeline as you suggested — one repetition = one sample, expanded to 6 actions, CSV export, and a 2-layer LSTM. The live camera demo now meets your 1–2 second latency requirement. Most of my recent time went into debugging real-time misclassifications, and I built an offline replay tool so every fix is verified by regression."

---

## 2. 对照您上次的要求，逐条完成情况

| 您的要求 | 完成情况 | 证据 |
|---|---|---|
| 一次动作 = 一个样本（不要再切 10 秒视频） | ✅ record.py 按次录制，extract 按运动量裁头尾 + 均匀重采样 24 帧 | 每个视频 → CSV 里一行 36 维特征 × 24 帧 |
| 至少 5~7 个动作 | ✅ 6 个：standing / arms_raised / squat / biceps_curl / shoulder_press / jumping_jack | 每类 30~51 个样本，共 232 |
| 导出 CSV | ✅ 两张表：pose_features.csv（模型输入）+ pose_keypoints.csv（17 点原始坐标+conf） | data/sequences/ 下 |
| LSTM 层数要加 | ✅ 2 层（hidden=64），和 RF 同折同 seed 对比 | 见下表指标 |
| 延迟 ≤1~2 秒 | ✅ 事件驱动：动作开始 ~0.5s 出首个中间结果，停稳 ~0.7s 锁定终判 | live_demo 实测 |

**English**: "Everything you asked for last time is done — per-repetition samples, 6 actions, CSV export, 2-layer LSTM, and latency under 1 second for first feedback."

### 指标（test=58，与训练同分布，口径偏乐观，见第 5 节声明）

| 模型 | Accuracy | 备注 |
|---|---|---|
| Random Forest (300 trees) | **0.966** | |
| LSTM (2 层, jitter 增强 + 早停) | **0.931** | squat 召回 0.62 是弱点 |
| RF + LSTM 概率融合（live 默认） | 介于两者，鲁棒性最好 | 见第 4 节回归数字 |

> 【给你看的解释：RF + LSTM 融合（`--model both`，live_demo 现在的默认模式）到底啥意思】
>
> 一句话：**两个模型各判各的，然后对答案**。
>
> - **RF（随机森林）**：把 24 帧 × 36 维的动作窗口**摊平成一条长向量**，300 棵树投票。它看的是"姿势的静态结构"——腕高低于肩多少、膝盖弯没弯，一棵树一个阈值就能切开。对输入的小抖动天然鲁棒。
> - **LSTM**：按时间顺序**一帧一帧读**，靠记忆单元积累"动作的过程"。它看的是时序——"蹲下再站起"和"一直站着"，单帧长得一样，过程完全不同。
> - **融合（both）**：两个模型各自输出 6 类的概率分布（每类一个 0~1 的数、总和为 1），然后**逐类取平均**，用平均后的概率决定最终类别和置信度。谁在行谁主导：结构清晰时 RF 的高概率"压过去"，时序特征明显时 LSTM 拉回来。
> - **实测效果（242 段回归）**：RF 单独 236/242，LSTM 单独弱一些（213），融合 234/242——两个模型**各自的错样本被对方救回**。例如 squat_021 只有 LSTM 判错，融合后 RF 的 0.92 把它压回正确答案；肩推融合后 50/51。
> - 对 Asad 的一句话："The ensemble averages the class probabilities of both models — RF contributes structural confidence, LSTM contributes the temporal view."

---

## 3. 实时 demo 的三个设计点（被问到"有什么讲究"就答这三条）

**中文**：
1. **事件驱动，与训练同构**：训练样本是"裁掉头尾静止的完整一次动作"，实时也只把这种形状喂模型。滑动窗口喂任意片段会让模型看到没见过的输入（静止段/半截动作/走路）→ 乱判。这是我修掉第一版"站着乱判、走路判 squat"的根因。
2. **两级延迟**：动作进行中每 ~0.2s 流式刷新中间结果（"ongoing"），停稳后锁定终判。
3. **confidence-aware 门控**（毕设核心思想的现场版）：腕点硬门控（手看不见就拒判，因为 YOLO 会硬猜坐标）、踝点软提示、概率 <0.45 显示 uncertain 不硬猜。模型只认识 6 个动作，遇到走路这类未知动作最多落到 uncertain。

**English**: "Three design decisions: (1) event-driven segmentation — the live pipeline feeds the model exactly the same input shape as training, one trimmed repetition, instead of arbitrary sliding windows; (2) two-tier latency — streaming predictions while the motion is ongoing, final verdict ~0.7s after it stops; (3) confidence-aware gating — keypoint confidence decides when to refuse prediction rather than guess."

---

## 4. 本周主要工作：实测驱动的 debug（这是工作量大头）

方法论先说一句（Asad 应该吃这套）：**每次 live 出 bug，先做离线复现**——把录好的视频当摄像头帧流，跑和 live 完全同构的状态机，复现 → 定位 → 修复 → 232 个视频全量回归验证。不靠站在摄像头前反复试。

**English**: "For every live bug I reproduced it offline first — replaying recorded videos through the identical live pipeline, then fix, then a full 242-segment regression. No guesswork."

> 【给你看的解释：offline debug 到底怎么做的（黑盒拆开）】
>
> 核心工具是 `activity_demo/sim_live_check.py`，干三件事：
>
> 1. **把视频冒充摄像头**：live_demo 是从摄像头逐帧拿图（`cv2.VideoCapture(0)`）；这个脚本改成从 mp4 文件逐帧拿图（`cv2.VideoCapture(文件)`）——**后面的代码一行不改**（状态机、门控、重采样、预测全同款）。对程序来说"帧从哪来"它既不知道也不关心。
> 2. **复现 bug**：你说"深蹲被判成开合跳"，我就把 32 个深蹲训练视频全部重放一遍，输出"每个视频被判成什么、置信度多少"。能在录像上复现 = 拿到稳定的研究样本，**不用你反复站在摄像头前试**；而且代码里可以逐帧暂停、打印状态机每一步的转移，看到"模型当时到底吃进了什么"。
> 3. **全量回归（这就是 242-segment regression）**：每次修完一个 bug，把 232 个视频**全部**重放一遍（切出 242 个动作段），确认修复没把别的动作搞坏——就是软件工程里的回归测试，测试对象是你的整套识别流程。修好一个 bug 却弄坏三个，这里立刻会暴露。
>
> 录像复现不了的 bug（比如你 live 肩推挂、但录像上全对）→ 说明问题出在"你实测的条件"vs"训练条件"的差异，就做**合成实验**模拟那个条件：裁掉画面顶部 10~24% 模拟腕出画、压暗到 30% 亮度模拟夜间光照、把两个视频拼成交替流模拟"快速换动作"。第 7 条 bug（腕出画）就是这样实锤的。
>
> "No guesswork" 的准确含义：每个 bug 都先拿到"模型当时看到的输入到底是什么"的证据（哪一帧、哪个关键点、数值多少），再改代码——不靠"可能是光照吧""大概是距离"这种猜。
>
> 你草稿里写的 "A programme record every live video" 不太准：**不是录 live 视频**，是**重放已有的训练录像**（+必要时的合成实验）。讲的时候说 "I replay recorded videos through the identical live pipeline" 就对了。

| # | 实测问题 | 根因 | 修复 |
|---|---|---|---|
| 1 | 站立误判 arms_raised；走路误判 squat | 滑动窗口喂任意片段，分布不匹配 | 改事件驱动状态机 |
| 2 | 反应慢 2~3 秒 | 等停稳才判 | 加流式预测，首个反馈 ~0.5s |
| 3 | 深蹲被判成 jumping_jack | 站太近脚出画，踝点被 YOLO 硬猜 | 隔离坏样本 + 踝点门控 |
| 4 | 同一肩推一次 uncertain 一次正常 | 举到顶的停顿把动作切成两半，半截段判必错 | 段合并救援 + 收势门控（已站直=新动作则不缝合，修复交替测试全灭） |
| 5 | LSTM 把深蹲自信判错（p=0.99） | 过拟合：400 epoch 背死训练序列 + 只用终态分类 | 时序抖动增强 + 验证集早停 + 全序列平均池化 |
| 6 | 只有上半身入镜时全挂 | 训练全是全身样本 | 训练加"腿置零"增强（+125 副本），半身照常识别 |
| 7 | 全身模式肩推误判 jj/curl/uncertain | **举过头顶时腕点越出画面上缘，YOLO 钉在边缘且 conf 虚高**，门控失明 | 裁顶实验实锤 → "腕钳位"训练增强（+196 副本）+ 贴边警告 |
| 8 | 换模型要改主循环 | — | backend 适配层：换 pose 模型 = 改一行 |

> 【给你看的白话版：8 个 bug 的"根因"到底是什么】
>
> 1. **站着/走路乱判**：旧版是"滑动窗口"——不管你在干嘛，每过一会儿就把当前几帧切一段喂模型。模型训练时只见过"干净完整的动作"，喂它半截动作/静止/走路 = 让只见过猫的模型认狗，只能瞎猜。→ 改"事件驱动"：检测到动作开始才录、动作停稳才判，喂的永远是和训练时**一样形状**的完整动作（这就是你写的 still-action-still）。
> 2. **反应慢**：旧版等完全停稳才出结果。→ 动作进行中每 ~0.2s 刷中间结果（ONGOING），停稳 0.7s 后锁定终判。
> 3. **深蹲判成开合跳**：站太近脚出画，YOLO 对看不见的脚会**硬编一个坐标**（置信度还虚高），模型看到"脚在乱跳"。→ 隔离脚出画的坏样本 + 踝点置信度低时提示/收紧门槛。
> 4. **同一肩推一次 uncertain 一次正常**：推到顶会停一下，状态机以为"动作结束了"把它**切成两半**，前半截（只有起手）信息不够 → uncertain。→ 段合并救援：终判后 ~1s 内动作又继续，两段接起来重判；再加"收势门控"——上一段结束时人已站直（=换新动作）就不缝合，否则交替测试会全灭。
> 5. **LSTM 自信判错深蹲（p=0.99）**：教科书式**过拟合**——400 轮训练把训练视频的"精确渲染样子"背下来了，live 管线渲染稍有差异（帧率换算、裁剪边界不同）就自信判错；且旧结构只用"最后一帧的记忆"分类，而所有动作结尾都是站着。→ 每 epoch 随机掐头尾+加噪声（想背也背不住）+ 早停 + 全序列平均池化。
> 6. **半身全挂**：训练集全是全身录像，模型没见过"没有腿"的输入。→ 给上肢类样本复制"腿部特征置零"副本（+125），模型就认识半身了。
> 7. **全身模式肩推误判**：为全身入镜要站远 → 举过头顶时**手腕越过画面上边缘**；YOLO 把出画的手腕"钉"在边缘（坐标是编的但置信度虚高，门控拦不住），"手举过头"这个肩推最关键的信号被压扁 → 判成 jj/curl/uncertain。→ 裁顶实验实锤 → 加"腕高钳位"增强副本（+196）教模型认识被裁版的肩推。
> 8. **换 pose 模型要改主循环**：后端写死。→ 适配器模式（`make_backend`），换模型 = 改一行。

**English**（挑 3 个讲，都是好故事）：
- #5: "The LSTM was confidently wrong on squats — it memorized the exact training sequences. I fixed it with per-epoch temporal jitter and early stopping, plus mean pooling over the full sequence instead of the last hidden state."
- #6: "I added leg-masking augmentation, so upper-body actions now work even with the lower body out of frame."
- #7: "The last bug was subtle: in full-body framing, wrists leave the top of the frame during overhead presses, and YOLO pins them at the edge with a falsely high confidence. I proved it with a synthetic crop experiment, then added an overhead-clipping augmentation."

---

## 5. 回归结果与已知局限（主动交代，别等被问）

**离线回归（232 个视频全部走 live 管线，242 个动作段）**：RF 236/242，融合 234/242。残余错误多为低置信 uncertain（诚实拒判，不是自信乱判）。

**局限（如实声明）**：
- 所有数据来自我一个人、同一个房间 → 换人/换环境的泛化未验证（数字偏乐观）
- 单人（取 people[0]），多人场景未处理
- 阈值（运动量/置信度门控）是对我自己标定的，换人要重标
- squat 的 LSTM 召回 0.62，是最弱的类

**English**: "All data is from one subject in one room, so the numbers are optimistic for a new subject — that's the next thing to test. Single-person only for now, and the thresholds are calibrated to me."

---

## 6. 接下来要做的（下次组会前）

1. **问 Asad 的关键问题**：毕设主线最终确定从 crime 转向 exercise 吗？（决定后面所有投入方向）
2. 演示条件下补录样本（尤其肩推/弯举，用演示当天的光照/距离/着装）→ 重训
3. 可选：录 10 段"走路"测试集，验证未知动作是否如预期落到 uncertain（毕设核心卖点）
4. 中长期：换人验证泛化 / 多人 / 真正的未知动作拒判机制

---

## 7. 周四演示 checklist

- 默认跑融合模式：`.venv/bin/python activity_demo/live_demo.py`
- 取景纪律：全身动作全身入镜 + **头顶留空间**（头别顶着画面上缘，出现 `[wrists at TOP edge!]` 提示就退半步）
- 换动作前正常站直收手即可（合并门控已修，不用刻意数秒）
- 万一现场翻车：`--debug` 模式会存下每个判定段的特征，回头能精确定位
