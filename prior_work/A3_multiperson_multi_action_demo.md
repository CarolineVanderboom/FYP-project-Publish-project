# A3 双人多动作实时 UI 演示与已有工作对照（2026-12-19）

- 检索日期：2026-12-19（WebSearch 1 组 deep + 2 组 lite：实时多人动作识别系统/开源 demo/逐人跟踪+LSTM）
- 我们的完成物：
  - `activity_demo/make_multiperson_reel.py`：把两段单人自录 clip 并排成 1280×720 双人素材
    （每人 640×720 竖幅，按人物中心自动裁切），3 场景×3 轮、每轮两人做**不同类别**动作，
    每场景末垫 30 帧静止；输出 `results/fyp_A3_20261219/A3_multiperson_source.avi` +
    `a3_reel_manifest.json`（逐场景真值/帧区间，可复现）。
  - `activity_demo/eval_A3_multiperson.py`：与 `ui_demo.py` 同构地跑同一视频（同一 YOLO backend、
    幽灵过滤、PersonCarry、KeypointGuard、PersonTracker、切镜阈值 CUT_DIFF、`--model missing`
    的 A2.6 门控融合），逐段核对归属侧/真值/预测/置信度/护栏/重复播报。
  - `activity_demo/ui_demo.py --model missing --no-window --record` 录出
    `results/fyp_A3_20261219/A3_ui_demo_multiperson_30s.mp4`（29.7 s，891 帧，30 fps；
    6 张关键截图在 `stills/`）。
- 本轮数字（`results/fyp_A3_20261219/a3_eval.json`）：
  - 3 场景×3 轮×2 人 = **18 个终判段 18/18 正确（100%）**；`--model both` 复核同样 18/18；
  - 场景 1 左 squat/右 biceps_curl、场景 2 左 jumping_jack/右 shoulder_press、
    场景 3 左 arms_raised/右 squat；每场景左右各 3 段、无重复播报、无结尾未终判；
  - 场景内左右 ID 切换 L/R = **0/0**（切镜在场景边界触发重置 2 次，帧 300/591）；
  - 同时检出 2 人：场景 1 300/300、场景 2 289/291、场景 3 298/300（合计 887/891 = 99.6%），
    接力帧 0；
  - 画质门控在干净合成输入上 0 帧触发（q_prob 最大 < 0.0001），不干扰干净输入；
  - 本机 CPU 无窗口录制 891 帧耗时约 44 s（≈20 fps，含 mp4v 写盘；2 人同帧）。

## 1. 检索结论（一句）

**"跟踪 + 姿态 + 时序分类 + 画面标签"的实时多人动作识别开源系统/演示已经很常见**（从 TensorRT
到 CPU demo 都有），所以 A3 **不主张算法层新颖性**；我们与它们真正不同的是把**每人独立的事件
驱动状态机 + 置信度/缺失护栏 + A2.6 双警示**统一接到一个最小 OpenCV HUD，并且给出一条
**可复现脚本 + 逐段真值对账**的双人双动作演示（18/18、场景内 0 切换、检出 99.6%）。数字仍只
在自录素材上，不能与各系统的自带数据集准确率并排比较。

## 2. 检索到的同方向/邻近工作

| 工作（出处） | 做什么 | 与我们 A3 的异同 |
|---|---|---|
| **CV-ZMH / human-action-recognition**（GitHub 开源：trt_pose + DeepSORT + DNN 动作分类器；9 类 stand/walk/run/jump/sit/squat/kick/punch/wave） | 实时多人动作识别三段式管线：姿态估计→DeepSORT 跟踪→逐人动作分类；TensorRT 单人说 33 FPS、PyTorch 21 FPS；README 明说多人结果与单人表可能不同 | 同为"跟踪+姿态+逐人分类"工程；异：据其 README 为固定分类器窗口/演示脚本，未报多人逐段真值核对。我们是事件驱动切段、逐人状态机 + 护栏/流式标签；CPU 20 fps（无 TensorRT）速度不占优 |
| **irmakoz1 / live_multiperson_keypoint_action_recognition**（GitHub：YOLO 检测 + Kalman+IOU 跟踪 + ViTPose + GraphSAGE/Transformer 时序分类；宣称 CPU 实时，walking/jumping/waving 等） | 实时多人关键点动作识别完整管线（检测/跟踪/姿态/时序模型） | 同为"多人跟踪+关键点时序分类"；异：它更强调时序模型（GraphSAGE/Transformer）与 CPU 实时，我们是 6 类闭集健身动作 + 事件驱动段/护栏/警示；两者均无公开基准同口径对比 |
| **Jash Tandel / Human-Action-Detection-for-Multi-Person**（GitHub：YOLOv11Pose + 自定义 LSTM；支持摄像头/视频；实时显示框、动作标签、置信度、FPS） | 实时多人姿态分类 demo（LSTM，行走/出拳/跳跃/踢腿等） | 与本项目最像：YOLO pose + 每人 LSTM + 视频/摄像头 + 标签/置信度/FPS。异：固定序列分类、无缺失/退化鲁棒与输入质量门控；我们多了 A2 的缺失增广/显式 mask/自适应融合/画质门控和 confidence/quality 双警示（但 A3 新做的只是把它们在 UI 展示） |
| **kevinkepha / Human-Activity-Recognition-and-Pose-Tracking-Suite**（GitHub：YOLOv11-pose + ByteTrack；FastAPI 后端 + React/MUI 前端仪表盘；规则判定 standing/sitting/bending；README 说实时 webcam 未实现） | 多人姿态跟踪 + 规则动作识别 + Web 仪表盘（上传视频分析） | 同：多人 ID + 动作标签展示；异：规则而非学习分类器，偏 Web 仪表盘；我们是最小 OpenCV HUD、事件驱动状态机+学习分类器，可开摄像头/暂停/录制/截图 |
| **Efficient Multi-Person Action Recognition Using YOLOv7-Pose and Deep Learning Models**（期刊论文，2024 前后；YOLOv7-pose + LSTM/GRU/ST-GCN，15 帧缓冲，3 人以上演示） | 多人动作识别系统：YOLOv7-pose 取点→按人缓冲 15 帧→LSTM/GRU/ST-GCN 分类；报告测试准确率 0.87/0.81/0.91、测试耗时 1.2/1.5/7.2 ms | 同：逐人关键点序列分类；异：固定 15 帧窗口、无在线缺失/画质门控；其准确率在自建数据上，与我们的 18/18 不同口径不可比；其 Y-ST-GCN 0.91 在自建集上高于其 LSTM |
| **ZenPose**（古月居工程文，2026；YOLO11n-Pose + PyQt6；8 种瑜伽体式；几何规则 + 5 帧投票；多人大屏但只评面积最大的人） | 瑜伽体式识别桌面 UI：骨架、体式名、完成度评分、保持时间、人数、FPS、关节角度、纠正提示 | 同：最小 demo 之上的两人/多人骨架+动作标签 UI；异：规则评分且只对最大人评分，我们是 6 类学习分类、多人同时各自判定；UI 丰富度（角度/评分/保持时间）我们不占优 |
| **Real-Time Suspicious Activity Detection using YOLOv8 & LSTMs**（GitHub；YOLOv8 检测+跟踪 + MobileNetV2/LSTM 时序分类；shoplifting 相关 atomic actions） | 监控场景逐人跟踪+时序分类+置信度标注（与本项目原始应用域最近） | 同：跟踪+逐人时序动作；异：CNN 空间特征+固定序列，未处理关键点缺失/画质退化；说明我们的"关键点缺失鲁棒"研究点在同类 demo 中不是公共标配 |
| **AlphaPose / PoseFlow、RTMPose、OpenPose**（姿态估计/跟踪基础设施：AlphaPose 20–23 fps@COCO 4.6 人、RTMPose-m CPU 90+ FPS、OpenPose 多人实时） | 实时多人姿态估计与在线跟踪 | 不是动作识别/UI 工作，仅说明多人姿态基础设施已成熟；我们复用 YOLO11s-pose 的跟踪 ID，不主张姿态/跟踪新颖 |

## 3. 可记录的优越点（相对以上已落地工作）

1. **多人多动作的"事件驱动 + 每人独立状态机 + 置信/缺失护栏"演示闭环**：
   检索到的公开多人动作 demo 多为**固定窗口/缓冲**（如 15 帧缓冲的 LSTM/GRU/ST-GCN）、
   **规则打分**（ZenPose、kevinkepha）或**只评最大人**（ZenPose）；我们复用 v5–v8.11 的
   逐人事件驱动切段（开动起段、停稳终判、流式 `(ongoing)`→锁定），并在同一 UI 上同时显示
   两人各自的不同动作（场景 1–3 每轮左右类别不同），每人独立 3 段全部正确。
   证据：`a3_eval.json`（18/18、3 场景×3 轮、场景内 0 ID 切换、0 重复播报）；
   `A3_ui_demo_multiperson_30s.mp4` 与 `stills/`。
   **适用范围/减弱条件**：这是我们管线（v5–v8.11）本有的机制在 A3 被 UI 呈现，不是 A3 新
   算法；别的开源实现若也有事件切段但 README 未写，则不构成严格"别人没有"；演示素材是
   同一人两段单人 clip 并排（合成），不是真两个不同的人同录。

2. **可复现的合成双人逐段真值对账**：`make_multiperson_reel.py`（按人物中心裁切、场景清单
   `a3_reel_manifest.json`、尾垫 30 帧）+ `eval_A3_multiperson.py`（与 UI 同构）+ UI 录屏三件
   套；给出逐段结果 18/18、2 人检出 887/891（99.6%）、场景内左右 ID 切换 0/0、门控 0 误触发，
   `--model both` 与 `--model missing` 均 18/18。检索到的同类公开 GitHub/博客多以视频或
   "FPS/单数据集准确率"呈现（CV-ZMH 还注明多人结果与单人不同），我们查到的页面里未见同型
   的"逐段真值/ID 稳定/门控"核对清单。
   **适用范围/减弱条件**：素材来自自录 300 条库（同一被试/同一房间，17 个时间点、每类若干
   条），真值来自文件名；18 段样本量极小，不是外部基准，不能拿 100% 与论文的 87%/91% 比。

3. **A2.6 双警示在多人模式下原样保留**（继承项，不是 A3 新做）：多人画面下全局
   `input_quality_low` 横幅 + 每人 `[low confidence]` 标签都接在 A2.6 的 `GatedMissingFusion`
   上；检索到的动作 demo 通常只显示分类置信度/FPS（Jash、kevinkepha），未见把"输入画质低"
   与"个人可信度低"分层提示。本 A3 干净合成演示门控 0 触发，警示路径的验证见
   `prior_work/A2_6_live_ui_integration.md`。

## 4. 未占优 / 不可比

- **不是新算法/新模型**：A3 是 FYP 清单里的演示工作包（reuse 现有管线 + 在 UI 呈现）；
  没有新训练、没有新网络、没有消融；不能把"18/18"当作方法学优越。
- **演示是合成双人，不是真机双人同录**：本会话没有可用摄像头；`make_multiperson_reel.py`
  把同一位被试的两段单人 clip 左右拼接（同一人出现两次），仅用于验证"多人管线 + UI 同时
  展示不同动作"。真实两人同框的验证是 12-10 19:41 录屏离线重放（
  `results/multi_person_live_eval_20261215.md`：54 段、0 ID 切换、2 人检出 88.9%/含接力 91.9%），
  不是 UI、且画面烧了旧 HUD 未重录；A3 没有新的真实双人实时摄像头数据。
- **无公开基准**：没有在 NTU RGB+D / AVA / Collective Activity / PoseTrack 等公开多人数据集
  上测，也没有与上述系统的同硬件速度对比；CV-ZMH 报 33 FPS TensorRT、RTMPose CPU 90+ FPS，
  我们仅 CPU 约 20 fps（含录制写盘），不占优。
- **UI 简洁度不占优**：OpenCV HUD 只有顶栏/每人标签/底部快捷键/质量横幅；ZenPose 有
  关节角/评分/保持时间/纠正提示，kevinkepha 有 React 仪表盘；我们按 A1 要求做最小显示层，
  没做更丰富交互。
- **类别与场景覆盖窄**：6 类闭集（standing/arms_raised/squat/biceps_curl/shoulder_press/
  jumping_jack），演示每类 1–2 人；CV-ZMH 9 类、ZenPose 8 体式，其他工作有更复杂场景
  （打斗/街景/球赛）；我们的多人物遮挡也未在本演示覆盖（两人面板互不遮挡）。
- **同一被试/同一房间**：合成素材和训练/验证同源（raw_actions），不是跨人跨域泛化；真实
  两人 12-10 录屏是第二人但只有一段 146 s 素材。

## 5. 若要在"数字上真的胜过"还缺什么

1. 真实摄像头/手机录一段**两个不同的人同时做不同动作**的素材（≥2 人、不同动作、有遮挡/
   走入走出），用 A3 同一脚本跑并报逐段准确率/ID 切换/延迟；而不是单人 clip 并排。
2. 在公开多人动作数据集（或至少第二人+多房间+多光照的自录）上跑同一管线，给出与
   CV-ZMH / st-gcn / LSTM 类开源的**同口径** macro-F1 与速度对比。
3. 在多人模式下做 A2.6 退化/遮挡压力演示（当前合成素材全干净、门控 0 触发），验证
   双警示和缺失融合在 2 人同时在场时不会互相干扰。
4. 若能部署到 GPU/边缘或做 TensorRT/ONNX 优化，再报吞吐对比；目前只报 CPU 20 fps。

## 检索词
- deep: `Survey prior published systems and open-source implementations for real-time multi-person multi-action recognition with pose tracking and user interface/demo...`（多源综述）
- lite: `real-time multi-person action recognition system pose estimation tracking UI demo`
- lite: `multi-person human activity recognition YOLO pose tracking per-person LSTM real-time demo GitHub`
