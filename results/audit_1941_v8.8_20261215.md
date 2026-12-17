# 1941 录屏复核 —— v8.8（2026-12-15 晚）

触发：用户指出 "侧平举全败" 不能靠补新人数据解决，要求换通用方法。复核原录屏（顺序读帧防 VFR seek 错位）发现：

## 一、根因（两条，都可复现）

1. **训练/测试动作形态不一致**：`actions.py` 定义 `arms_raised = 双臂平举（抬到与肩同高）`，训练 300 样本实测：腕横向 ~1.4 肩宽、肘角 170°、**过头帧 0%**；而 1941 里审计被判 "arms_raised 全败" 的时段（0:22–25、0:51 等）在原始录屏里实测是**手臂摆过肩、举到头顶**（腕在肩上方 1.8–2.9 肩宽，直臂/屈肘过渡）。模型把过头直臂判成 `shoulder_press`（0.82–0.99），把 W 形过渡判成 curl/uncertain。原 live 12-10 的录屏烤字也把 0:16 的教科书侧平举标成 `biceps_curl 83%`。
2. **段窗口稀释**：事件驱动段很长（1941 段长 67–159 帧 = 5–13 s，动作峰只占 ~10% 帧），24 帧均匀重采样把侧平举峰值稀释成少数帧 → 模型退向 curl/uncertain/squat。同一段用**运动峰值 30 帧窗口**预测：侧平举段直接变 `arms_raised`（0.73–0.83），肩推段 P2 变 `shoulder_press`（0.96–0.97）。

## 二、v8.8 改动（仍只用现有 300 条自录 npz；12-10 录屏只评测，不训练）

- **PEAK_TTA**（`live_demo.py::resample_predict`）：段长 > `PEAK_WIN=30` 帧时，除整段（裁头尾）预测外，再取帧间运动能量最高的 30 帧窗口（≈一个 rep）预测一次，取置信度更高者；`PEAK_TTA=0` 关闭。
- **`arms_arc`**（`actions.py`）：现有 arms_raised 样本中"横向抬起"的帧，把肘/腕链绕肩关节在画面平面内向上旋转 20°~85°，补出"侧平→斜上→过头直臂"的连续形态（train 的 35 条 arms_raised 样本各 1 份，两个训练脚本共用）。
- **`y_scale_jitter`**：全类 y 坐标 ×0.78~1.08（测试两人膝/髋 y 比训练短 ~20%，属机位/镜头比例偏移）。
- 重训 RF/LSTM（`train.py` / `train_lstm.py` 各加 2 个块）；渲染版本串 v8.7→v8.8。

## 三、指标

| 口径 | v8.7 | v8.8 |
|---|---|---|
| npz RF / LSTM | 1.000 / 0.973 | **1.000 / 0.973** |
| sim --all ENS | 284/290 | **285/290（+1）**（RF 279、LSTM 283；BAD 全为模型/门控低置信，无护栏误拦） |
| 1941 恰 2 人 / ID 切换 | 86.1% / 0 | 86.1% / 0 |
| 1941 P1 arms_raised 正确段 | 1 | **5**（20.4 / 26.0 / 80.6 / 86.5 / 113.2，0.68–0.73） |
| 1941 P2 shoulder_press 正确段 | 0 | **4**（53.7 / 58.2 / 87.5 / 90.9，0.49–0.77） |
| 1941 P2 其余 | 11 pool-fail + 4 curl | 6 uncertain + 4 curl + 4 press + 1 squat + 1 standing（去重 16 段） |
| 1932 去重段 / arms / press | 10+10 | 11+10；L 段 press 1（129.5, 0.87）；R 段 arms 1（37.9, 0.60）、press 3 |

## 四、对照用户审计项（v8.7 → v8.8）

| 审计项 | v8.8 结果 |
|---|---|
| 0:22–25 arms_raised P1 | t=20.4 → **arms_raised 0.68**（v8.7 curl 0.64）✅；P2 仍 uncertain（raw squat, 护栏 pool-fail） |
| 0:51 arms_raised | **仍错**：P1 该区间 @46.9 biceps_curl 0.64（routed-upper）；P2 @47.2 biceps_curl 0.62（此时两人手臂在头顶/W 位，模型仍读成 curl） ❌ |
| 0:57 press P1 / P2 | P1 @52.4 shoulder_press 0.90 ✅；**P2 @53.7 / 55.2 shoulder_press 0.72**（v8.7 curl）✅ |
| 1:01 jj P1 / P2 | P1 @57.6 jumping_jack 0.79 ✅；P2 @58.2 shoulder_press 0.49（仍不是 jj）⚠️ |
| 1:07 squat P1 / P2 | P1 @62.9 squat 0.88 ✅；P2 @63.6 squat 0.51 ✅（置信下降） |
| 1:18 curl P1 / P2 | P1 @80.6 arms_raised 0.73（该段实际含 76–78s 侧平举，v8.7 curl 0.71）；P2 @75.1 curl 0.64（仍错） |
| 0:45 P2 curl | P2 @41.1 biceps_curl 0.53 ✅ |
| 0:19 / 0:29 P2 squat 幻觉 | @15.5 / 21.0 / 27.0 仍 uncertain（pool-fail，不再判 squat）✅ |
| 1:59 P2 消失 | 幽灵过滤未改，111.8–114.0s 28 帧仍单人 ❌ |
| 蜘蛛/乱飞 | 受限 hold + 只画实测点，机制已消除 ✅ |

## 五、仍在的边界（不靠调参掩盖）

1. 0:51 这类"手臂举过头顶"的段仍被读成 curl/press：`arms_arc` 35 份 vs 数千份其它副本，权重不足；且 `shoulder_press` 训练样本本身就是过头形态，要靠时序（推举有屈肘周期 vs 侧平举是直臂一次摆起）区分，RF/LSTM 在 24 帧/单窗口分辨力有限。
2. P2（近处半身/头出画）：6 段仍 uncertain、4 段误判 curl；这是可见点只有肩/臂/髋的极端形态 + 近距比例偏移。
3. 幽灵过滤（P2 111.8–114.0s 消失）未动，仍待改为"画面内点/中位数/高置信点数"计分。
4. 段边界/播报延迟：判定要等 CALM 停稳（1–2s），画面上的标签是上一段终判，中途看会显得"错位"。

产物：`results/videos/multi_person_replay_1941.mp4`（最新录屏 19:41，153.9s，v8.8 纯实测骨架）；`results/metrics/multi_person_live_1941.json`；较早测试的 19:32 产物已移到 `_backup/earlier_test_1932/`；备份 `_backup/activity_demo_v8.7_20261215_prerelabel/`。
