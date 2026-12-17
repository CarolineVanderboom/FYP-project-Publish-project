# 上半身（腿不可见）专用分类头 —— training report

- 目的：v8.10（2026-12-15）修 1941 里 P2 贴镜头（头+腿出画）的
  上肢动作被判 squat / uncertain。专用头只在「腿不可见」输入域里
  替代主模型的 `mask_lower` 重预测；**主模型没有被改动**。
- 数据红线：只用 `data/sequences/activity_data.npz` 的 **train 折**
  （159 条 = 4 上肢类 + standing）；12-10 测试录屏只做离线
  评测，**没有进训练/增广**。
- 类别（4 类，映射到主模型全局下标 [0, 1, 3, 4]）：standing, arms_raised, biceps_curl, shoulder_press
- 基础样本类别分布：{'standing': 22, 'arms_raised': 35, 'biceps_curl': 48, 'shoulder_press': 54}
- 增广块（全部是标签保持变换）：
  - mask_lower（髋+膝+踝置零，头保留）
  - mask_head + mask_lower（头也出画，只剩肩/臂/躯干）
  - mask_lower + 左右镜像
  - mask_head + mask_lower + 左右镜像
  - mask_lower + 体型比例抖动 (0.94~1.06)
  - mask_head + mask_lower + 体型比例抖动
  - mask_lower + y 比例 0.78~1.08
  - mask_head + mask_lower + y 比例 0.78~1.08
  - mask_lower + arms_arc 过头弧线
  - mask_head+mask_lower + arms_arc 过头弧线
- 增广后总计 1342 条（基础样本 159 条）。

- 模型：RF(300 trees, balanced)。
  为什么不用 LSTM：同数据同结构训的 LSTM 留出折 53/54 (98.1%)，
  但到 1941 真实半身输入上过度自信（弯举判肩推 0.99、直臂举判肩推
  0.98），加入平均后反而把 RF 判对的段拉错 → 专用头只用 RF。
- 留出折（与主模型同一 test 折，仅 4 上肢类+standing 行）：

### Holdout accuracy (mask_lower): **1.000** (54/54)

```
                precision    recall  f1-score   support

      standing       1.00      1.00      1.00         8
   arms_raised       1.00      1.00      1.00        12
   biceps_curl       1.00      1.00      1.00        16
shoulder_press       1.00      1.00      1.00        18

      accuracy                           1.00        54
     macro avg       1.00      1.00      1.00        54
  weighted avg       1.00      1.00      1.00        54

```

Confusion matrix (rows=true, cols=pred) labels=['standing', 'arms_raised', 'biceps_curl', 'shoulder_press']:

```
[[ 8  0  0  0]
 [ 0 12  0  0]
 [ 0  0 16  0]
 [ 0  0  0 18]]
```

### Holdout accuracy (mask_head+mask_lower): **1.000** (54/54)

```
                precision    recall  f1-score   support

      standing       1.00      1.00      1.00         8
   arms_raised       1.00      1.00      1.00        12
   biceps_curl       1.00      1.00      1.00        16
shoulder_press       1.00      1.00      1.00        18

      accuracy                           1.00        54
     macro avg       1.00      1.00      1.00        54
  weighted avg       1.00      1.00      1.00        54

```

Confusion matrix (rows=true, cols=pred) labels=['standing', 'arms_raised', 'biceps_curl', 'shoulder_press']:

```
[[ 8  0  0  0]
 [ 0 12  0  0]
 [ 0  0 16  0]
 [ 0  0  0 18]]
```
