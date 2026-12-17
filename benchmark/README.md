# Pose Backend 选型实验

导师要求：亲手试多个 pose 模型，用数据对比短板后选型。本目录就是这个实验。

## 怎么跑

```bash
# 在项目根目录 FYP_Confidence_Pose 下：

# 1. 跑 MediaPipe（33 点 + visibility + z 可用）
.venv/bin/python benchmark/run_benchmark.py --backend mediapipe --num-poses 1

# 2. 跑 YOLO11-pose（17 点 + kpt conf，导师 repo 同款）
.venv/bin/python benchmark/run_benchmark.py --backend yolo

# 3. 跑 RTMPose（rtmlib + onnxruntime）
#    首次需下载模型；如遇 SSL 报错，前面加
#    SSL_CERT_FILE=$(.venv/bin/python -c "import certifi;print(certifi.where())")
.venv/bin/python benchmark/run_benchmark.py --backend rtmpose

# 4. 跑 MoveNet（ONNX，需先下载模型，见 MOVENET_SETUP.md）
.venv/bin/python benchmark/run_benchmark.py --backend movenet

# 5. 出对比表（总表 + 分部位明细，存 results/metrics/）
.venv/bin/python benchmark/evaluate.py benchmark/results/*.csv
```

可选参数：`--video 路径`（默认 data/raw_videos/test_video.MOV）、
`--frame-skip`（对比实验统一用 1，公平）、`--num-poses`（MediaPipe 人数上限）。

## 文件说明

| 文件 | 职责 |
|---|---|
| `../src/pose_backends.py` | **接口层**（适配器模式）：统一合同 + 四个 backend（MediaPipe / YOLO11-pose / RTMPose / MoveNet）+ 极简质心跟踪器。加新模型就在这里加一个类 |
| `run_benchmark.py` | 跑视频 → 长格式 CSV + 每帧耗时 |
| `evaluate.py` | CSV → 五维评分表（检出率/抖动/spike/置信度/速度） |
| `MOVENET_SETUP.md` | MoveNet 模型下载与首跑检查清单 |
| `results/` | 输出（CSV 别提交 git） |

## 四个模型的已知短版（对比时按这条写）

| 模型 | 点数 | 多人 | 每点 conf | 已知短版 |
|---|---|---|---|---|
| MediaPipe PoseLandmarker | 33 | ✅（num_poses） | visibility | 需自补跟踪器；num_poses>1 时单人视频会出现误检第二人 |
| YOLO11s-pose | 17 | ✅（内置跟踪） | kpt conf | 逐帧独立预测、无时序平滑，抖动最大；track 开销大 |
| RTMPose (rtmlib) | 17 | ✅（需自补跟踪） | score | lightweight 档在小目标/近景上手部分数偏低 |
| MoveNet (singlepose) | 17 | ❌ 单人 | 视导出而定 | 只能给一个人；输入尺度（0-1/0-255）依导出而定 |

## 接口合同（所有 backend 必须遵守）

```
process_frame(frame_bgr) -> [{"person_id": int,
                              "keypoints": [{"name", "x", "y", "conf"}, ...]}, ...]
```

1. 坐标归一化 0~1；2. 每点带 conf；3. person_id 跨帧稳定（backend 自己负责）。

## 注意事项

- 对比只在两家共有的 13 个点（SHARED_KPTS）上做——公平口径。
- MediaPipe 的极简质心跟踪器在两人交叉遮挡时会跟丢，是已知短版，如实写进报告。
- 以后接第三个模型（推荐 rtmlib 的 RTMPose，pip 装、免 TensorFlow）：
  写 `RTMPoseBackend` 类 → 在 `make_backend` 登记一行 → 直接跑。
