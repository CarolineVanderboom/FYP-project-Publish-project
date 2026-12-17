# src/config.py

# 视频处理参数
#待补充的训练视频
#VIDEO_PATH = "data/raw_videos/" # 你的视频路径
CSV_OUTPUT_PATH = "data/raw_csv/raw_skeleton.csv"

# 置信度处理参数
CONFIDENCE_THRESHOLD = 0.5 # v值低于这个阈值，认为是瞎猜

# 特征提取参数
WINDOW_SIZE = 30 # 窗口大小（比如30帧）

# 随机森林参数
RANDOM_SEED = 42