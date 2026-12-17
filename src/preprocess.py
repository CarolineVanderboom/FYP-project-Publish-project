# src/extract_pose.py
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os
import config


def extract_pose_from_video(video_path, output_csv_path):
    print(f"开始处理视频: {video_path}")

    # 确保输出文件夹存在
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    # 初始化 MediaPipe Tasks API (注意：你需要确保 model 文件就在当前目录下或者指定正确路径)
    # 获取当前脚本所在文件夹（即 src 文件夹）的上一级（即项目根目录）
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 拼接出模型文件的绝对路径
    #为了确保不管landmarker在哪里程序都能运行
    model_path = os.path.join(project_root, 'pose_landmarker.task')

    print(f"正在加载模型文件: {model_path}")  # 加个打印，看看找没找对地方
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    # 打开 CSV 文件准备写入
    csv_file = open(output_csv_path, mode='w', newline='')
    csv_writer = csv.writer(csv_file)

    # 写表头：frame, x0, y0, z0, v0, x1...
    header = ['frame']
    for i in range(33):
        header.extend([f'x{i}', f'y{i}', f'z{i}', f'v{i}'])
    csv_writer.writerow(header)

    # 读取视频
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((frame_count / fps) * 1000)

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            row = [frame_count]
            for lm in landmarks:
                row.extend([lm.x, lm.y, lm.z, lm.visibility])
            csv_writer.writerow(row)

        frame_count += 1

    cap.release()
    csv_file.close()
    print(f"✅ 提取完成！数据已保存至: {output_csv_path}")


if __name__ == "__main__":
    # 测试一下：你需要先有一个视频！
    # 请把 config.py 里的 VIDEO_PATH 改成你实际视频的路径
    extract_pose_from_video('data/raw_videos/test_video.MOV','data/raw_csv/raw_skeleton.csv')