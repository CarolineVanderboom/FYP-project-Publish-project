import os
import pandas as pd
import argparse
##行为：跳帧+重排

def sort_csv_files(input_directory, output_directory, frame_skip):
    # Create the output directory if it doesn't exist
    os.makedirs(output_directory, exist_ok=True)

    ##核心
    ##baseline
    # Loop through all files in the input directory
    for filename in os.listdir(input_directory):
        if filename.endswith(".csv"):  # Process only CSV files
            ##这一步就是保证输入输出的csv文件名一致 只是分配到对应的文件夹
            input_filepath = os.path.join(input_directory, filename)
            output_filepath = os.path.join(output_directory, filename)

            # Read the CSV file
            df = pd.read_csv(input_filepath)

            # Ensure 'label' column exists
            if 'label' in df.columns:
                # Apply frame skip: keep every nth row based on frame_skip value
                df = df.iloc[::frame_skip] ##跳帧操作 重要**
                #iloc:按行取号[start:end:skip]
                #记得自己调frame_skip参数

                # Separate rows based on the label

                #筛选出正常行为行和偷窃行为行
                #df 第一层 先筛选出T/F 一排列表
                #df 第二层 只保留T行
                normal_rows = df[df['label'] == 'normal']
                shoplifting_rows = df[df['label'] == 'shoplifting']
                #abnormal_rows = df[df['label']=='abnormal']
                #后面根据我实际闭集内的label加行即可

                #就是分开再拼接 先放normal行再放偷窃行
                # Concatenate rows: normal first, then shoplifting
                sorted_df = pd.concat([normal_rows, shoplifting_rows])
                #如果加了新的标签 这里记得也要改

                # Save the sorted DataFrame to the output directory
                sorted_df.to_csv(output_filepath, index=False)
                print(f"Processed and saved: {filename}")
            else:
                print(f"Skipping {filename}: 'label' column not found.")

    print("All CSV files have been updated and saved to the output directory.")


#这里改事件级切片方式 作为毕设真正的数据处理方法
#需要看论文定：
#决策一：混合窗口的标签规则（跨边界算谁？）
#标准做法：重叠比例（Overlap Ratio）。如果一个 30 帧的窗口里，包含超过 30%（或 50%）的偷窃帧，就标为“偷窃”；否则标为“正常”。如果为了极其保守，只要包含 1 帧偷窃，就标为偷窃。
#决策二：前后各切多少？（Context Window 大小）
#标准做法：正如 Workbuddy 说的，1 到 2 个窗口长度（Sliding Window Size）。
#决策三：正常段不能只从事件附近来？
#标准做法：负样本采样（Negative Sampling）。
#你怎么做：导师的 labeling.py 已经标了偷窃区间。那你就写个简单的随机抽帧脚本，在整部视频中除了偷窃区间之外的所有时间，随机抽出等量的 30 帧，作为绝对正常的样本（Hard Negative 和 Easy Negative 混合）。

if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Sort CSV files based on the 'label' column and apply frame skipping.")
    parser.add_argument("input_directory", type=str, help="Path to the input directory containing CSV files.")
    parser.add_argument("output_directory", type=str, help="Path to the output directory to save sorted CSV files.")
    parser.add_argument("frame_skip", type=int, help="Frame skip value to process every nth row.")

    # Parse arguments
    args = parser.parse_args()

    # Call the sorting function
    sort_csv_files(args.input_directory, args.output_directory, args.frame_skip)




# command : python sort_csv_files.py <input_directory> <output_directory> <frame_skip_value>
#           python sort_csv_files.py \
#           "D:/yolov11_pose_estimation/Yolov11_pose_estimation/Dataset/shoplifting_scaleDown_augmentation_csv/" \
#           "D:/yolov11_pose_estimation/Yolov11_pose_estimation/Dataset/shoplifting_scaleDown_augmentation_csv_sorted_based_on_label/" \
#            3
