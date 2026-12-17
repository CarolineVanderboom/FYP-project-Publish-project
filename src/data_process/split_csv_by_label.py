import os
import pandas as pd
import argparse

### 他的sort&split本身就有功能重叠的冗余代码
### 统筹到event_extractor里 完成标签匹配+跳帧+产出事件切片
def split_and_save_by_label(input_directory, normal_output_file, shoplifting_output_file):
    # Initialize empty DataFrames to store data
    #这里因为选用事件级切片 data会变成事件集
    normal_data = pd.DataFrame()#造一张空表
    shoplifting_data = pd.DataFrame()

    # Loop through all files in the input directory
    for filename in os.listdir(input_directory):
        if filename.endswith(".csv"):  # Process only CSV files
            filepath = os.path.join(input_directory, filename)

            # Read the CSV file
            df = pd.read_csv(filepath)

            # Ensure 'label' column exists
            if 'label' in df.columns:
                # Append rows with 'normal' label to normal_data
                #ignore_index 无视所有原本自带行号全部重编 避免撞号
                normal_data = pd.concat([normal_data, df[df['label'] == 'normal']], ignore_index=True)

                # Append rows with 'shoplifting' label to shoplifting_data
                shoplifting_data = pd.concat([shoplifting_data, df[df['label'] == 'shoplifting']], ignore_index=True)
            else:
                print(f"Skipping {filename}: 'label' column not found.")

    # Save the combined data to the respective output files
    normal_data.to_csv(normal_output_file, index=False)
    shoplifting_data.to_csv(shoplifting_output_file, index=False)

    print(f"All 'normal' data saved to {normal_output_file}")
    print(f"All 'shoplifting' data saved to {shoplifting_output_file}")


if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Split and save data by label ('normal' or 'shoplifting').")
    parser.add_argument("input_directory", type=str, help="Path to the input directory containing CSV files.")
    parser.add_argument("normal_output_file", type=str, help="Path to save the combined 'normal' data.")
    parser.add_argument("shoplifting_output_file", type=str, help="Path to save the combined 'shoplifting' data.")

    # Parse arguments
    args = parser.parse_args()

    # Call the split and save function
    split_and_save_by_label(args.input_directory, args.normal_output_file, args.shoplifting_output_file)


# command : python split_csv_by_label.py \
# "D:/yolov11_pose_estimation/Yolov11_pose_estimation/Dataset/shoplifting_scaleDown_augmentation_csv_sorted_based_on_label/" \
# "D:/yolov11_pose_estimation/Yolov11_pose_estimation/Dataset/shoplifting_scaleDown_augmentation_csv_sorted_based_on_label/normal.csv" \
# "D:/yolov11_pose_estimation/Yolov11_pose_estimation/Dataset/shoplifting_scaleDown_augmentation_csv_sorted_based_on_label/shoplifting.csv"