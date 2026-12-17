import pandas as pd
import argparse

#切片视频为等长不重叠序列 丢弃不足长片段 和LSTM输入要求保持一致 但丢失数据必须可见（必须有check_group_counts)
# sequence_length定法见笔记
def create_non_overlapping_sequences(group, sequence_length=5):
    """
    Creates non-overlapping sequences of a specified length from the group.
    - If the group has fewer rows than the sequence length, it is skipped.
    - If there are extra rows that do not fit into a full sequence, they are ignored.
    """
    num_rows = len(group)

    if num_rows < sequence_length:
        # Skip groups with fewer rows than the sequence length
        return pd.DataFrame()

    # Create non-overlapping sequences
    sequences = []
    for i in range(0, num_rows, sequence_length):
        if i + sequence_length <= num_rows:
            sequence = group.iloc[i:i + sequence_length].copy()
            sequence['sequence_id'] = i // sequence_length  # Add sequence identifier
            sequences.append(sequence)

    return pd.concat(sequences, ignore_index=True)


def main(input_file, output_file, sequence_length):
    # Load data
    data = pd.read_csv(input_file)

    # Group by video_name and track_id 唯一的身份钥匙
    ## Mediapipe 不会主动提供 所以需要手动构建跟踪器代码
    #直接用过supervision 库的 ByteTrack / 自己写 IoU/Centroid 跟踪器（~60 行？
    processed_data = []
    grouped = data.groupby(['video_name', 'track_id'])

    # Process each group
    for _, group in grouped:
        sequences = create_non_overlapping_sequences(group, sequence_length)
        if not sequences.empty:
            processed_data.append(sequences)

    # Combine all processed sequences
    result = pd.concat(processed_data, ignore_index=True)

    # Save to the output CSV file
    result.to_csv(output_file, index=False)
    print(f"Non-overlapping sequences saved to: {output_file}")


if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Generate non-overlapping sequences from input CSV.")
    parser.add_argument("input_file", type=str, help="Path to the input CSV file.")
    parser.add_argument("output_file", type=str, help="Path to the output CSV file.")
    parser.add_argument("sequence_length", type=int, help="Sequence length for non-overlapping sequences.")

    # Parse command-line arguments
    args = parser.parse_args()

    # Call the main function
    main(args.input_file, args.output_file, args.sequence_length)



