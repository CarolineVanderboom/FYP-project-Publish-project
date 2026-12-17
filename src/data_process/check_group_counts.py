import pandas as pd
import argparse


def main(input_file, output_file, sequence_value):
    # Load data
    data = pd.read_csv(input_file)

    # Group by 'video_name' and 'track_id' and calculate the size of each group
    counts = data.groupby(['video_name', 'track_id']).size().reset_index(name='count')

    # Identify groups where count is not equal to the specified sequence value
    groups_not_matching_sequence = counts[(counts['count'] != sequence_value)]

    # Print groups where the count is not equal to the sequence value
    if not groups_not_matching_sequence.empty:
        print("*" * 30)
        print(f"Groups with count not equal to {sequence_value}:")
        print(groups_not_matching_sequence)
    else:
        print(f"All groups have exactly {sequence_value} rows.")

    # Check for duplicate groups (if any)
    duplicate_groups = counts[counts.duplicated(subset=['video_name', 'track_id'], keep=False)]

    # Print duplicate groups
    if not duplicate_groups.empty:
        print("*" * 30)
        print("Duplicate groups:")
        print(duplicate_groups)
    else:
        print("No duplicate groups found.")

    # Save the counts DataFrame to the output CSV file
    counts.to_csv(output_file, index=False)

    print("*" * 30)
    print("DataFrame saved successfully to:", output_file)

    # Print overall counts DataFrame
    print("*" * 30)
    print("Counts:")
    print(counts)


if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Check group counts and save results.")
    parser.add_argument("input_file", type=str, help="Path to the input CSV file.")
    parser.add_argument("output_file", type=str, help="Path to the output CSV file.")
    parser.add_argument("sequence_value", type=int, help="Expected sequence length.")

    # Parse command-line arguments
    args = parser.parse_args()

    # Call the main function
    main(args.input_file, args.output_file, args.sequence_value)


# command : python check_group_counts.py input.csv output.csv 5