import tkinter as tk
from tkinter import filedialog
import cv2, os, csv
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageTk
import threading

#用来人工打标签标注异常行为时间段的播放器-按钮

model = YOLO("yolo11s-pose.pt")
names = model.model.names

# Global variables
cap = None
fps = None
selected_track_id = None
count = 0
start_frame = None
end_frame = None
paused = False
keypoints_data = []  # To store keypoints
formatted_name = ""
track_label_active = False  # Flag to indicate shoplifting labeling is active
video_name = ""  # Store the video name
frame_skip_interval = 3  # Default frame skipping interval

# Function to upload video
def upload_video():
    global cap, fps, formatted_name, video_name
    file_path = filedialog.askopenfilename(title="Select Video", filetypes=[("MP4 Files", "*")])
    if file_path:
        filename = os.path.splitext(os.path.basename(file_path))[0]
        video_name = filename
        formatted_name = filename.replace("(", "_").replace(")", "").replace(" ", "") + "_out.csv"

        cap = cv2.VideoCapture(file_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        status_label.config(text=f"Video loaded: {file_path.split('/')[-1]}")
        run_button.config(state=tk.NORMAL)  # Enable "Run Video" button

# Function to run video processing in a separate thread
def run_video_in_background():
    threading.Thread(target=run_video, daemon=True).start()

# Function to process video
def run_video():
    global cap, count, paused, start_frame, end_frame, selected_track_id, keypoints_data, track_label_active
    count = 0

    while True:
        if paused:
            continue

        ret, frame = cap.read()
        if not ret:
            break

        count += 1
        if count % frame_skip_interval != 0:  # Process every 'frame_skip_interval' frame
            continue

        frame = cv2.resize(frame, (800, 600))
        original_frame = frame.copy()

        # Run YOLO with tracking enabled
        results = model.track(frame, persist=True, verbose=False)

        for r in results:
            if r.keypoints is not None:
                keypoints = r.keypoints.xyn.tolist()  # Normalized keypoints
                track_ids = getattr(r.boxes, "id", None)

                # Extract and validate track IDs
                if track_ids is not None:
                    try:
                        track_ids = track_ids.int().cpu().tolist()
                    except AttributeError:
                        track_ids = [None] * len(keypoints)
                else:
                    track_ids = [None] * len(keypoints)

                for idx, kpts in enumerate(keypoints):
                    track_id = track_ids[idx]

                    # Determine label
                    label = "normal"
                    if track_label_active and track_id == selected_track_id:
                        label = "bending"

                    # Draw bounding box
                    if r.boxes is not None and len(r.boxes.xyxy) > 0:  # Ensure there are boxes
                        box = r.boxes.xyxy[idx]  # Bounding box coordinates
                        x1, y1, x2, y2 = [int(coord) for coord in box]
                        color = (0, 255, 0) if label == "bending" else (255, 0, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Visualize track ID on the frame
                    if track_id is not None:
                        cv2.putText(
                            frame,
                            f"ID: {track_id}",
                            (int(kpts[0][0] * frame.shape[1]), int(kpts[0][1] * frame.shape[0])),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            2
                        )

                    # Save keypoints and track ID
                    data = {f"x{j}": k[0] for j, k in enumerate(kpts)}
                    data.update({f"y{j}": k[1] for j, k in enumerate(kpts)})
                    data.update({"track_id": track_id, "label": label})
                    keypoints_data.append(data)

        # Update canvases with processed frames
        img = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(Image.fromarray(img))
        canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
        canvas.image = img_tk

        img1 = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img1_tk = ImageTk.PhotoImage(Image.fromarray(img1))
        canvas1.create_image(0, 0, anchor=tk.NW, image=img1_tk)
        canvas1.image = img1_tk

        # Update the UI
        window.update_idletasks()
        window.update()

    # Save keypoints if the video ends before End Frame is pressed
    save_keypoints_to_csv()
    cap.release()
    cv2.destroyAllWindows()

# Function to save keypoints to CSV
def save_keypoints_to_csv():
    global keypoints_data, formatted_name, video_name

    # Ensure the '1' directory exists
    output_directory = "D:/testing/bend/"
    os.makedirs(output_directory, exist_ok=True)

    # Create the full file path for saving the CSV
    file_path = os.path.join(output_directory, formatted_name)

    with open(file_path, "w", newline="") as csvfile:
        # Fieldnames with video_name added and x-y interleaved
        fieldnames = ["video_name", "track_id", "label"] + [f"{xy}{i}" for i in range(17) for xy in ("x", "y")]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        # Correctly order the data in each row
        for entry in keypoints_data:
            row = {
                "video_name": video_name,
                "track_id": entry["track_id"],
                "label": entry["label"],
            }
            for i in range(17):
                row[f"x{i}"] = entry.get(f"x{i}", "")
                row[f"y{i}"] = entry.get(f"y{i}", "")
            writer.writerow(row)

    status_label.config(text=f"Keypoints saved to {file_path}")

# Function to set start frame
def set_start_frame():
    global start_frame, paused
    paused = True
    start_frame = count
    status_label.config(text=f"Start frame set to {start_frame}")
    track_id_entry.config(state=tk.NORMAL)

# Function to set end frame
def set_end_frame():
    global end_frame, paused, track_label_active
    end_frame = count
    paused = False
    track_label_active = False  # Stop labeling as shoplifting
    status_label.config(text=f"End frame set to {end_frame}")

# Function to set track ID
def set_track_id():
    global selected_track_id, track_label_active, paused
    track_id = track_id_entry.get()
    try:
        selected_track_id = int(track_id)
        track_label_active = True  # Start labeling as shoplifting
        paused = False  # Resume video processing
        status_label.config(text=f"Tracking ID set to {selected_track_id}. Shoplifting label active.")
        track_id_entry.config(state=tk.DISABLED)
    except ValueError:
        status_label.config(text="Invalid Track ID")

# Function to set frame skip interval
def set_frame_skip():
    global frame_skip_interval
    try:
        frame_skip_interval = int(frame_skip_entry.get())
        if frame_skip_interval <= 0:
            raise ValueError
        status_label.config(text=f"Frame skip interval set to {frame_skip_interval}")
    except ValueError:
        status_label.config(text="Invalid frame skip interval. Please enter a positive integer.")

# Initialize Tkinter window
window = tk.Tk()
window.title("Pose Estimation and Keypoint Saving")

# Buttons and UI elements
upload_button = tk.Button(window, text="Upload Video", command=upload_video)
upload_button.pack()

run_button = tk.Button(window, text="Run Video", state=tk.DISABLED, command=run_video_in_background)
run_button.pack()

status_label = tk.Label(window, text="No video loaded")
status_label.pack()

track_id_label = tk.Label(window, text="Enter Track ID to Label as Shoplifting:")
track_id_label.pack()

track_id_entry = tk.Entry(window, state=tk.DISABLED)
track_id_entry.pack()

frame_skip_label = tk.Label(window, text="Enter Frame Skip Interval:")
frame_skip_label.pack()

frame_skip_entry = tk.Entry(window)
frame_skip_entry.pack()

set_frame_skip_button = tk.Button(window, text="Set Frame Skip", command=set_frame_skip)
set_frame_skip_button.pack()

start_button = tk.Button(window, text="Set Start Frame", command=set_start_frame)
start_button.pack()

end_button = tk.Button(window, text="Set End Frame", command=set_end_frame)
end_button.pack()

set_track_button = tk.Button(window, text="Set Track ID", command=set_track_id)
set_track_button.pack()

# Canvases for video display
canvas = tk.Canvas(window, width=800, height=600)
canvas.pack(side=tk.LEFT)

canvas1 = tk.Canvas(window, width=800, height=600)
canvas1.pack(side=tk.RIGHT)

window.mainloop()