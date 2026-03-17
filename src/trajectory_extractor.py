import cv2
import pandas as pd
import os
from video_processor import detect_objects
from tracker import track_objects

data = [] 

frame_skip = 5   # process every 5th frame


def process_video(video_path, label):

    cap = cv2.VideoCapture(video_path)
    frame_id = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Skip frames
        if frame_id % frame_skip != 0:
            frame_id += 1
            continue

        detections = detect_objects(frame)
        tracks = track_objects(detections, frame)

        for t in tracks:

            track_id, x1, y1, x2, y2 = t

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            data.append([
                frame_id,
                track_id,
                cx,
                cy,
                label
            ])

        frame_id += 1

    cap.release()


def process_folder(folder_path, label):

    for file in os.listdir(folder_path):

        if file.endswith(".mp4") or file.endswith(".avi") or file.endswith(".mov"):

            video_path = os.path.join(folder_path, file)
            print("Processing:", video_path)

            process_video(video_path, label)


def save_data():

    df = pd.DataFrame(
        data,
        columns=["frame", "id", "x", "y", "label"]
    )

    save_dir = os.path.join(os.path.dirname(__file__), "..", "data", "trajectories")
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "trajectory_data.csv")

    df.to_csv(save_path, index=False)

    print("Trajectory dataset saved at:", save_path)


if __name__ == "__main__":

    base_path = os.path.join(os.path.dirname(__file__), "..", "data", "videos")

    normal_path = os.path.join(base_path, "normal")
    snatching_path = os.path.join(base_path, "snatching")

    # Process normal videos
    process_folder(normal_path, "normal")

    # Process snatching videos
    process_folder(snatching_path, "snatching")

    save_data()

    print("Trajectory extraction completed!")