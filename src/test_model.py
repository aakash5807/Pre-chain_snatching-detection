import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from config import MODEL_PATH, SEQUENCE_LENGTH

TEST_FOLDER = "data/videos/test"

# features used by model
FEATURE_COLUMNS = ["x","y","speed","acceleration","direction"]


def compute_features(df):

    df["speed"] = np.sqrt(
        df["x"].diff()**2 + df["y"].diff()**2
    )

    df["acceleration"] = df["speed"].diff()

    df["direction"] = np.arctan2(
        df["y"].diff(),
        df["x"].diff()
    )

    df.fillna(0, inplace=True)

    return df


def create_sequences(features):

    sequences = []

    for i in range(len(features) - SEQUENCE_LENGTH):
        sequences.append(features[i:i+SEQUENCE_LENGTH])

    return np.array(sequences, dtype="float32")


def extract_simple_trajectory(video_path):

    cap = cv2.VideoCapture(video_path)

    trajectory = []

    frame_id = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        h, w = frame.shape[:2]

        # dummy trajectory (center movement)
        x = w//2
        y = h//2

        trajectory.append([frame_id, x, y])

        frame_id += 1

    cap.release()

    df = pd.DataFrame(
        trajectory,
        columns=["frame","x","y"]
    )

    return df


def test_video(video_path, model):

    print("\nTesting:", video_path)

    df = extract_simple_trajectory(video_path)

    df = compute_features(df)

    features = df[FEATURE_COLUMNS].values.astype("float32")

    sequences = create_sequences(features)

    if len(sequences) == 0:
        print("Video too short")
        return

    predictions = model.predict(sequences)

    risk_score = np.mean(predictions)

    if risk_score > 0.5:
        label = "HIGH RISK"
    else:
        label = "NORMAL"

    print("Prediction:", label)
    print("Risk score:", risk_score)


def main():

    model = load_model(MODEL_PATH)

    print("Model loaded")

    for video in os.listdir(TEST_FOLDER):

        video_path = os.path.join(TEST_FOLDER, video)

        if video.endswith(".mp4") or video.endswith(".avi"):

            test_video(video_path, model)


if __name__ == "__main__":
    main()