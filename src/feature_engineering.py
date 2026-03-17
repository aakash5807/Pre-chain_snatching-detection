import pandas as pd
import numpy as np

def compute_features():

    df = pd.read_csv("data/trajectories/trajectory_data.csv")

    # convert label text to numeric
    df["label"] = df["label"].map({"normal":0, "snatching":1})

    df["speed"] = np.sqrt(
        df["x"].diff()**2 + df["y"].diff()**2
    )

    df["acceleration"] = df["speed"].diff()

    df["direction"] = np.arctan2(
        df["y"].diff(),
        df["x"].diff()
    )

    df.fillna(0,inplace=True)

    df.to_csv("data/trajectories/features.csv",index=False)

    print("Features generated")

compute_features()