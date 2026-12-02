from pathlib import Path
import pandas as pd
import numpy as np
import cv2

videoFile = Path("/data/user/joseu17/NVL/Rotation/Test-Jose-2026-10-01/videos/video_2019-10-03T16_03_57_corrected.avi")
dlcFile = Path("/data/user/joseu17/NVL/Rotation/Test-Jose-2026-10-01/videos/video_2019-10-03T16_03_57_correctedDLC_Resnet50_TestOct1shuffle1_snapshot_best-100.h5")

cap = cv2.VideoCapture(str(videoFile))
fps = cap.get(cv2.CAP_PROP_FPS)

df = pd.read_hdf(dlcFile)

bodyparts = df.columns.get_level_values("bodyparts").unique()

processed = {}

# Extract the x, y coordinates and likelihood for each body part
for bodypart in bodyparts:
    part = df.xs(bodypart, axis=1, level="bodyparts")

    # Select the coordinate columns.
    x = part.xs("x", axis=1, level="coords").iloc[:, 0]
    y = part.xs("y", axis=1, level="coords").iloc[:, 0]
    likelihood = part.xs(
        "likelihood", axis=1, level="coords"
    ).iloc[:, 0]

    processed[bodypart] = pd.DataFrame({
        "x": x.astype(float),
        "y": y.astype(float),
        "likelihood": likelihood.astype(float),
    })
    
# Ideally filter out low likelihood points, but for now we will keep all points.

# Create a coordinates matrix
coordinates = pd.DataFrame(index=df.index)

for bodypart, data in processed.items():
    coordinates[f"{bodypart}_x"] = data["x"]
    coordinates[f"{bodypart}_y"] = data["y"]

# Convert frames to timepoints in seconds
timepoints = np.arange(len(df)) / fps
coordinates.insert(0, "time", timepoints)

# Convert to numpy array
X = coordinates.to_numpy()

# Normalize
X_norm = (X[:, 1:] - np.mean(X[:, 1:], axis=0)) / np.std(X[:, 1:], axis=0)
X_norm = np.hstack((X[:, [0]], X_norm))  # Add time column back

print("Processed data shape:", X_norm.shape)
print("First 5 rows of normalized data:\n", X_norm[:5])
print("Invalid values in normalized data:", np.isnan(X_norm).sum())

pd.DataFrame(X_norm).to_csv("processed_dlc_coords.csv", index=False)