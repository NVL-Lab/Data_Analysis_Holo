from pathlib import Path
import pandas as pd
import numpy as np
from scipy.io import loadmat
from align_cebra import align_dlc2calcium, timestamps2seconds
import cebra

dlc_fps = 60
ca2_fps = 30

dlcFile = Path("/data/user/joseu17/NVL/Rotation/processed_dlc_coords.csv")
dlcTimeFile = Path("/data/project/nvl_lab/HoloBMI/Behavior/191003/NVI13/base/video_timestamp_2019-10-03T16_03_57.csv")
ca2File = Path("/data/project/nvl_lab/HoloBMI/Raw/191003/NVI13/D8/BaselineOnline191003T160354.mat")
ca2TimeFile = Path("/data/project/nvl_lab/HoloBMI/Behavior/191003/NVI13/base/sync_2019-10-03T16_03_57.csv")

# Load files
dlc_data = pd.read_csv(dlcFile)
dlc_time_df = pd.read_csv(dlcTimeFile, header=None)
ca2_data = loadmat(ca2File)
ca2_time_df = pd.read_csv(ca2TimeFile, header=None)

# Processed DLC data to match CA2 data dimensions (if needed)
dlc_array = dlc_data.iloc[:, 1:]

ca2_array = ca2_data['baseActivity']
ca2_array = ca2_array[:, ~np.isnan(ca2_array).any(axis=0)]

dlc_time = timestamps2seconds(dlc_time_df)
ca2_time = timestamps2seconds(ca2_time_df)

dlc_aligned, ca2_aligned, timing_error_ms, target_t, video_idx, ca_idx = align_dlc2calcium(
    dlc_array, dlc_time, ca2_array, ca2_time
)

print(dlc_aligned.shape, ca2_aligned.shape, timing_error_ms)

model = cebra.CEBRA(
    model_architecture="offset10-model", # other options available too, CEBRA recommends to start with this one
    batch_size=512,
    learning_rate=3e-4,
    temperature=1.0,
    output_dimensions=3,
    max_iterations=5000,
    conditional="time_delta", # this is the type of model running, refer to CEBRA documentation for other models
    device="cuda_if_available",
    verbose=True,
)

model.fit(ca2_aligned, dlc_aligned)
embedding = model.transform(ca2_aligned)