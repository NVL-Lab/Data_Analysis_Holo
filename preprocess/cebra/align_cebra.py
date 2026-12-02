import numpy as np
import pandas as pd

def timestamps2seconds(df):
    parts = df.iloc[:, 0].astype(str).str.strip().str.split(r"\s+", expand=True)
    a = parts.iloc[:, :4].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    return a[:, 0] * 3600 + a[:, 1] * 60 + a[:, 2] + a[:, 3] / 1000

def align_dlc2calcium(dlc_df, dlc_t, ca2_df, ca2_t):
    
    """
    Align DLC coordinates to calcium-imaging timestamps.

    dlc_df:       (video frames, coordinates/features)
    dlc_t:        (video timestamps)
    ca2_df:       (neurons, calcium frames)
    ca2_t:        (calcium timestamps)
    """
    dlc_df = np.asarray(dlc_df)
    dlc_t = np.asarray(dlc_t, dtype=float)
    ca2_df = np.asarray(ca2_df)
    ca2_t = np.asarray(ca2_t, dtype=float)
    
    # Restrict calcium data to the common recording interval
    start = max(dlc_t[0], ca2_t[0])
    end = min(dlc_t[-1], ca2_t[-1])

    ca_mask = (ca2_t >= start) & (ca2_t <= end)
    ca_idx = np.flatnonzero(ca_mask)
    target_t = ca2_t[ca_mask]

    if len(target_t) == 0:
        raise ValueError("The recordings have no overlapping time.")
    
    # Select the first DLC frame at or after each calcium timestamp
    video_idx = np.searchsorted(dlc_t, target_t, side="left")

    # Keep only calcium timestamps that have a corresponding DLC frame
    valid = video_idx < len(dlc_t)

    video_idx = video_idx[valid]
    target_t = target_t[valid]
    ca_idx = ca_idx[valid]

    # Align both datasets
    dlc_aligned = dlc_df[video_idx]
    ca2_aligned = ca2_df[:, ca_idx].T

    # Positive values mean the selected DLC frame is later
    timing_error_ms = (dlc_t[video_idx] - target_t) * 1000

    return dlc_aligned, ca2_aligned, timing_error_ms, target_t, video_idx, ca_idx
    
    
