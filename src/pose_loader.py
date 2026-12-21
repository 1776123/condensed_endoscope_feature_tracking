"""Timestamp synchronization and rigid pose interpolation."""

import numpy as np

from scipy.spatial.transform import Rotation, Slerp

# Getting the rigid transformation at a given timestamp by interpolating between the two nearest timestamps in the tracking data.
def load_poses(path):
    """Load timestamped rigid transformations."""
    data = np.loadtxt(path)
    timestamps = data[:, 0].astype(np.int64)
    # Converting meters to mm
    translations = data[:, 1:4] * 1000
    quaternions = data[:, 4:8]
    order = np.argsort(timestamps)
    return (timestamps[order], translations[order],quaternions[order])

# Interpolate rigid pose at a requested timestamp.
def interpolate_pose(timestamp, timestamps, translations, quaternions,max_gap_ms=100):
    timestamp = int(timestamp)
    if timestamp < timestamps[0] or timestamp > timestamps[-1]:
        raise ValueError("Timestamp precedes or exceeds tracking data.")
    upper = np.searchsorted(timestamps, timestamp)
    # Exact timestamp match
    if timestamps[upper] == timestamp:
        translation = translations[upper]
        rotation = Rotation.from_quat(quaternions[upper]).as_matrix()
    else:
        lower = upper - 1
        t1 = timestamps[lower]
        t2 = timestamps[upper]
        gap_ms = (t2 - t1) / 1e6
        if gap_ms > max_gap_ms: raise ValueError(f"Tracking gap too large: {gap_ms:.2f} ms")
        alpha = (timestamp - t1) / (t2 - t1)
        # Linear translation interpolation
        translation = ((1 - alpha) * translations[lower]+ alpha * translations[upper])
        # Quaternion interpolation
        rotations = Rotation.from_quat(quaternions[[lower, upper]])
        slerp = Slerp([0.0, 1.0],rotations)
        rotation = slerp(alpha).as_matrix()
    # Homogeneous transformation
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T