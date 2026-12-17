import numpy as np
from scipy.spatial.transform import Rotation


def adjust(
    pose: np.ndarray, pivot: np.ndarray, xyz: np.ndarray, angles: np.ndarray
) -> np.ndarray:
    """World-axis intrinsic displacement, extrinsic X then Y then Z about current center."""
    rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    out = pose.copy()
    out[:3, :3] = rotation @ pose[:3, :3]
    out[:3, 3] = rotation @ (pose[:3, 3] - pivot) + pivot + xyz
    return out
