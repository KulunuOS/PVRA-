"""Pose and keypoint helpers for PVRA evaluation.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import os
import pickle as pkl

import numpy as np


def best_fit_transform(source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    """Least-squares rigid transform mapping source points onto target points."""
    if source_points.shape != target_points.shape:
        raise ValueError(f"Point shapes differ: {source_points.shape} != {target_points.shape}")
    if np.isnan(source_points).any() or np.isnan(target_points).any():
        raise ValueError("Cannot fit transform with NaN keypoints")

    centroid_source = np.mean(source_points, axis=0)
    centroid_target = np.mean(target_points, axis=0)
    source_centered = source_points - centroid_source
    target_centered = target_points - centroid_target

    covariance = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T

    translation = centroid_target - rotation @ centroid_source
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def homogeneous_from_rt(rt: np.ndarray) -> np.ndarray:
    """Convert a 3x4 or 4x4 pose array to a 4x4 homogeneous matrix."""
    pose = np.asarray(rt, dtype=np.float64)
    if pose.shape == (4, 4):
        return pose
    if pose.shape != (3, 4):
        raise ValueError(f"Expected pose shape (3, 4) or (4, 4), got {pose.shape}")
    return np.vstack([pose, [0.0, 0.0, 0.0, 1.0]])


def transform_pose(left_transform: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Apply a frame transform to a homogeneous pose."""
    return np.asarray(left_transform, dtype=np.float64) @ homogeneous_from_rt(pose)


def load_object_keypoints(kps_dir: str, object_id: int, num_keypoints: int = 8) -> np.ndarray:
    path = os.path.join(kps_dir, f"{object_id}_fps_{num_keypoints}.pkl")
    with open(path, "rb") as f:
        keypoints = pkl.load(f)
    return np.asarray(keypoints, dtype=np.float64)

