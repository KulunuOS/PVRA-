"""Convert PVRA offset predictions into keypoint and pose estimates.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import DBSCAN


def _offsets_to_keypoint_first(pred_offsets: torch.Tensor) -> torch.Tensor:
    """Normalize offset tensor to shape [num_keypoints, num_points, 3]."""
    if pred_offsets.dim() != 3:
        raise ValueError(f"Expected 3D offset tensor, got {tuple(pred_offsets.shape)}")
    if pred_offsets.shape[1] == 3:
        return pred_offsets.permute(0, 2, 1).contiguous()
    if pred_offsets.shape[2] == 3:
        return pred_offsets.contiguous()
    raise ValueError(f"Cannot infer offset layout from {tuple(pred_offsets.shape)}")


def voted_keypoints(point_cloud_xyz: torch.Tensor, pred_offsets: torch.Tensor) -> torch.Tensor:
    """Return per-point keypoint votes with shape [K, N, 3]."""
    offsets = _offsets_to_keypoint_first(pred_offsets)
    num_keypoints, num_points, _ = offsets.shape
    cloud = point_cloud_xyz.reshape(1, num_points, 3).repeat(num_keypoints, 1, 1)
    return cloud + offsets


def cluster_keypoints_dbscan(
    keypoint_votes: torch.Tensor,
    point_mask: torch.Tensor,
    eps: float = 0.01,
    min_samples: int = 1,
    min_votes: int = 11,
) -> np.ndarray:
    """Cluster voted points for each keypoint and return one center per keypoint.

    The largest DBSCAN cluster is used, matching the historical local workflow.
    If a keypoint has too few votes, its row is filled with NaNs.
    """
    if point_mask.dim() != 1:
        point_mask = point_mask.reshape(-1)
    mask = point_mask.bool().cpu()
    votes = keypoint_votes.detach().cpu()
    predicted = np.empty((votes.shape[0], 3), dtype=np.float64)

    for keypoint_idx in range(votes.shape[0]):
        selected = votes[keypoint_idx, mask, :].numpy().reshape(-1, 3)
        if selected.shape[0] < min_votes:
            predicted[keypoint_idx, :] = np.nan
            continue

        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(selected)
        labels = clustering.labels_
        largest_label = max(set(labels), key=lambda label: np.sum(labels == label))
        predicted[keypoint_idx, :] = np.mean(selected[labels == largest_label], axis=0)

    return predicted
