"""Implement PointNet++ feature-propagation layers used by PVRA.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import (
    division,
    absolute_import,
    with_statement,
    print_function,
    unicode_literals,
)

if False:
    # Workaround for type hints without depending on the `typing` module
    from typing import *


import torch
import torch.nn as nn
from pytorch3d.ops import knn_points, knn_gather

def three_nn_pytorch3d(unknown, known):
    """
    Finds the 3 nearest neighbors for each point in `unknown` from the set `known`.

    Args:
        unknown (torch.Tensor): (B, n, 3) xyz positions of the unknown (denser) set
        known   (torch.Tensor): (B, m, 3) xyz positions of the known (coarser) set

    Returns:
        dist2 (torch.Tensor): Squared distances to the 3 neighbors, (B, n, 3)
        idx   (torch.Tensor): Indices of the 3 neighbors, (B, n, 3)
    """
    # knn_points returns a namedtuple with:
    #  - dists: (B, n, K) squared distances to each of the K neighbors
    #  - idx:   (B, n, K) indices of the neighbors in `known`
    #  - knn:   (B, n, K, 3) coordinates of those neighbors
    knn_output = knn_points(
        unknown, 
        known, 
        K=3, 
        return_sorted=False  # We don't necessarily need them sorted
    )
    dist2 = knn_output.dists   # (B, n, 3), squared distances
    idx   = knn_output.idx     # (B, n, 3)

    return dist2, idx

def three_interpolate_pytorch3d2(points, idx, weight):
    """
    Interpolates features from 3 neighbors given their indices and weights.

    Args:
        points (torch.Tensor): (B, C, M) features of the known (coarser) set
        idx (torch.Tensor):    (B, n, 3) indices of neighbors
        weight (torch.Tensor): (B, n, 3) interpolation weights

    Returns:
        torch.Tensor: (B, C, n), interpolated features
    """
    B, C, M = points.shape
    B2, n, K = idx.shape  # K=3 in typical usage

    # 1) Use torch.gather to pick out the neighbors in `points` along dim=2
    # idx has shape (B, n, 3), expand so it can match shape in gather
    idx_expanded = idx.unsqueeze(1).expand(-1, C, -1, -1)  
    # => (B, C, n, 3)

    gathered = torch.gather(points, dim=2, index=idx_expanded)
    # => shape (B, C, n, 3)

    # 2) Multiply by weights and sum
    # weight => (B, n, 3), expand to (B, 1, n, 3) for broadcast
    w_expanded = weight.unsqueeze(1) 
    # => (B, 1, n, 3)

    # Weighted sum along the last dimension (3 neighbors)
    interpolated = (gathered * w_expanded).sum(dim=-1)
    # => (B, C, n)

    return interpolated


def three_interpolate_pytorch3d(points, idx, weight):
    """
    Interpolates features from 3 neighbors given their indices and weights.
    
    Args:
        points (torch.Tensor): (B, C, M) features for the 'known' set
        idx (torch.Tensor):    (B, n, 3) neighbor indices
        weight (torch.Tensor): (B, n, 3) interpolation weights

    Returns:
        torch.Tensor: (B, C, n) interpolated features
    """
    B, C, M = points.shape
    B2, n, K = idx.shape  # K=3 usually

    # 1) Transpose points to (B, M, C) so knn_gather can handle it
    points_t = points.transpose(1, 2).contiguous()  # => (B, M, C)

    # 2) knn_gather => shape (B, n, K, C)
    #    We pass idx (B, n, K) + features (B, M, C)
    gathered = knn_gather(points_t, idx)  # (B, n, K, C)

    # 3) Permute to (B, C, n, K) so we can multiply by weights easily
    gathered = gathered.permute(0, 3, 1, 2).contiguous()  # => (B, C, n, K)

    # 4) Expand weight => (B, 1, n, K)
    w_expanded = weight.unsqueeze(1)  # => (B, 1, n, 3)

    # 5) Weighted sum over the K dimension => (B, C, n)
    interpolated = (gathered * w_expanded).sum(dim=3)

    return interpolated



class SharedMLP(nn.Sequential):
    """
    Shared Multi-Layer Perceptron using Conv2d to replace pt_utils.SharedMLP.
    """
    def __init__(self, layers, bn=True, activation=nn.ReLU(inplace=True)):
        super(SharedMLP, self).__init__()
        for i in range(len(layers) - 1):
            self.add_module(
                f"layer{i}",
                nn.Conv2d(
                    layers[i],
                    layers[i + 1],
                    kernel_size=1,
                    bias=not bn
                )
            )
            if bn:
                self.add_module(f"bn{i}", nn.BatchNorm2d(layers[i + 1]))
            if activation is not None:
                self.add_module(f"activation{i}", activation)

class PointnetFPModule(nn.Module):
    r"""
    Propagates the features of one set to another using 3-NN + weighted interpolation.

    Parameters
    ----------
    mlp : list
        PointNet++ MLP layer widths
    bn : bool
        Use batch normalization
    """
    def __init__(self, mlp, bn=True):
        super(PointnetFPModule, self).__init__()
        self.mlp = SharedMLP(mlp, bn=bn)

    def forward(self, unknown, known, unknown_feats, known_feats):
        r"""
        Args:
            unknown (torch.Tensor): (B, n, 3) xyz of the "unknown" (denser) set
            known   (torch.Tensor): (B, m, 3) xyz of the "known"   (coarser) set
            unknown_feats (torch.Tensor): (B, C1, n) features for the "unknown" set
            known_feats   (torch.Tensor): (B, C2, m) features for the "known" set

        Returns:
            new_features (torch.Tensor): (B, mlp[-1], n) updated features for the unknown set
        """

        # 1) If 'known' is not None, perform 3-NN search + interpolation
        if known is not None:
            # a) Find the 3 nearest neighbors (squared distances + indices)
            dist2, idx = three_nn_pytorch3d(unknown, known)

            # b) Convert squared distances to "dist", then do inverse distance weighting
            dist = torch.sqrt(dist2 + 1e-8)      # avoid zero in sqrt
            dist_recip = 1.0 / (dist + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)  # (B, n, 1)
            weight = dist_recip / norm  # (B, n, 3)

            # c) Interpolate features from known_feats -> unknown points
            interpolated_feats = three_interpolate_pytorch3d(known_feats, idx, weight)
        else:
            # If 'known' is None, replicate the known_feats across all 'unknown' points
            #   known_feats: (B, C2, m)
            #   unknown:    (B, n, 3) => replicate for n
            interpolated_feats = known_feats.expand(
                known_feats.size(0), known_feats.size(1), unknown.size(1)
            )

        # 2) Optionally, concatenate any existing feats from the unknown set (skip connection)
        if unknown_feats is not None:
            # (B, C2 + C1, n)
            new_features = torch.cat([interpolated_feats, unknown_feats], dim=1)
        else:
            new_features = interpolated_feats

        # 3) Pass through the SharedMLP
        #    Input shape to Conv2d: (B, channels, n, 1) => Output: (B, mlp[-1], n, 1)
        new_features = new_features.unsqueeze(-1)  # (B, ?, n, 1)
        new_features = self.mlp(new_features)      # (B, mlp[-1], n, 1)
        new_features = new_features.squeeze(-1)    # (B, mlp[-1], n)

        return new_features



def test_pointnet_fp_module():
    # -----------------------------
    # 1) Create random inputs
    # -----------------------------
    B = 2     # batch size
    n = 8     # number of unknown (denser) points
    m = 4     # number of known (coarser) points
    C1 = 6    # channels in unknown_feats
    C2 = 9    # channels in known_feats

    # Random 3D coordinates
    unknown = torch.randn(B, n, 3, requires_grad=True, device='cuda')
    known   = torch.randn(B, m, 3, requires_grad=True, device='cuda')

    # Random features
    unknown_feats = torch.randn(B, C1, n, requires_grad=True, device='cuda')
    known_feats   = torch.randn(B, C2, m, requires_grad=True, device='cuda')

    # -----------------------------
    # 2) Instantiate PointnetFPModule
    # -----------------------------
    # Suppose we want an MLP: (C2 + C1) -> 32 -> 64, for instance
    mlp_layers = [C1 + C2, 32, 64]
    pointnet_fp = PointnetFPModule(mlp=mlp_layers, bn=True).cuda()

    # -----------------------------
    # 3) Forward Pass
    # -----------------------------
    out = pointnet_fp(unknown, known, unknown_feats, known_feats)
    # 'out' should be shape (B, mlp[-1], n) = (2, 64, 8)
    print(f"Output shape: {out.shape}")
    assert out.shape == (B, mlp_layers[-1], n), \
        f"Expected shape {(B, mlp_layers[-1], n)}, got {out.shape}"

    # -----------------------------
    # 4) Backward Pass
    # -----------------------------
    # We'll sum the output so we get a scalar, then call backward()
    loss = out.sum()  # shape -> (), a single scalar
    loss.backward()

    # Now we can check if gradients exist for the input features and MLP parameters
    # For 'three_nn' part: We do NOT expect gradients w.r.t. unknown or known coords 
    # (knn_points is not differentiable in that sense),
    # but 'three_interpolate' portion is differentiable w.r.t. known_feats.

    print("Grad check: unknown_feats.grad", unknown_feats.grad is not None)
    print("Grad check: known_feats.grad", known_feats.grad is not None)
    # We can also check if they are non-zero:
    print("unknown_feats.grad sum:", unknown_feats.grad.sum().item())
    print("known_feats.grad sum:", known_feats.grad.sum().item())

    # Check MLP parameter grads
    for name, param in pointnet_fp.mlp.named_parameters():
        print(f"{name} grad sum:", param.grad.sum().item() if param.grad is not None else None)

    # Optional: If you'd like to confirm the shape or magnitude:
    # assert unknown_feats.grad is not None and unknown_feats.grad.abs().sum() > 0, "No gradient for unknown_feats"
    # assert known_feats.grad is not None and known_feats.grad.abs().sum() > 0, "No gradient for known_feats"

    print("Forward & backward test passed!")


if __name__ == "__main__":
    test_pointnet_fp_module()
