"""Implement PointNet++ set-abstraction layers used by PVRA.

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

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch3d.ops import ball_query as ball_query_p3d
    
except ImportError:
    raise ImportError("pytorch3d must be installed for QueryAndGroup to work.")

if False:
    # Workaround for type hints without depending on the `typing` module
    from typing import *


#####################################
# 1) SharedMLP (unchanged from your code)
#####################################
class SharedMLP(nn.Sequential):
    """
    Shared Multi-Layer Perceptron using Conv2d.
    Each layer is Conv2d -> (optional) BN2d -> (optional) Activation.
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


#####################################
# 2) Furthest Point Sampling (Pure PyTorch, GPU-friendly)
#####################################
def furthest_point_sampling(points: torch.Tensor, num_samples: int) -> torch.Tensor:
    """
    Furthest Point Sampling (FPS) using pure PyTorch.
    Iteratively selects points that maximize the minimum distance
    to any selected point so far.

    Args:
        points (torch.Tensor): (B, N, 3) xyz coordinates
        num_samples (int): number of points to sample

    Returns:
        torch.Tensor: (B, num_samples) indices of sampled points
    """
    assert points.ndim == 3 and points.shape[2] == 3, \
        "Input 'points' must have shape (B, N, 3)"

    B, N, _ = points.shape
    device = points.device

    # Keep track of each point's closest distance to any chosen point
    distances = torch.ones((B, N), device=device) * 1e10

    # Indices of sampled points
    sampled_indices = torch.zeros((B, num_samples), dtype=torch.long, device=device)

    # 1) Initialize by picking the 0th point in each batch
    first_sample = torch.zeros((B,), dtype=torch.long, device=device)
    sampled_indices[:, 0] = first_sample

    # Dist to the first chosen point
    first_coords = points[torch.arange(B), first_sample, :]  # (B, 3)
    dist = (points - first_coords.unsqueeze(1)).pow(2).sum(dim=2)  # (B, N)
    distances = dist

    # 2) Iterative selection
    for i in range(1, num_samples):
        selected = distances.argmax(dim=1)  # (B,)
        sampled_indices[:, i] = selected

        selected_coords = points[torch.arange(B), selected, :]  # (B, 3)
        dist = (points - selected_coords.unsqueeze(1)).pow(2).sum(dim=2)
        distances = torch.min(distances, dist)

    return sampled_indices


#####################################
# 3) custom_gather_points (Pure PyTorch gather, no loops)
#####################################
def custom_gather_points(input_tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """
    Gather features based on indices (no loops, GPU-friendly).

    Args:
        input_tensor (torch.Tensor): (B, C, N)
        indices (torch.Tensor): (B, npoint)

    Returns:
        torch.Tensor: (B, C, npoint)
    """
    assert input_tensor.ndim == 3, "Input tensor must be (B, C, N)"
    assert indices.ndim == 2, "Indices must be (B, npoint)"

    B, C, N = input_tensor.shape
    _, npoint = indices.shape

    # expand indices to (B, C, npoint)
    indices_3d = indices.unsqueeze(1).expand(B, C, npoint)
    # gather along dim=2
    gathered_features = torch.gather(input_tensor, dim=2, index=indices_3d)
    return gathered_features

def ball_query(radius, nsample, xyz, new_xyz):
    """
    Perform ball query with fallback for -1 indices using vectorized indexing.

    Parameters
    ----------
    radius : float
        radius of the balls
    nsample : int
        maximum number of features in the balls
    xyz : torch.Tensor
        (B, N, 3) xyz coordinates of the features
    new_xyz : torch.Tensor
        (B, npoint, 3) centers of the ball query

    Returns
    -------
    torch.Tensor
        (B, npoint, nsample) indices of features forming the query balls,
        with -1 replaced by a fallback index (last valid or 0).
    """
    # Compute ball query
    lengths1 = torch.full((xyz.shape[0],), new_xyz.shape[1], dtype=torch.int64, device=xyz.device)
    lengths2 = torch.full((xyz.shape[0],), xyz.shape[1], dtype=torch.int64, device=xyz.device)
    query_result = ball_query_p3d(new_xyz, xyz, lengths1, lengths2, nsample, radius)
    idx = query_result.idx  # (B, npoint, nsample)

    # Boolean mask for -1 indices
    mask = (idx == -1)


    # Replace -1 with a placeholder (0) for masking
    idx_masked = idx.clone()
    idx_masked[mask] = 0  # Temporarily replace -1 with 0 to compute fallback

    # Find the last valid index along nsample dimension
    last_valid_idx = idx_masked.amax(dim=-1, keepdim=True)  # Get the last valid index for each query

    # Expand last valid index to match idx shape
    last_valid_idx = last_valid_idx.expand_as(idx)

    # Replace -1 with the last valid index
    idx = torch.where(mask, last_valid_idx, idx)

    return idx


#####################################
# 4) QueryAndGroup (PyTorch3D-based)
#####################################

class QueryAndGroup(nn.Module):
    def __init__(self, radius: float, nsample: int, use_xyz: bool = True):
        super(QueryAndGroup, self).__init__()
        self.radius = radius
        self.nsample = nsample
        self.use_xyz = use_xyz

    def forward(
        self,
        xyz: torch.Tensor,      # (B, N, 3)
        new_xyz: torch.Tensor,  # (B, npoint, 3) or None
        features: torch.Tensor = None  # (B, C, N)
    ) -> torch.Tensor:
        assert xyz.ndim == 3 and xyz.shape[2] == 3, "xyz must be (B, N, 3)"
        if new_xyz is None:
            raise ValueError("new_xyz cannot be None if we are doing a ball query!")
        assert new_xyz.ndim == 3 and new_xyz.shape[2] == 3, \
            "new_xyz must be (B, npoint, 3)"

        B, N, _ = xyz.shape
        _, npoint, _ = new_xyz.shape

        # Perform ball query and extract indices from the KNN object
        #knn_result = ball_query_p3d(p1=new_xyz, p2=xyz, radius=self.radius, K=self.nsample)
        #idx = knn_result.idx  # Replace `idx` with the correct attribute if different

        idx = ball_query(self.radius, self.nsample, xyz, new_xyz)

        #print("idx shape:", idx.shape)
        #print("idx :", idx)


        if (idx < 0).any():
            raise ValueError("ball_query_p3d returned invalid indices. Ensure that radius and nsample are set appropriately and that xyz contains sufficient points.")

        # Group points based on indices using torch.gather
        grouped_xyz = group_points(xyz.permute(0, 2, 1), idx)
        grouped_xyz = grouped_xyz.permute(0, 2, 3, 1)  # (B, M, nsample, 3)
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)  # (B, M, nsample, 3)
        grouped_xyz = grouped_xyz.permute(0, 3, 1, 2)  # (B, 3, M, nsample)

        # Handle features if provided
        if features is not None:
            grouped_features = group_points(features, idx)

            if self.use_xyz:
                new_features = torch.cat([grouped_xyz, grouped_features], dim=1)
            else:
                new_features = grouped_features
        else:
            assert self.use_xyz, "Cannot have features=None and use_xyz=False!"
            new_features = grouped_xyz

        return new_features

def group_points(points: torch.Tensor, idx: torch.Tensor):
    """
    Gather points based on indices using torch.gather.

    Args:
        points (torch.Tensor): Input features of shape (B, C, N).
        idx (torch.Tensor): Indices of shape (B, M, nsample).

    Returns:
        torch.Tensor: Gathered features of shape (B, C, M, nsample).
    """
    B, C, N = points.shape
    _, M, nsample = idx.shape

    # Flatten idx for efficient gathering
    idx_flat = idx.view(B, -1)  # (B, M * nsample)

    # Gather points
    gathered_points = torch.gather(points, 2, idx_flat.unsqueeze(1).expand(-1, C, -1))  # (B, C, M * nsample)

    # Reshape to (B, C, M, nsample)
    return gathered_points.view(B, C, M, nsample)


    
#####################################
# 5) GroupAll (pure PyTorch)
#####################################
class GroupAll(nn.Module):
    r"""
    Groups all features.

    Parameters
    ----------
    use_xyz : bool
        Whether to include (x, y, z) coordinates in the output
    """

    def __init__(self, use_xyz: bool = True):
        super(GroupAll, self).__init__()
        self.use_xyz = use_xyz

    def forward(
        self,
        xyz: torch.Tensor,        # (B, N, 3)
        new_xyz: torch.Tensor,    # ignored
        features: torch.Tensor = None  # (B, C, N)
    ) -> torch.Tensor:
        r"""
        Parameters
        ----------
        xyz : torch.Tensor
            (B, N, 3) xyz coordinates of the features
        new_xyz : torch.Tensor
            Ignored by GroupAll
        features : torch.Tensor
            (B, C, N) descriptors

        Returns
        -------
        new_features : torch.Tensor
            (B, 3 + C, 1, N) if use_xyz and features is not None
            (B, 3, 1, N) if features=None
            (B, C, 1, N) if use_xyz=False
        """
        # shape => (B, 3, 1, N)
        grouped_xyz = xyz.transpose(1, 2).unsqueeze(2)  # (B, 3, 1, N)

        if features is not None:
            # => (B, C, 1, N)
            grouped_features = features.unsqueeze(2)
            if self.use_xyz:
                # => (B, 3 + C, 1, N)
                new_features = torch.cat([grouped_xyz, grouped_features], dim=1)
            else:
                new_features = grouped_features
        else:
            # must use xyz
            new_features = grouped_xyz

        return new_features




#####################################
# 6) _PointnetSAModuleBase
#####################################
class _PointnetSAModuleBase(nn.Module):
    def __init__(self):
        super(_PointnetSAModuleBase, self).__init__()
        self.npoint = None    # int or None
        self.groupers = None  # nn.ModuleList of QueryAndGroup or GroupAll
        self.mlps = None      # nn.ModuleList of SharedMLP

    def forward(self, xyz, features=None):
        r"""
        Performs set abstraction.

        Args:
            xyz (torch.Tensor): (B, N, 3) input point cloud
            features (torch.Tensor, optional): (B, C, N) descriptors

        Returns:
            new_xyz (torch.Tensor): (B, npoint, 3) sampled points (if npoint is not None)
            new_features (torch.Tensor): shape (B, \sum(mlp_out_channels), npoint)
        """
        new_features_list = []

        # (B, N, 3) => we want (B, 3, N) for gather... but let's keep the approach consistent
        # We'll do the same logic used in the original code:
        xyz_flipped = xyz.transpose(1, 2).contiguous()  # => (B, 3, N)

        # If self.npoint is not None, sample a set of points => new_xyz
        if self.npoint is not None:
            # 1) Compute the indices with furthest_point_sampling
            fps_idx = furthest_point_sampling(xyz, self.npoint)  # (B, npoint)

            # 2) Gather the actual coords => (B, 3, npoint)
            #    Then transpose => (B, npoint, 3)
            new_xyz = custom_gather_points(xyz_flipped, fps_idx).transpose(1, 2).contiguous()
        else:
            new_xyz = None

        # For each scale (radius/nsample), group + MLP
        for i in range(len(self.groupers)):
            # QueryAndGroup or GroupAll
            new_features_i = self.groupers[i](xyz, new_xyz, features)  # => (B, C', npoint, nsample) or (B, C', 1, N)

            # Pass through MLP => (B, mlp_out, npoint, nsample)
            new_features_i = self.mlps[i](new_features_i)

            # Max-pool over the nsample dimension => (B, mlp_out, npoint, 1)
            new_features_i = F.max_pool2d(new_features_i, kernel_size=[1, new_features_i.size(3)])

            # => (B, mlp_out, npoint)
            new_features_i = new_features_i.squeeze(-1)

            new_features_list.append(new_features_i)

        # Concat along channel dimension => (B, sum(mlp_out), npoint)
        new_features = torch.cat(new_features_list, dim=1)

        return new_xyz, new_features


#####################################
# 7) PointnetSAModuleMSG
#####################################
class PointnetSAModuleMSG(_PointnetSAModuleBase):
    r"""
    Pointnet Set Abstraction Module with Multi-Scale Grouping (MSG).

    Parameters
    ----------
    npoint : int
        Number of centroids to sample. If None, no sampling is done.
    radii : list of float
        List of radii for each scale.
    nsamples : list of int
        Number of neighbors to sample in each scale.
    mlps : list of list of int
        Each sub-list describes an MLP. The first element is the input
        channel size; if `use_xyz=True`, 3 is added to this.
    bn : bool
        Whether to use BatchNorm2d in SharedMLP layers.
    use_xyz : bool
        Whether to concatenate xyz with local features.
    """

    def __init__(self, npoint, radii, nsamples, mlps, bn=True, use_xyz=True):
        super(PointnetSAModuleMSG, self).__init__()
        assert len(radii) == len(nsamples) == len(mlps)

        self.npoint = npoint
        self.groupers = nn.ModuleList()
        self.mlps = nn.ModuleList()

        for i in range(len(radii)):
            radius = radii[i]
            nsample = nsamples[i]

            # Build either QueryAndGroup or GroupAll
            if self.npoint is not None:
                self.groupers.append(QueryAndGroup(radius, nsample, use_xyz=use_xyz))
            else:
                self.groupers.append(GroupAll(use_xyz))

            # Adjust the MLP spec for xyz
            mlp_spec = mlps[i]
            if use_xyz:
                mlp_spec[0] += 3

            self.mlps.append(SharedMLP(mlp_spec, bn=bn))


def test_pointnet_module_msg():
    # 1) Create a PointnetSAModuleMSG instance
    #    - We'll pick 2 scales: radius=[5.0, 10.0], nsamples=[6, 3]
    #    - MLPs: first branch -> [6, 3], second branch -> [6, 6]
    #      (If use_xyz=True, we internally add +3 to the first channel in each MLP.)
    from typing import List
    # Make sure you have all your classes in scope or properly imported:
    #   - PointnetSAModuleMSG
    #   - QueryAndGroup / GroupAll
    #   - SharedMLP
    #   - furthest_point_sampling, custom_gather_points
    # (Assuming you've put them in a module or the same file.)
    from __main__ import PointnetSAModuleMSG  # or wherever you defined it

    test_module = PointnetSAModuleMSG(
        npoint=2,
        radii=[5.0, 10.0],
        nsamples=[6, 3],
        mlps=[[6, 3], [6, 6]],  # 6 input channels => later +3 if use_xyz=True
        bn=True,
        use_xyz=True
    )

    # 2) Generate random input data
    B = 2  # batch size
    N = 9  # number of points
    C = 6  # number of channels
    xyz = torch.randn(B, N, 3, requires_grad=True)       # (B, N, 3)
    features = torch.randn(B, C, N, requires_grad=True)  # (B, C, N)

    # (Optional) move to GPU if desired:
    # test_module.cuda()
    # xyz = xyz.cuda()
    # features = features.cuda()

    # 3) Forward pass
    new_xyz, new_features = test_module(xyz, features)
    print(">>> Forward pass:")
    print("    xyz.shape:", xyz.shape, "features.shape:", features.shape)
    print("    new_xyz.shape:", new_xyz.shape if new_xyz is not None else None)
    print("    new_features.shape:", new_features.shape)

    # 4) Backward pass
    #    We'll create a random grad tensor that matches new_features' shape
    grad_out = torch.randn_like(new_features)
    new_features.backward(grad_out)

    print(">>> Backward pass:")
    print("    xyz.grad.shape:", xyz.grad.shape, "features.grad.shape:", features.grad.shape)
    # Print a small slice of the gradients to confirm they're not all zero / NaN
    print("    xyz.grad (slice):", xyz.grad[0, :2, :])
    print("    features.grad (slice):", features.grad[0, :2, :2])

    print("Test completed successfully!")

if __name__ == "__main__":
    test_pointnet_module_msg()
