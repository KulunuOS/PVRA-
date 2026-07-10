"""Stage-aware dataset wrapper used by the PVRA evaluation scripts.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import json
import os
import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Type

import numpy as np
from torch.utils.data import ConcatDataset


def _get_sorted_stage_dirs(root_path: str) -> list[str]:
    """Return `stage_*` directories sorted by numeric stage id."""
    return sorted(
        [d for d in os.listdir(root_path) if re.fullmatch(r"stage_\d+", d)],
        key=lambda d: int(d.split("_")[1]),
    )


@dataclass(frozen=True)
class StageIndex:
    dataset_idx: int
    stage_name: str
    local_idx: int


def concat_with_get(
    root_path: str,
    dataset_cls: Type[Any],
    viz: bool = False,
    stage_names: list[str] | None = None,
    **dataset_kwargs: Any,
) -> "ConcatWithGet":
    stage_dirs = _get_sorted_stage_dirs(root_path)
    if stage_names is not None:
        requested = set(stage_names)
        stage_dirs = [stage_dir for stage_dir in stage_dirs if stage_dir in requested]
    datasets = [dataset_cls(root_path, stage, viz=viz, **dataset_kwargs) for stage in stage_dirs]
    return ConcatWithGet(datasets, stage_dirs)


class ConcatWithGet(ConcatDataset):
    """ConcatDataset with helpers for mapping global sample ids back to stages."""

    def __init__(self, datasets: list[Any], stage_dirs: list[str]):
        super().__init__(datasets)
        self.stage_dirs = stage_dirs

    def locate(self, idx: int) -> StageIndex:
        dataset_idx = bisect_right(self.cumulative_sizes, idx)
        local_idx = idx if dataset_idx == 0 else idx - self.cumulative_sizes[dataset_idx - 1]
        return StageIndex(dataset_idx, self.stage_dirs[dataset_idx], local_idx)

    def get_item(self, idx: int):
        loc = self.locate(idx)
        return self.datasets[loc.dataset_idx].get_item(loc.local_idx)

    def get_cam_info(self, idx: int):
        loc = self.locate(idx)
        return self.datasets[loc.dataset_idx].get_cam_info(loc.local_idx)

    def get_dataset(self, idx: int):
        return self.datasets[self.locate(idx).dataset_idx]

    def get_target_obj_id(self, idx: int) -> int:
        return self.get_dataset(idx).target_obj_id

    def get_base_obj_id(self, idx: int) -> int:
        return self.get_dataset(idx).base_obj_id

    def get_kps_path(self, idx: int) -> str:
        return self.get_dataset(idx).kps_path

    def get_corners_file(self, idx: int) -> str:
        return self.get_dataset(idx).corners_file

    def get_pcd_path(self, idx: int) -> str:
        return self.get_dataset(idx).pcld_path

    def get_base_path(self, idx: int) -> str:
        return self.get_dataset(idx).base_dir

    def get_models_info(self, idx: int) -> dict[str, Any]:
        ds = self.get_dataset(idx)
        if isinstance(ds.models_info, dict):
            return ds.models_info
        with open(os.path.join(ds.rt_dir, "models_info.json"), "r") as f:
            return json.load(f)

    def get_target_assembled_pose_cam(self, idx: int) -> np.ndarray:
        """Return target assembled pose from the next stage in camera frame."""
        loc = self.locate(idx)
        ds = self.datasets[loc.dataset_idx]
        scene_gt_path = os.path.join(ds.asmb_base_dir, "scene_gt.json")
        with open(scene_gt_path, "r") as f:
            for line_no, line in enumerate(f):
                if line_no == loc.local_idx:
                    scene = json.loads(line)[str(loc.local_idx)]
                    break
            else:
                raise IndexError(f"No sample {loc.local_idx} in {scene_gt_path}")

        target_obj_id = ds.target_obj_id
        instance = next(item for item in scene if item["obj_id"] == str(target_obj_id - 1))
        rotation = np.asarray(instance["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        translation = np.asarray(instance["cam_t_m2c"], dtype=np.float64).reshape(3, 1) * 0.001
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation[:, 0]
        return pose
