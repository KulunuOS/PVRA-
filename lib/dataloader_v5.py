"""PVRA dataloader with selectable preprocessed point-sampling variants.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import os
import pickle as pkl
import sys

import numpy as np
import torch
from PIL import Image

from lib.dataloader_v4 import Dataset as DatasetV4
from lib.dataloader_v4 import dpt_format, rgb_format


def _install_numpy_pickle_aliases() -> None:
    """Allow NumPy 2.x pickles to load in older NumPy environments."""
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)


class Dataset(DatasetV4):
    """Load PVRA samples from the default or a named sampled tensor variant.

    The returned training tuple is intentionally identical to `dataloader_v4`:

    labels, cld_rgb_nrm, choose, rgb, asmb_kp_targ_ofst, kp_targ_ofst, RTs,
    base_obj_id

    `sample_variant=None` or `"default"` loads the historical
    `cld_rgb_nrms/` and `labels/` directories. Other variants load
    `cld_rgb_nrms_<variant>/` and `labels_<variant>/`.
    """

    def __init__(
        self,
        dataset,
        stage,
        viz=False,
        sample_variant: str | None = "mixture",
        xyz_scale: float = 0.001,
    ):
        super().__init__(dataset, stage, viz=viz)
        self.sample_variant = "default" if sample_variant in (None, "", "default") else str(sample_variant)
        self.xyz_scale = float(xyz_scale)
        suffix = "" if self.sample_variant == "default" else f"_{self.sample_variant}"
        self.cld_rgb_nrms_dir = os.path.join(self.base_dir, f"cld_rgb_nrms{suffix}")
        self.labels_dir = os.path.join(self.base_dir, f"labels{suffix}")

        if not os.path.isdir(self.cld_rgb_nrms_dir):
            raise FileNotFoundError(f"Missing sampled point directory: {self.cld_rgb_nrms_dir}")
        if not os.path.isdir(self.labels_dir):
            raise FileNotFoundError(f"Missing sampled label directory: {self.labels_dir}")

    def _load_precomputed_sample(self, im_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _install_numpy_pickle_aliases()
        with open(os.path.join(self.cld_rgb_nrms_dir, f"{im_id}.pkl"), "rb") as f:
            cld_rgb_nrms = np.asarray(pkl.load(f), dtype=np.float32).copy()
        cld_rgb_nrms[:, :3] *= self.xyz_scale
        label_data = np.load(os.path.join(self.labels_dir, f"{im_id}.npy"), allow_pickle=True)
        labels = np.asarray(label_data[0], dtype=np.int32)
        choose = np.asarray(label_data[1], dtype=np.uint32)
        return cld_rgb_nrms, labels, choose

    def load_sample_labels(self, im_id: int) -> np.ndarray:
        label_data = np.load(os.path.join(self.labels_dir, f"{im_id}.npy"), allow_pickle=True)
        return np.asarray(label_data[0], dtype=np.int32)

    def _compact_role_labels(self, labels: np.ndarray) -> np.ndarray:
        compact = np.zeros_like(labels, dtype=np.int32)
        compact[labels == self.target_obj_id] = 1
        compact[labels == self.base_obj_id] = 2
        return compact

    def get_item(self, im_id):
        try:
            self.get_cam_info(im_id)
            idx = str(im_id)

            with Image.open(os.path.join(self.rgb_dir, str(im_id) + rgb_format)) as ri:
                rgb = np.asarray(ri)[:, :, :3]
                rgb = np.transpose(rgb, (2, 0, 1))

            cld_rgb_nrms, labels, choose = self._load_precomputed_sample(im_id)
            labels_compact = self._compact_role_labels(labels)
            cld = cld_rgb_nrms[:, 0:3]

            (
                RTs,
                kp3ds,
                kp_targ_ofst,
                asmb_kp_targ_ofst,
                cls_ids,
                corners2d,
                assembled_pcd,
                as_corners2d,
                as_kp3ds,
            ) = self.get_obj_gts_and_kps(im_id, labels, cld)

            if self.viz:
                return (
                    torch.from_numpy(rgb.astype(np.float32)),
                    torch.from_numpy(cld.astype(np.float32)),
                    torch.from_numpy(cld_rgb_nrms.astype(np.float32)),
                    torch.LongTensor(choose.astype(np.int32)),
                    torch.from_numpy(kp_targ_ofst.astype(np.float32)),
                    torch.LongTensor(cls_ids.astype(np.int32)),
                    torch.from_numpy(RTs.astype(np.float32)),
                    torch.LongTensor(labels_compact.astype(np.int32)),
                    torch.from_numpy(kp3ds.astype(np.float32)),
                    torch.from_numpy(as_kp3ds.astype(np.float32)),
                    torch.from_numpy(corners2d.astype(np.float32)),
                    torch.from_numpy(as_corners2d.astype(np.float32)),
                    torch.from_numpy(asmb_kp_targ_ofst.astype(np.float32)),
                    torch.from_numpy(assembled_pcd.astype(np.float32)),
                )

            return (
                torch.LongTensor(labels_compact.astype(np.int32)),
                torch.from_numpy(cld_rgb_nrms.astype(np.float32)),
                torch.LongTensor(choose.astype(np.int32)),
                torch.from_numpy(rgb.astype(np.float32)),
                torch.from_numpy(asmb_kp_targ_ofst.astype(np.float32)),
                torch.from_numpy(kp_targ_ofst.astype(np.float32)),
                torch.from_numpy(RTs.astype(np.float32)),
                torch.tensor([self.base_obj_id]),
            )
        except Exception as exc:
            print(f"Error loading item {im_id} from variant {self.sample_variant}: {exc}")
            raise

    def __len__(self):
        return len([name for name in os.listdir(self.rgb_dir) if name.endswith(rgb_format)])
