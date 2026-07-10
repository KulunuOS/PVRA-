#!/usr/bin/env python3
"""Interactively visualize PVRA ground-truth annotations and sampled points.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from lib.dataloader_v5 import Dataset
from lib.viz_utils import project_p3d


ROLE_COLORS = {
    0: (0.55, 0.55, 0.55),
    1: (1.00, 0.15, 0.10),
    2: (0.10, 0.45, 1.00),
}

OBJECT_COLORS = {
    1: "tab:red",
    2: "tab:blue",
    3: "tab:green",
    4: "tab:purple",
    5: "tab:orange",
}

BOX_EDGES = [
    (0, 1),
    (0, 2),
    (2, 3),
    (3, 1),
    (4, 5),
    (5, 7),
    (6, 2),
    (3, 7),
    (4, 0),
    (4, 6),
    (6, 7),
    (1, 5),
]


def _image_ids(dataset: Dataset) -> list[int]:
    return sorted(int(path.stem) for path in Path(dataset.rgb_dir).glob("*.png"))


def _project(points: np.ndarray, k: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    return project_p3d(points, 1.0, k)


def _in_frame(points: np.ndarray, width: int, height: int) -> np.ndarray:
    if points.size == 0:
        return points
    mask = (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    return points[mask]


def _draw_box(ax, corners_2d: np.ndarray, color: str, label: str | None = None) -> None:
    for edge_idx, (start, end) in enumerate(BOX_EDGES):
        ax.plot(
            [corners_2d[start, 0], corners_2d[end, 0]],
            [corners_2d[start, 1], corners_2d[end, 1]],
            color=color,
            linewidth=1.5,
            label=label if edge_idx == 0 else None,
        )


class AnnotationBrowser:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root = Path(args.dataset_root)
        self.flag_path = Path(args.flag_file)
        self.flag_data = self._load_flags()
        self.stages = list(args.stages)
        self.stage_index = self.stages.index(args.start_stage)
        self.datasets: dict[int, Dataset] = {}
        self.ids: dict[int, list[int]] = {}
        self._dataset(args.start_stage)
        self.image_index = self.ids[args.start_stage].index(args.start_image)
        self.fig, self.ax = plt.subplots(figsize=(13, 8))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def _load_flags(self) -> dict:
        if self.flag_path.exists():
            with self.flag_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        else:
            data = {}
        data.setdefault("dataset_root", self.args.dataset_root)
        data.setdefault("sample_variant", self.args.sample_variant)
        data.setdefault("flags", [])
        return data

    def _flag_key(self, stage: int | None = None, image_id: int | None = None) -> tuple[int, int]:
        return stage or self.stage, image_id or self.image_id

    def _flag_index(self, stage: int | None = None, image_id: int | None = None) -> int | None:
        stage, image_id = self._flag_key(stage, image_id)
        for idx, flag in enumerate(self.flag_data["flags"]):
            if int(flag["stage"]) == stage and int(flag["image_id"]) == image_id:
                return idx
        return None

    def _current_flag(self) -> dict | None:
        idx = self._flag_index()
        if idx is None:
            return None
        return self.flag_data["flags"][idx]

    def _save_flags(self) -> None:
        self.flag_path.parent.mkdir(parents=True, exist_ok=True)
        self.flag_data["flags"] = sorted(
            self.flag_data["flags"],
            key=lambda flag: (int(flag["stage"]), int(flag["image_id"])),
        )
        with self.flag_path.open("w", encoding="utf-8") as handle:
            json.dump(self.flag_data, handle, indent=2)
            handle.write("\n")

    def toggle_flag(self) -> None:
        idx = self._flag_index()
        if idx is None:
            reason = self.args.flag_reason or "visual_gt_offset"
            self.flag_data["flags"].append(
                {
                    "stage": self.stage,
                    "image_id": self.image_id,
                    "reason": reason,
                }
            )
            action = "flagged"
        else:
            self.flag_data["flags"].pop(idx)
            action = "unflagged"
        self._save_flags()
        print(f"{action}=stage_{self.stage}/image_{self.image_id} flag_file={self.flag_path}")
        self.draw()

    def _dataset(self, stage: int) -> Dataset:
        if stage not in self.datasets:
            dataset = Dataset(str(self.root), f"stage_{stage}", viz=True, sample_variant=self.args.sample_variant)
            self.datasets[stage] = dataset
            self.ids[stage] = _image_ids(dataset)
        return self.datasets[stage]

    @property
    def stage(self) -> int:
        return self.stages[self.stage_index]

    @property
    def image_id(self) -> int:
        return self.ids[self.stage][self.image_index]

    def step(self, delta: int) -> None:
        self.image_index += delta
        while self.image_index >= len(self.ids[self.stage]) and self.stage_index < len(self.stages) - 1:
            self.stage_index += 1
            self._dataset(self.stage)
            self.image_index = 0
        while self.image_index < 0 and self.stage_index > 0:
            self.stage_index -= 1
            self._dataset(self.stage)
            self.image_index = len(self.ids[self.stage]) - 1
        self.image_index = max(0, min(self.image_index, len(self.ids[self.stage]) - 1))
        self.draw()

    def on_key(self, event) -> None:
        if event.key == "right":
            self.step(1)
        elif event.key == "left":
            self.step(-1)
        elif event.key in {"q", "escape"}:
            plt.close("all")
            os._exit(0)
        elif event.key == "b":
            self.toggle_flag()
        elif event.key == "s":
            self.save_current()

    def draw(self) -> None:
        dataset = self._dataset(self.stage)
        image_id = self.image_id
        (
            rgb,
            _cld,
            cld_rgb_nrm,
            choose,
            _kp_targ_ofst,
            cls_ids,
            _rts,
            labels,
            kp3ds,
            as_kp3ds,
            corners,
            as_corners,
            _asmb_kp_targ_ofst,
            _assembled_pcd,
        ) = dataset.get_item(image_id)
        cam_k, dpt_k, _cam_scale, _dpt_opt_world_t, _cam_world_t, _dpt_cam_t = dataset.get_cam_info(image_id)

        rgb_image = rgb.numpy().transpose(1, 2, 0).astype(np.uint8)
        if self.args.view == "rgb":
            image = rgb_image
            projection_k = cam_k
            point_cloud = cld_rgb_nrm.numpy()[:, :3]
            kp_points = kp3ds.numpy()
            corner_points = corners.numpy()
            as_kp_points = as_kp3ds.numpy()
            as_corner_points = as_corners.numpy()
            title_view = "RGB camera view"
        else:
            depth_path = Path(dataset.dpt_dir) / f"{image_id}.png"
            if depth_path.exists():
                depth = np.asarray(Image.open(depth_path)).astype(np.float32)
            else:
                source_depth = self.root / f"stage_{self.stage}" / "depth" / f"{image_id}.png"
                depth = np.asarray(Image.open(source_depth)).astype(np.float32)
            if depth.max() > 0:
                image = np.repeat(((depth / depth.max()) * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
            else:
                image = np.zeros_like(rgb_image)
            projection_k = dpt_k
            point_cloud = cld_rgb_nrm.numpy()[:, :3]
            kp_points = kp3ds.numpy()
            corner_points = corners.numpy()
            as_kp_points = as_kp3ds.numpy()
            as_corner_points = as_corners.numpy()
            title_view = "depth optical view"

        height, width = image.shape[:2]
        labels_np = labels.numpy().reshape(-1)
        all_projected = _project(point_cloud, projection_k)
        in_frame = (
            (all_projected[:, 0] >= 0)
            & (all_projected[:, 0] < width)
            & (all_projected[:, 1] >= 0)
            & (all_projected[:, 1] < height)
        )
        projected_points = all_projected[in_frame]
        projected_labels = labels_np[in_frame]

        self.ax.clear()
        self.ax.imshow(image)
        flag = self._current_flag()
        flag_text = f" FLAGGED {flag['reason']}" if flag else ""
        self.ax.set_title(
            f"stage_{self.stage} image {image_id} variant={self.args.sample_variant} {title_view} "
            f"{flag_text} (right/left to browse, b to flag bad frame, s to save, q to quit)"
        )
        self.ax.set_axis_off()

        for role, color in ROLE_COLORS.items():
            mask = projected_labels == role
            if np.any(mask):
                self.ax.scatter(
                    projected_points[mask, 0],
                    projected_points[mask, 1],
                    s=self.args.point_size,
                    c=[color],
                    alpha=0.55,
                    label=f"role {role}",
                )

        cls_np = cls_ids.numpy().reshape(-1)
        for cls_id in cls_np[cls_np > 0].astype(int):
            color = OBJECT_COLORS.get(cls_id, "white")
            kp_2d = _in_frame(_project(kp_points[cls_id - 1], projection_k), width, height)
            if kp_2d.size:
                self.ax.scatter(kp_2d[:, 0], kp_2d[:, 1], marker="x", s=50, c=color, label=f"obj {cls_id} kps")
            corners_2d = _project(corner_points[cls_id - 1], projection_k)
            _draw_box(self.ax, corners_2d, color, label=f"obj {cls_id} bbox")

        as_kp_2d = _in_frame(_project(as_kp_points, projection_k), width, height)
        if as_kp_2d.size:
            self.ax.scatter(as_kp_2d[:, 0], as_kp_2d[:, 1], marker="*", s=80, c="cyan", label="assembled target kps")
        as_corners_2d = _project(as_corner_points, projection_k)
        _draw_box(self.ax, as_corners_2d, "cyan", label="assembled target bbox")

        handles, labels_text = self.ax.get_legend_handles_labels()
        unique = dict(zip(labels_text, handles))
        self.ax.legend(unique.values(), unique.keys(), loc="upper right", fontsize=8)
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.fig.canvas.draw_idle()

    def save_current(self) -> Path:
        out_dir = Path(self.args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"stage_{self.stage}_image_{self.image_id}_{self.args.sample_variant}_{self.args.view}.png"
        self.fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"saved={path}")
        return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="datasets/Nema17_reducer_dataset")
    parser.add_argument("--sample-variant", default="default")
    parser.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--start-stage", type=int, default=1)
    parser.add_argument("--start-image", type=int, default=1)
    parser.add_argument("--point-size", type=float, default=1.5)
    parser.add_argument("--view", choices=["rgb", "depth"], default="rgb")
    parser.add_argument("--output-dir", default="outputs/preprocessing_visual_checks")
    parser.add_argument("--flag-file", default="outputs/preprocessing_visual_checks/flagged_frames.json")
    parser.add_argument("--flag-reason", default="visual_gt_offset")
    parser.add_argument("--save-once", action="store_true", help="Render and save one frame without opening the browser")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    browser = AnnotationBrowser(args)
    browser.draw()
    if args.save_once:
        browser.save_current()
        return
    plt.show()


if __name__ == "__main__":
    main()
