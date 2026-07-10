"""PVRA evaluation metrics ported from the legacy PVRA workflow.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Literal

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
import torch

from bop_toolkit_lib import misc, pose_error


SlaMode = Literal["normalized_mssd", "threshold", "legacy_raw"]


def iou(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    pred = pred_mask.bool().flatten()
    gt = gt_mask.bool().flatten()
    union = torch.sum(pred | gt).float()
    if union.item() == 0:
        return float("nan")
    intersection = torch.sum(pred & gt).float()
    return (intersection / union).item()


def _model_info_for_object(models_info: dict, object_id: int) -> dict:
    for key in (str(object_id - 1), str(object_id)):
        if key in models_info:
            return models_info[key]
    raise KeyError(f"No models_info entry for object id {object_id}")


def _point_cloud_diameter(points: np.ndarray) -> float:
    """Return a conservative diameter in the same units as the evaluated points."""
    points = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


@dataclass
class MetricResult:
    step: int
    sample_index: int
    global_index: int
    ssa: float
    sla: float
    sr: float
    target_mssd: float
    assembly_mssd: float
    target_mssd_norm: float
    assembly_mssd_norm: float
    step_mssd_norm: float


class Metrics:
    """Calculate SSA, SLA, and SR for one PVRA prediction."""

    def __init__(
        self,
        pred_seg: torch.Tensor,
        pred_obj_pose: np.ndarray,
        pred_asmb_pose: np.ndarray,
        gt_seg: torch.Tensor,
        gt_obj_pose: np.ndarray,
        gt_asmb_pose: np.ndarray,
        step: int,
        sample_index: int,
        global_index: int,
        dataset,
        root_path: str,
        sla_mode: SlaMode = "normalized_mssd",
        ssa_threshold: float = 0.5,
        mssd_threshold: float = 0.1,
    ):
        self.pred_seg = pred_seg.reshape(-1)
        self.pred_obj_pose = np.asarray(pred_obj_pose, dtype=np.float64)
        self.pred_asmb_pose = np.asarray(pred_asmb_pose, dtype=np.float64)
        self.gt_seg = gt_seg.reshape(-1)
        self.gt_obj_pose = np.asarray(gt_obj_pose, dtype=np.float64)
        self.gt_asmb_pose = np.asarray(gt_asmb_pose, dtype=np.float64)
        self.step = int(step)
        self.sample_index = int(sample_index)
        self.global_index = int(global_index)
        self.dataset = dataset
        self.root_path = root_path
        self.sla_mode = sla_mode
        self.ssa_threshold = ssa_threshold
        self.mssd_threshold = mssd_threshold

        self.target_obj_id = dataset.get_target_obj_id(global_index)
        self.base_obj_id = dataset.get_base_obj_id(global_index)
        pcd_path = os.path.join(
            dataset.get_pcd_path(global_index),
            f"obj_{str(self.target_obj_id).zfill(6)}.ply",
        )
        self.target_obj_pts = np.asarray(o3d.io.read_point_cloud(pcd_path).points)
        models_info = dataset.get_models_info(global_index)
        self.target_model_info = _model_info_for_object(models_info, self.target_obj_id)
        self.target_diameter = _point_cloud_diameter(self.target_obj_pts)
        self.model_info_diameter = float(self.target_model_info["diameter"])
        self.syms = misc.get_symmetry_transformations(
            self.target_model_info,
            max(0.015, self.model_info_diameter),
        )

    def acc_ssa(self) -> float:
        target_iou = iou(self.pred_seg == 1, self.gt_seg == 1)
        base_iou = iou(self.pred_seg == 2, self.gt_seg == 2)
        return float(np.nanmean([target_iou, base_iou]))

    def mssd_errors(self) -> tuple[float, float]:
        target_error = pose_error.mssd(
            self.pred_obj_pose[:3, :3],
            self.pred_obj_pose[:3, 3].reshape(3, 1),
            self.gt_obj_pose[:3, :3],
            self.gt_obj_pose[:3, 3].reshape(3, 1),
            self.target_obj_pts,
            self.syms,
        )
        assembly_error = pose_error.mssd(
            self.pred_asmb_pose[:3, :3],
            self.pred_asmb_pose[:3, 3].reshape(3, 1),
            self.gt_asmb_pose[:3, :3],
            self.gt_asmb_pose[:3, 3].reshape(3, 1),
            self.target_obj_pts,
            self.syms,
        )
        return float(target_error), float(assembly_error)

    def acc_sla(self) -> tuple[float, float, float, float, float]:
        target_error, assembly_error = self.mssd_errors()
        target_norm = target_error / self.target_diameter
        assembly_norm = assembly_error / self.target_diameter
        mean_norm = 0.5 * (target_norm + assembly_norm)

        if self.sla_mode == "normalized_mssd":
            sla = 1.0 - float(np.clip(mean_norm, 0.0, 1.0))
        elif self.sla_mode == "threshold":
            target_ok = float(target_norm <= self.mssd_threshold)
            assembly_ok = float(assembly_norm <= self.mssd_threshold)
            sla = 0.5 * (target_ok + assembly_ok)
        elif self.sla_mode == "legacy_raw":
            # Historical PVRA behavior. Kept for comparison only.
            sla = 1.0 - 0.5 * (target_error + assembly_error)
        else:
            raise ValueError(f"Unsupported SLA mode: {self.sla_mode}")

        return float(sla), target_error, assembly_error, target_norm, assembly_norm

    def calculate(self) -> MetricResult:
        ssa = self.acc_ssa()
        sla, target_error, assembly_error, target_norm, assembly_norm = self.acc_sla()
        ssa_for_sr = ssa if ssa > self.ssa_threshold else 0.0
        sr = (2.0 / 3.0) * ssa_for_sr + (1.0 / 3.0) * sla
        return MetricResult(
            step=self.step,
            sample_index=self.sample_index,
            global_index=self.global_index,
            ssa=ssa,
            sla=sla,
            sr=sr,
            target_mssd=target_error,
            assembly_mssd=assembly_error,
            target_mssd_norm=target_norm,
            assembly_mssd_norm=assembly_norm,
            step_mssd_norm=0.5 * (target_norm + assembly_norm),
        )


class MetricRecorder:
    def __init__(self, output_dir: str, reset: bool = True):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.csv_path = os.path.join(output_dir, "step_metrics.csv")
        self.pkl_path = os.path.join(output_dir, "step_metrics.pkl")
        if reset:
            for path in (self.csv_path, self.pkl_path):
                if os.path.exists(path):
                    os.remove(path)

    def append(self, result: MetricResult) -> None:
        row = result.__dict__
        if os.path.exists(self.csv_path):
            df = pd.read_csv(self.csv_path)
        else:
            df = pd.DataFrame()
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df = df.sort_values(by=["step", "sample_index"]).reset_index(drop=True)
        df.to_csv(self.csv_path, index=False)
        df.to_pickle(self.pkl_path)

    def cumulative_sr(self) -> float:
        if not os.path.exists(self.csv_path):
            return float("nan")
        df = pd.read_csv(self.csv_path)
        return float(df["sr"].astype(float).mean())

    def _load_metrics(self) -> pd.DataFrame:
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(self.csv_path)
        return pd.read_csv(self.csv_path).sort_values(by=["step", "sample_index"]).reset_index(drop=True)

    @staticmethod
    def _accuracy_curve(errors: pd.Series, thresholds: np.ndarray) -> np.ndarray:
        values = errors.astype(float).to_numpy()
        values = values[np.isfinite(values)]
        if values.size == 0:
            return np.full_like(thresholds, np.nan, dtype=np.float64)
        return np.asarray([np.mean(values <= threshold) for threshold in thresholds], dtype=np.float64)

    @staticmethod
    def _normalized_auc(accuracy: np.ndarray, thresholds: np.ndarray) -> float:
        valid = np.isfinite(accuracy)
        if valid.sum() < 2:
            return float("nan")
        span = float(thresholds[valid][-1] - thresholds[valid][0])
        if span <= 0:
            return float("nan")
        return float(np.trapz(accuracy[valid], thresholds[valid]) / span)

    @staticmethod
    def _summary_row(
        df: pd.DataFrame,
        label: str,
        thresholds: np.ndarray,
        fixed_thresholds: Iterable[float],
    ) -> dict[str, float | int | str]:
        target_curve = MetricRecorder._accuracy_curve(df["target_mssd_norm"], thresholds)
        assembly_curve = MetricRecorder._accuracy_curve(df["assembly_mssd_norm"], thresholds)
        step_curve = MetricRecorder._accuracy_curve(df["step_mssd_norm"], thresholds)

        row: dict[str, float | int | str] = {
            "group": label,
            "samples": int(len(df)),
            "ssa_mean": float(df["ssa"].mean()),
            "ssa_std": float(df["ssa"].std(ddof=0)),
            "target_mssd_mean": float(df["target_mssd"].mean()),
            "assembly_mssd_mean": float(df["assembly_mssd"].mean()),
            "target_mssd_norm_mean": float(df["target_mssd_norm"].mean()),
            "assembly_mssd_norm_mean": float(df["assembly_mssd_norm"].mean()),
            "step_mssd_norm_mean": float(df["step_mssd_norm"].mean()),
            "target_auc": MetricRecorder._normalized_auc(target_curve, thresholds),
            "assembly_auc": MetricRecorder._normalized_auc(assembly_curve, thresholds),
            "step_sla_auc": MetricRecorder._normalized_auc(step_curve, thresholds),
        }
        row["sr_auc"] = (2.0 / 3.0) * float(row["ssa_mean"]) + (1.0 / 3.0) * float(row["step_sla_auc"])
        for threshold in fixed_thresholds:
            suffix = f"{threshold:.2f}d"
            row[f"target_acc@{suffix}"] = float((df["target_mssd_norm"] <= threshold).mean())
            row[f"assembly_acc@{suffix}"] = float((df["assembly_mssd_norm"] <= threshold).mean())
            row[f"step_acc@{suffix}"] = float((df["step_mssd_norm"] <= threshold).mean())
        return row

    @staticmethod
    def _format_markdown_table(df: pd.DataFrame) -> str:
        display = df.copy()
        for column in display.columns:
            if column == "group" or column == "samples":
                continue
            display[column] = display[column].map(lambda value: f"{value:.4f}" if pd.notna(value) else "nan")
        headers = [str(column) for column in display.columns]
        rows = [[str(value) for value in row] for row in display.to_numpy()]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        return "\n".join(lines)

    def write_auc_reports(
        self,
        tau_max: float = 0.5,
        tau_step: float = 0.01,
        fixed_thresholds: Iterable[float] = (0.05, 0.1, 0.2),
        report_title: str = "PVRA Revised Metric Results",
    ) -> dict[str, str]:
        df = self._load_metrics()
        thresholds = np.arange(0.0, tau_max + tau_step * 0.5, tau_step, dtype=np.float64)
        fixed_thresholds = tuple(float(value) for value in fixed_thresholds)

        overall = pd.DataFrame([self._summary_row(df, "all", thresholds, fixed_thresholds)])
        by_step = pd.DataFrame(
            [
                self._summary_row(group, f"step_{int(step)}", thresholds, fixed_thresholds)
                for step, group in df.groupby("step", sort=True)
            ]
        )

        curve_rows = []
        for label, group in [("all", df), *[(f"step_{int(step)}", group) for step, group in df.groupby("step", sort=True)]]:
            target_curve = self._accuracy_curve(group["target_mssd_norm"], thresholds)
            assembly_curve = self._accuracy_curve(group["assembly_mssd_norm"], thresholds)
            step_curve = self._accuracy_curve(group["step_mssd_norm"], thresholds)
            for threshold, target_acc, assembly_acc, step_acc in zip(
                thresholds,
                target_curve,
                assembly_curve,
                step_curve,
            ):
                curve_rows.append(
                    {
                        "group": label,
                        "threshold": float(threshold),
                        "target_accuracy": float(target_acc),
                        "assembly_accuracy": float(assembly_acc),
                        "step_accuracy": float(step_acc),
                    }
                )
        curves = pd.DataFrame(curve_rows)

        overall_path = os.path.join(self.output_dir, "summary_overall.csv")
        by_step_path = os.path.join(self.output_dir, "summary_by_step.csv")
        curves_path = os.path.join(self.output_dir, "threshold_curves.csv")
        table_path = os.path.join(self.output_dir, "pvra_results_table.md")

        overall.to_csv(overall_path, index=False)
        by_step.to_csv(by_step_path, index=False)
        curves.to_csv(curves_path, index=False)
        with open(table_path, "w", encoding="utf-8") as f:
            f.write(f"# {report_title}\n\n")
            f.write("## Overall\n\n")
            f.write(self._format_markdown_table(overall))
            f.write("\n\n## By Step\n\n")
            f.write(self._format_markdown_table(by_step))
            f.write("\n")

        threshold_plot_path = self.draw_threshold_curves(curves)
        heatmap_path = self.draw_per_step_heatmap(by_step)
        return {
            "summary_overall": overall_path,
            "summary_by_step": by_step_path,
            "threshold_curves": curves_path,
            "results_table": table_path,
            "threshold_plot": threshold_plot_path,
            "per_step_heatmap": heatmap_path,
        }

    def draw_threshold_curves(
        self,
        curves: pd.DataFrame | None = None,
        filename: str = "threshold_curves.png",
    ) -> str:
        if curves is None:
            curves_path = os.path.join(self.output_dir, "threshold_curves.csv")
            if not os.path.exists(curves_path):
                raise FileNotFoundError(curves_path)
            curves = pd.read_csv(curves_path)

        overall = curves[curves["group"] == "all"].sort_values(by="threshold")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True, sharey=True)
        plot_specs = [
            ("target_accuracy", "Target Pose"),
            ("assembly_accuracy", "Assembly Pose"),
            ("step_accuracy", "Step SLA"),
        ]
        for ax, (column, title) in zip(axes, plot_specs):
            ax.plot(overall["threshold"], overall[column], color="#1f77b4", linewidth=2)
            ax.set_title(title)
            ax.set_xlabel("Normalized MSSD threshold")
            ax.grid(True, linewidth=0.4, alpha=0.5)
        axes[0].set_ylabel("Accuracy")
        axes[0].set_ylim(0, 1.02)
        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=200)
        plt.close(fig)
        return path

    def draw_per_step_heatmap(
        self,
        by_step: pd.DataFrame | None = None,
        filename: str = "per_step_heatmap.png",
    ) -> str:
        if by_step is None:
            by_step_path = os.path.join(self.output_dir, "summary_by_step.csv")
            if not os.path.exists(by_step_path):
                raise FileNotFoundError(by_step_path)
            by_step = pd.read_csv(by_step_path)

        columns = ["ssa_mean", "target_auc", "assembly_auc", "step_sla_auc", "sr_auc"]
        values = by_step[columns].astype(float).to_numpy()
        labels = [str(value).replace("step_", "Step ") for value in by_step["group"]]

        fig, ax = plt.subplots(figsize=(7, max(2.5, 0.45 * len(labels) + 1.5)))
        image = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(np.arange(len(columns)))
        ax.set_xticklabels(["SSA", "Target AUC", "Assembly AUC", "SLA-AUC", "SR-AUC"], rotation=30, ha="right")
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center", color="white")
        fig.colorbar(image, ax=ax, label="Score")
        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=200)
        plt.close(fig)
        return path

    def draw_boxplot(self, filename: str = "metrics_boxplot.png") -> str:
        """Deprecated: retained for historical comparison with the old PVRA plot."""
        df = self._load_metrics()
        steps = sorted(df["step"].unique())
        metric_data = {
            "SSA": [df[df["step"] == step]["ssa"].values for step in steps],
            "SLA": [df[df["step"] == step]["sla"].values for step in steps],
            "SR": [df[df["step"] == step]["sr"].values for step in steps],
        }

        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.25
        positions = np.arange(1, len(steps) + 1)
        colors = ["#999999", "#666666", "#333333"]

        for offset, (label, color) in enumerate(zip(metric_data.keys(), colors)):
            ax.boxplot(
                metric_data[label],
                positions=positions + (offset - 1) * width,
                widths=0.1,
                patch_artist=True,
                boxprops=dict(facecolor=color, color="black", linewidth=0.8),
                medianprops=dict(color="black", linewidth=1),
                whiskerprops=dict(color="black", linewidth=0.8),
                capprops=dict(color="black", linewidth=0.8),
                flierprops=dict(marker="o", markersize=3, markerfacecolor=color, markeredgecolor="black"),
                labels=[f"Step {step}" for step in steps] if offset == 1 else [""] * len(steps),
            )

        ax.set_ylabel("Accuracy metrics")
        ax.set_xlabel("Assembly steps", labelpad=10)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(positions)
        ax.set_xticklabels([f"Step {step}" for step in steps])
        ax.legend(loc="upper right", frameon=False)
        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close(fig)
        return path
