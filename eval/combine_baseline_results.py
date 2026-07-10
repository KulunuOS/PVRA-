#!/usr/bin/env python3
"""Combine PVRA and Oracle CAD-ICP evaluation metric reports.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import os
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_PVRA_DIR = "outputs/files/evaluation/pvra"
DEFAULT_CAD_ICP_DIR = "outputs/files/evaluation/cad_icp_pca"
DEFAULT_OUTPUT_DIR = "outputs/files/evaluation/pvra_vs_cad_icp_pca"

OVERALL_COLUMNS = [
    "method",
    "samples",
    "target_auc",
    "assembly_auc",
    "step_sla_auc",
    "target_acc@0.10d",
    "assembly_acc@0.10d",
    "step_acc@0.10d",
    "target_acc@0.20d",
    "assembly_acc@0.20d",
    "step_acc@0.20d",
    "target_mssd_mean",
    "assembly_mssd_mean",
]

HEATMAP_COLUMNS = [
    "target_auc",
    "assembly_auc",
    "step_sla_auc",
    "target_acc@0.20d",
    "assembly_acc@0.20d",
    "step_acc@0.20d",
]

DISPLAY_NAMES = {
    "target_auc": "Target AUC",
    "assembly_auc": "Assembly AUC",
    "step_sla_auc": "Step SLA-AUC",
    "target_acc@0.10d": "Target Acc@0.10d",
    "assembly_acc@0.10d": "Assembly Acc@0.10d",
    "step_acc@0.10d": "Step Acc@0.10d",
    "target_acc@0.20d": "Target Acc@0.20d",
    "assembly_acc@0.20d": "Assembly Acc@0.20d",
    "step_acc@0.20d": "Step Acc@0.20d",
    "target_mssd_mean": "Target MSSD Mean (m)",
    "assembly_mssd_mean": "Assembly MSSD Mean (m)",
}

CURVE_COLUMNS = [
    ("target_accuracy", "Target Pose"),
    ("assembly_accuracy", "Assembly Pose"),
    ("step_accuracy", "Step SLA"),
]


def _read_summary(result_dir: str, filename: str, method: str) -> pd.DataFrame:
    path = os.path.join(result_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df.insert(0, "method", method)
    return df


def _read_curves(result_dir: str, method: str) -> pd.DataFrame:
    path = os.path.join(result_dir, "threshold_curves.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df.insert(0, "method", method)
    return df


def _select_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in summary: {missing}")
    return df.loc[:, list(columns)].copy()


def _format_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _markdown_table(df: pd.DataFrame, column_labels: dict[str, str] | None = None) -> str:
    labels = [column_labels.get(column, column) if column_labels else column for column in df.columns]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join(["---"] * len(labels)) + " |",
    ]
    for row in df.to_dict(orient="records"):
        lines.append("| " + " | ".join(_format_value(row[column]) for column in df.columns) + " |")
    return "\n".join(lines)


def _step_label(value: str) -> str:
    return str(value).replace("step_", "Step ")


def _write_heatmap(by_step: pd.DataFrame, output_dir: str) -> str:
    methods = list(dict.fromkeys(by_step["method"]))
    steps = sorted(by_step["group"].unique(), key=lambda value: int(str(value).split("_")[1]))
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.2), sharex=False, sharey=True)
    axes = axes.flatten()

    last_image = None
    for ax, column in zip(axes, HEATMAP_COLUMNS):
        values = np.full((len(methods), len(steps)), np.nan, dtype=np.float64)
        for row, method in enumerate(methods):
            for col, step in enumerate(steps):
                match = by_step[(by_step["method"] == method) & (by_step["group"] == step)]
                if not match.empty:
                    values[row, col] = float(match[column].iloc[0])

        masked = np.ma.masked_invalid(values)
        last_image = ax.imshow(masked, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_title(DISPLAY_NAMES[column], fontsize=10)
        ax.set_xticks(np.arange(len(steps)))
        ax.set_xticklabels([_step_label(step) for step in steps], rotation=0)
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels(methods)
        ax.tick_params(axis="both", labelsize=8)

        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                if np.isfinite(values[row, col]):
                    ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center", color="white", fontsize=8)

    fig.suptitle("PVRA vs Oracle CAD-ICP Pose Metrics by Step", fontsize=12)
    if last_image is not None:
        cbar_ax = fig.add_axes([0.9, 0.2, 0.015, 0.62])
        fig.colorbar(last_image, cax=cbar_ax, label="Score")
    fig.subplots_adjust(left=0.12, right=0.88, top=0.84, bottom=0.12, wspace=0.14, hspace=0.35)
    path = os.path.join(output_dir, "combined_per_step_heatmap.png")
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _write_threshold_curves(curves: pd.DataFrame, output_dir: str) -> str:
    overall = curves[curves["group"] == "all"].sort_values(by="threshold")
    methods = list(dict.fromkeys(overall["method"]))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
    for ax, (column, title) in zip(axes, CURVE_COLUMNS):
        for method in methods:
            method_curve = overall[overall["method"] == method].sort_values(by="threshold")
            ax.plot(method_curve["threshold"], method_curve[column], linewidth=2, label=method)
        ax.set_title(title)
        ax.set_xlabel("Normalized MSSD threshold")
        ax.grid(True, linewidth=0.4, alpha=0.5)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[-1].legend(loc="lower right", frameon=False)
    plt.tight_layout()
    path = os.path.join(output_dir, "combined_threshold_curves.png")
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return path


def combine_results(args: argparse.Namespace) -> dict[str, str]:
    os.makedirs(args.output_dir, exist_ok=True)

    pvra_overall_raw = _read_summary(args.pvra_dir, "summary_overall.csv", "PVRA")
    cad_overall_raw = _read_summary(args.cad_icp_dir, "summary_overall.csv", "Oracle CAD-ICP")
    pvra_by_step_raw = _read_summary(args.pvra_dir, "summary_by_step.csv", "PVRA")
    cad_by_step_raw = _read_summary(args.cad_icp_dir, "summary_by_step.csv", "Oracle CAD-ICP")
    curves = pd.concat(
        [
            _read_curves(args.pvra_dir, "PVRA"),
            _read_curves(args.cad_icp_dir, "Oracle CAD-ICP"),
        ],
        ignore_index=True,
    )

    overall = pd.concat(
        [
            _select_columns(pvra_overall_raw, OVERALL_COLUMNS),
            _select_columns(cad_overall_raw, OVERALL_COLUMNS),
        ],
        ignore_index=True,
    )
    by_step_columns = ["method", "group", *OVERALL_COLUMNS[1:]]
    by_step = pd.concat(
        [
            _select_columns(pvra_by_step_raw, by_step_columns),
            _select_columns(cad_by_step_raw, by_step_columns),
        ],
        ignore_index=True,
    )

    overall_path = os.path.join(args.output_dir, "combined_overall.csv")
    by_step_path = os.path.join(args.output_dir, "combined_by_step.csv")
    curves_path = os.path.join(args.output_dir, "combined_threshold_curves.csv")
    table_path = os.path.join(args.output_dir, "combined_results_table.md")
    heatmap_path = _write_heatmap(by_step, args.output_dir)
    threshold_plot_path = _write_threshold_curves(curves, args.output_dir)

    overall.to_csv(overall_path, index=False)
    by_step.to_csv(by_step_path, index=False)
    curves.to_csv(curves_path, index=False)

    pvra_ssa = float(pvra_overall_raw["ssa_mean"].iloc[0])
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("# PVRA vs Oracle CAD-ICP\n\n")
        f.write(
            "Oracle CAD-ICP uses oracle masks, so SSA is not reported for that baseline. "
            f"PVRA SSA mean is {pvra_ssa:.4f} and is kept separate from the pose comparison.\n\n"
        )
        f.write(
            "The heatmap and threshold curves intentionally exclude SSA and compare pose metrics only.\n\n"
        )
        f.write("## Overall\n\n")
        f.write(_markdown_table(overall, DISPLAY_NAMES))
        f.write("\n\n## By Step\n\n")
        display_by_step = by_step.copy()
        display_by_step["group"] = display_by_step["group"].map(_step_label)
        f.write(_markdown_table(display_by_step, DISPLAY_NAMES))
        f.write("\n")

    return {
        "combined_overall": overall_path,
        "combined_by_step": by_step_path,
        "combined_threshold_curves": curves_path,
        "combined_table": table_path,
        "combined_heatmap": heatmap_path,
        "combined_threshold_plot": threshold_plot_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pvra-dir", default=DEFAULT_PVRA_DIR)
    parser.add_argument("--cad-icp-dir", default=DEFAULT_CAD_ICP_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser


if __name__ == "__main__":
    for label, path in combine_results(build_parser().parse_args()).items():
        print(f"{label}={path}")
