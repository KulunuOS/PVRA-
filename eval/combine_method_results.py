#!/usr/bin/env python3
"""Combine metric report folders for multiple PVRA baselines.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OVERALL_COLUMNS = [
    "method",
    "samples",
    "target_auc",
    "assembly_auc",
    "step_sla_auc",
    "target_acc@0.05d",
    "assembly_acc@0.05d",
    "step_acc@0.05d",
    "target_acc@0.10d",
    "assembly_acc@0.10d",
    "step_acc@0.10d",
    "target_acc@0.15d",
    "assembly_acc@0.15d",
    "step_acc@0.15d",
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
    "step_acc@0.10d",
    "step_acc@0.15d",
    "step_acc@0.20d",
]

DISPLAY_NAMES = {
    "target_auc": "Target AUC",
    "assembly_auc": "Assembly AUC",
    "step_sla_auc": "Step SLA-AUC",
    "target_acc@0.05d": "Target Acc@0.05d",
    "assembly_acc@0.05d": "Assembly Acc@0.05d",
    "step_acc@0.05d": "Step Acc@0.05d",
    "target_acc@0.10d": "Target Acc@0.10d",
    "assembly_acc@0.10d": "Assembly Acc@0.10d",
    "step_acc@0.10d": "Step Acc@0.10d",
    "target_acc@0.15d": "Target Acc@0.15d",
    "assembly_acc@0.15d": "Assembly Acc@0.15d",
    "step_acc@0.15d": "Step Acc@0.15d",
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


def _parse_result(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use METHOD=RESULT_DIR")
    method, result_dir = value.split("=", 1)
    method = method.strip()
    result_dir = result_dir.strip()
    if not method or not result_dir:
        raise argparse.ArgumentTypeError("Use METHOD=RESULT_DIR")
    return method, result_dir


def _read_summary(result_dir: str, filename: str, method: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(result_dir, filename))
    df.insert(0, "method", method)
    return df


def _read_curves(result_dir: str, method: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(result_dir, "threshold_curves.csv"))
    df.insert(0, "method", method)
    return df


def _select(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    return df.loc[:, columns].copy()


def _format_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _markdown_table(df: pd.DataFrame) -> str:
    labels = [DISPLAY_NAMES.get(column, column) for column in df.columns]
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
    fig, axes = plt.subplots(2, 3, figsize=(12, max(5.2, 1.0 + 0.45 * len(methods))), sharey=True)
    axes = axes.flatten()
    last_image = None
    for ax, column in zip(axes, HEATMAP_COLUMNS):
        values = np.full((len(methods), len(steps)), np.nan)
        for row, method in enumerate(methods):
            for col, step in enumerate(steps):
                match = by_step[(by_step["method"] == method) & (by_step["group"] == step)]
                if not match.empty:
                    values[row, col] = float(match[column].iloc[0])
        last_image = ax.imshow(np.ma.masked_invalid(values), vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_title(DISPLAY_NAMES[column], fontsize=10)
        ax.set_xticks(np.arange(len(steps)))
        ax.set_xticklabels([_step_label(step) for step in steps])
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels(methods)
        ax.tick_params(axis="both", labelsize=8)
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                if np.isfinite(values[row, col]):
                    ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.suptitle("Pose Metrics by Assembly Step", fontsize=12)
    if last_image is not None:
        cbar_ax = fig.add_axes([0.9, 0.2, 0.015, 0.62])
        fig.colorbar(last_image, cax=cbar_ax, label="Score")
    fig.subplots_adjust(left=0.16, right=0.88, top=0.84, bottom=0.12, wspace=0.14, hspace=0.35)
    path = os.path.join(output_dir, "combined_per_step_heatmap.png")
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _write_threshold_curves(curves: pd.DataFrame, output_dir: str) -> str:
    overall = curves[curves["group"] == "all"].sort_values(by="threshold")
    methods = list(dict.fromkeys(overall["method"]))
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.8), sharex=True, sharey=True)
    for ax, (column, title) in zip(axes, CURVE_COLUMNS):
        for method in methods:
            method_curve = overall[overall["method"] == method].sort_values(by="threshold")
            ax.plot(method_curve["threshold"], method_curve[column], linewidth=2, label=method)
        ax.set_title(title)
        ax.set_xlabel("Normalized MSSD threshold")
        ax.grid(True, linewidth=0.4, alpha=0.5)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.02)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.82, 0.5),
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.06, right=0.78, top=0.86, bottom=0.16, wspace=0.12)
    path = os.path.join(output_dir, "combined_threshold_curves.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return path


def combine(args: argparse.Namespace) -> dict[str, str]:
    os.makedirs(args.output_dir, exist_ok=True)
    summaries = []
    by_steps = []
    curves = []
    ssa_notes = []
    for method, result_dir in args.result:
        overall_raw = _read_summary(result_dir, "summary_overall.csv", method)
        by_step_raw = _read_summary(result_dir, "summary_by_step.csv", method)
        summaries.append(_select(overall_raw, OVERALL_COLUMNS))
        by_steps.append(_select(by_step_raw, ["method", "group", *OVERALL_COLUMNS[1:]]))
        curves.append(_read_curves(result_dir, method))
        if "ssa_mean" in overall_raw.columns:
            ssa_notes.append(f"{method} SSA mean: {float(overall_raw['ssa_mean'].iloc[0]):.4f}")

    overall = pd.concat(summaries, ignore_index=True)
    by_step = pd.concat(by_steps, ignore_index=True)
    curve_df = pd.concat(curves, ignore_index=True)

    overall_path = os.path.join(args.output_dir, "combined_overall.csv")
    by_step_path = os.path.join(args.output_dir, "combined_by_step.csv")
    curves_path = os.path.join(args.output_dir, "combined_threshold_curves.csv")
    table_path = os.path.join(args.output_dir, "combined_results_table.md")
    heatmap_path = _write_heatmap(by_step, args.output_dir)
    curve_plot_path = _write_threshold_curves(curve_df, args.output_dir)

    overall.to_csv(overall_path, index=False)
    by_step.to_csv(by_step_path, index=False)
    curve_df.to_csv(curves_path, index=False)

    with open(table_path, "w", encoding="utf-8") as handle:
        handle.write("# Pose Baseline Comparison\n\n")
        if ssa_notes:
            handle.write("SSA notes: " + "; ".join(ssa_notes) + ".\n\n")
        handle.write("Pose heatmaps and threshold curves compare pose metrics only.\n\n")
        handle.write("## Overall\n\n")
        handle.write(_markdown_table(overall))
        handle.write("\n\n## By Step\n\n")
        display_by_step = by_step.copy()
        display_by_step["group"] = display_by_step["group"].map(_step_label)
        handle.write(_markdown_table(display_by_step))
        handle.write("\n")

    return {
        "combined_overall": overall_path,
        "combined_by_step": by_step_path,
        "combined_threshold_curves": curves_path,
        "combined_table": table_path,
        "combined_heatmap": heatmap_path,
        "combined_threshold_plot": curve_plot_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", action="append", type=_parse_result, required=True, help="METHOD=RESULT_DIR")
    parser.add_argument("--output-dir", required=True)
    return parser


if __name__ == "__main__":
    for label, path in combine(build_parser().parse_args()).items():
        print(f"{label}={path}")
