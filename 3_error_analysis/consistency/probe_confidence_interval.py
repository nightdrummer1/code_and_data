"""
Repeated shared-probe experiments and confidence intervals.

This driver runs both probe_relationship_analysis.py pipelines for multiple
random seeds, collects one dataset-level mean per seed and metric, and computes
paired bootstrap confidence intervals for the difference:

    difference = Deffrennes - Our dataset

The unit of repetition is one complete probe sampling + model retraining run.
Results are resumable: a completed seed directory is skipped automatically.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
import numpy as np
import pandas as pd
from scipy import stats
from matplotlib.ticker import MultipleLocator


HERE = Path(__file__).resolve().parent
PIPELINES = {
    "our": HERE / "baseline DNN" / "probe_relationship_analysis.py",
    "deffrennes": (
        HERE / "baseline for deffrennes" / "probe_relationship_analysis.py"
    ),
}
MATRIX_FILES = {
    "linear_cka": "linear_cka_matrix.csv",
    "distance_spearman": "distance_spearman_matrix.csv",
    "knn_overlap": "knn_overlap_matrix.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repeat both probe experiments and estimate 95% CIs."
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=30,
        help="Number of complete repeated experiments (30 recommended for paper).",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=0,
        help="First seed; seeds are start_seed ... start_seed+n_seeds-1.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--probe-per-system", type=int, default=100)
    parser.add_argument(
        "--stratify-col",
        default="n_phases",
        help="Column used for within-system stratified probe extraction.",
    )
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10000,
        help="Number of bootstrap resamples used for the percentile CI.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "probe_confidence_interval",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Do not train; analyze already completed seed directories only.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun and overwrite completed seed results.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the PNG from existing paired/summary CSV files.",
    )
    return parser.parse_args()


def expected_files(directory: Path) -> list[Path]:
    return [directory / filename for filename in MATRIX_FILES.values()] + [
        directory / "run_metadata.json"
    ]


def is_complete(directory: Path) -> bool:
    return all(path.exists() and path.stat().st_size > 0 for path in expected_files(directory))


def matches_requested_config(
    directory: Path, seed: int, args: argparse.Namespace
) -> bool:
    if not is_complete(directory):
        return False
    try:
        with (directory / "run_metadata.json").open("r", encoding="utf-8") as file:
            metadata = json.load(file)
    except (OSError, json.JSONDecodeError):
        return False
    expected = {
        "seed": seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "probe_per_system": args.probe_per_system,
        "stratify_col": args.stratify_col,
        "knn_k": args.knn_k,
    }
    return all(metadata.get(key) == value for key, value in expected.items())


def run_pipeline(
    script: Path,
    output: Path,
    seed: int,
    args: argparse.Namespace,
) -> None:
    command = [
        sys.executable,
        str(script),
        "--output",
        str(output),
        "--seed",
        str(seed),
        "--epochs",
        str(args.epochs),
        "--probe-per-system",
        str(args.probe_per_system),
        "--stratify-col",
        args.stratify_col,
        "--knn-k",
        str(args.knn_k),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--device",
        args.device,
    ]
    print(f"\n[RUN] seed={seed} -> {output}", flush=True)
    subprocess.run(command, check=True, cwd=script.parent)


def off_diagonal_mean(path: Path) -> float:
    matrix = pd.read_csv(path, index_col=0).astype(float)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Not a square matrix: {path}")
    if list(matrix.index) != list(matrix.columns):
        raise ValueError(f"Rows and columns differ: {path}")
    values = matrix.to_numpy()[np.triu_indices(len(matrix), k=1)]
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite matrix value: {path}")
    return float(values.mean())


def collect_run(dataset: str, seed: int, directory: Path) -> dict:
    with (directory / "run_metadata.json").open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    summaries = metadata.get("training_summary", {})
    overlap_values = [item.get("train_probe_overlap") for item in summaries.values()]
    if not overlap_values or any(value != 0 for value in overlap_values):
        raise RuntimeError(f"Probe leakage check failed: {directory}")

    record = {"dataset": dataset, "seed": seed}
    for metric, filename in MATRIX_FILES.items():
        record[metric] = off_diagonal_mean(directory / filename)
    return record


def percentile_bootstrap_ci(
    differences: np.ndarray,
    n_resamples: int,
    seed: int = 20260804,
) -> tuple[float, float]:
    """95% percentile bootstrap CI for the mean paired difference."""
    rng = np.random.default_rng(seed)
    n = len(differences)
    indices = rng.integers(0, n, size=(n_resamples, n))
    bootstrap_means = differences[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return float(low), float(high)


def t_interval(differences: np.ndarray) -> tuple[float, float]:
    """Classical paired t confidence interval, reported as a sensitivity check."""
    n = len(differences)
    mean = float(differences.mean())
    if n < 2:
        return np.nan, np.nan
    standard_error = float(stats.sem(differences))
    critical = float(stats.t.ppf(0.975, df=n - 1))
    return mean - critical * standard_error, mean + critical * standard_error


def interpret_difference(metric: str, mean: float, low: float, high: float) -> str:
    if low > 0:
        direction = "Deffrennes稳定高于我们的数据"
    elif high < 0:
        direction = "我们的数据稳定高于Deffrennes"
    else:
        direction = "区间跨过0，当前重复次数下不能确认稳定方向"
    meaning = {
        "linear_cka": "全局表示结构相似性",
        "distance_spearman": "探针对距离排序一致性",
        "knn_overlap": "局部邻域一致性",
    }[metric]
    return f"{meaning}：{direction}（平均差={mean:.6f}）。"


def build_report(
    paired: pd.DataFrame,
    summary: pd.DataFrame,
    args: argparse.Namespace,
) -> str:
    lines = [
        "共同探针重复实验与95%置信区间",
        "=" * 72,
        "",
        "一、实验单位",
        "每个seed代表一次完整、相互独立的计算流程：重新抽取探针、将探针从训练集剔除、",
        "重新训练全部体系模型，然后计算45个体系对的平均CKA、Distance Spearman和kNN overlap。",
        "置信区间使用的是这些完整重复实验，而不是把45个共享体系的矩阵元素误当成独立样本。",
        "",
        f"完整重复次数: {len(paired)}",
        f"seed范围: {paired['seed'].min()} - {paired['seed'].max()}",
        f"每体系探针数: {args.probe_per_system}",
        f"训练epoch: {args.epochs}",
        f"bootstrap重抽样次数: {args.bootstrap_samples}",
        "",
        "二、差值定义",
        "所有差值均定义为：Deffrennes - 我们的数据。",
        "因此差值大于0表示Deffrennes的该指标更高，差值小于0表示我们的数据更高。",
        "三个指标本身都是越高表示两个体系模型形成的关系越相似。",
        "",
        "三、结果",
    ]
    if len(paired) < 10:
        lines.extend(
            [
                "",
                "警告：完整重复次数少于10次，当前置信区间仅适合流程检查，",
                "不应作为论文中的稳定性或显著性证据。建议至少20次，最好30次。",
            ]
        )

    for _, row in summary.iterrows():
        lines.extend(
            [
                "",
                f"[{row['metric']}]",
                f"我们的数据均值: {row['our_mean']:.6f}",
                f"Deffrennes均值: {row['deffrennes_mean']:.6f}",
                f"平均配对差值: {row['mean_difference']:.6f}",
                f"Bootstrap 95% CI: [{row['bootstrap_ci_low']:.6f}, {row['bootstrap_ci_high']:.6f}]",
                f"配对t区间（敏感性检查）: [{row['t_ci_low']:.6f}, {row['t_ci_high']:.6f}]",
                interpret_difference(
                    row["metric"],
                    row["mean_difference"],
                    row["bootstrap_ci_low"],
                    row["bootstrap_ci_high"],
                ),
            ]
        )

    lines.extend(
        [
            "",
            "四、怎么理解95%置信区间",
            "Bootstrap会从现有的完整实验差值中进行有放回抽样，每次仍抽取相同数量的seed，",
            "计算一次平均差；重复很多次后，取这些平均差的2.5%和97.5%分位数作为95%区间。",
            "",
            "若区间全部大于0：结果支持Deffrennes指标稳定更高。",
            "若区间全部小于0：结果支持我们的数据指标稳定更高。",
            "若区间跨过0：差异方向还不稳定，不能写成统计上明确更高或更低。",
            "",
            "置信区间不是‘真实值有95%概率在此处’。更准确的直观理解是：如果反复进行同样的",
            "抽样和训练流程，这种构造区间的方法会在长期约95%的情况下覆盖真实平均差异。",
            "",
            "五、写作建议",
            "仅当区间不跨0时，才建议使用‘稳定高于/低于’。本脚本没有校正体系选择本身的",
            "不确定性；结论严格适用于当前选定的10个体系、模型结构和探针生成方案。",
            "",
        ]
    )
    return "\n".join(lines)


def plot_confidence_intervals(
    paired: pd.DataFrame,
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot paired seed results and bootstrap confidence intervals."""
    metric_labels = {
        "linear_cka": "Linear CKA",
        "distance_spearman": "Distance Spearman correlation",
        "knn_overlap": "kNN overlap",
    }
    colors = {"our": "#4472C4", "deffrennes": "#ED7D31"}
    fs = {"tick": 18, "label": 18, "delta_annot": 14,
          "legend": 14, "mean": 16, "suptitle": 22}
    # The canvas keeps its original 15 x 9 in size; the larger type is fitted
    # inside it by the constrained layout instead of growing the figure.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.12, wspace=0.04, hspace=0.02)

    for column, metric in enumerate(MATRIX_FILES):
        row = summary.loc[summary["metric"] == metric]
        if len(row) != 1:
            raise ValueError(f"Expected one summary row for {metric}, found {len(row)}")
        stats_row = row.iloc[0]
        our_values = paired[f"our_{metric}"].to_numpy(float)
        deff_values = paired[f"deffrennes_{metric}"].to_numpy(float)
        differences = paired[f"difference_{metric}"].to_numpy(float)

        # Top row: matched values for the same seed. Lines emphasize that every
        # point pair comes from the same complete sampling/retraining replicate.
        ax = axes[0, column]
        for our_value, deff_value in zip(our_values, deff_values):
            ax.plot(
                [0, 1],
                [our_value, deff_value],
                color="#888888",
                alpha=0.55,
                linewidth=0.9,
                zorder=1,
            )
        ax.scatter(
            np.zeros(len(our_values)),
            our_values,
            color=colors["our"],
            edgecolor="white",
            linewidth=0.5,
            s=42,
            label="This work",
            zorder=3,
        )
        ax.scatter(
            np.ones(len(deff_values)),
            deff_values,
            color=colors["deffrennes"],
            edgecolor="white",
            linewidth=0.5,
            s=42,
            label="Reference work",  # Modified to "Reference work"
            zorder=3,
        )
        ax.scatter(
            [0, 1],
            [our_values.mean(), deff_values.mean()],
            marker="D",
            color="black",
            s=52,
            label="Mean",
            zorder=4,
        )
        # Value of each mean, printed just outside its point column.
        for x_value, mean_value, align in (
            (-0.10, our_values.mean(), "right"),
            (1.10, deff_values.mean(), "left"),
        ):
            ax.text(
                x_value,
                mean_value,
                f"{mean_value:.3f}",
                ha=align,
                va="center",
                fontsize=fs["mean"],
                color="black",
                zorder=5,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white",
                      "ec": "none", "alpha": 0.85},
            )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["This work", "Reference work"])  # Modified to "Reference work"
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylabel(metric_labels[metric], fontsize=fs["label"],
                      fontweight="bold")
        ax.tick_params(axis="both", which="major", labelsize=fs["tick"])
        ax.grid(False)  # no background grid
        if metric != "distance_spearman":
            ax.set_ylim(bottom=0)

        # Bottom row: distribution of the thirty paired differences, drawn as a
        # violin, with the bootstrap 95% CI for their mean as a thick error bar.
        ax = axes[1, column]
        parts = ax.violinplot([differences], positions=[0], widths=0.55,
                              showmeans=False, showextrema=False,
                              showmedians=False, bw_method=0.5)
        for body in parts["bodies"]:
            body.set_facecolor("#D9D9D9")
            body.set_edgecolor("#555555")
            body.set_linewidth(0.8)
            body.set_alpha(0.9)
        mean_difference = float(stats_row["mean_difference"])
        ci_low = float(stats_row["bootstrap_ci_low"])
        ci_high = float(stats_row["bootstrap_ci_high"])
        ax.errorbar(
            0,
            mean_difference,
            yerr=np.array(
                [[mean_difference - ci_low], [ci_high - mean_difference]]
            ),
            fmt="D",
            color="#9C0006",
            ecolor="#9C0006",
            elinewidth=3.0,
            capsize=8,
            capthick=2.0,
            markersize=7,
            label="Mean and bootstrap 95% CI",
            zorder=4,
        )
        ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_xlim(-0.65, 0.65)
        ax.set_xticks([])
        ax.set_ylabel(f"\u0394 {metric_labels[metric]}",
                      fontsize=fs["label"],
                      fontweight="bold")  # Modified to "Reference work"
        ax.text(0.03, 0.96,
                f"\u0394 = {mean_difference:+.4f}\n"
                f"95% CI [{ci_low:+.4f}, {ci_high:+.4f}]",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=fs["delta_annot"], fontweight="bold",
                color="#222222", zorder=6)
        ax.grid(False)  # no background grid
        ax.tick_params(axis="both", which="major", labelsize=fs["tick"])

    # One y-axis range per row: all three panels in a row cover the same data
    # range, and the difference row is centred on zero.
    top_limits = [ax.get_ylim() for ax in axes[0]]
    top_lo = 0.1
    top_hi = max(limit[1] for limit in top_limits) * 1.02
    for ax in axes[0]:
        ax.set_ylim(top_lo, top_hi)

    all_differences = np.concatenate(
        [paired[f"difference_{metric}"].to_numpy(float) for metric in MATRIX_FILES]
    )
    # Fixed limits and tick spacing for the difference row (all panels share them).
    for ax in axes[1]:
        ax.set_ylim(-0.12, 0.12)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))

    # Every panel keeps its own legend in the lower-right corner; the difference
    # row only needs the mean/CI entry.
    for axis in axes.ravel():
        legend = axis.legend(loc="lower right", fontsize=fs["legend"],
                             framealpha=1.0, edgecolor="black",
                             facecolor="white", fancybox=False)
        legend.get_frame().set_linewidth(1.8)
        legend.get_frame().set_alpha(1.0)
        for text in legend.get_texts():
            text.set_fontweight("bold")
    fig.suptitle(
        "Shared-probe repeated experiments and bootstrap confidence intervals",
        fontsize=fs["suptitle"],
    )
    # Keep the original canvas: no bbox_inches="tight", the saved image keeps
    # exactly the figsize aspect and pixel count.
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        paired_path = args.output / "paired_seed_differences.csv"
        summary_path = args.output / "confidence_interval_summary.csv"
        if not paired_path.exists() or not summary_path.exists():
            raise FileNotFoundError(
                "--plot-only requires paired_seed_differences.csv and "
                "confidence_interval_summary.csv in the output directory."
            )
        paired = pd.read_csv(paired_path)
        summary = pd.read_csv(summary_path)
        png_path = args.output / "probe_confidence_intervals.png"
        plot_confidence_intervals(paired, summary, png_path)
        print(f"PNG redrawn from existing results: {png_path.resolve()}")
        return

    if args.n_seeds < 2:
        raise ValueError("At least 2 seeds are required; 10 is exploratory, 30 recommended.")
    if args.bootstrap_samples < 1000:
        raise ValueError("Use at least 1000 bootstrap resamples.")
    for name, script in PIPELINES.items():
        if not script.exists():
            raise FileNotFoundError(f"Missing {name} pipeline: {script}")

    seeds = list(range(args.start_seed, args.start_seed + args.n_seeds))
    records = []

    for seed in seeds:
        for dataset, script in PIPELINES.items():
            run_dir = args.output / "runs" / dataset / f"seed_{seed:04d}"
            if not args.analyze_only:
                if args.force or not matches_requested_config(run_dir, seed, args):
                    run_dir.mkdir(parents=True, exist_ok=True)
                    run_pipeline(script, run_dir, seed, args)
                else:
                    print(f"[SKIP] completed: {run_dir}")
            if is_complete(run_dir):
                records.append(collect_run(dataset, seed, run_dir))
            else:
                print(f"[MISSING] incomplete seed result: {run_dir}")

    long_df = pd.DataFrame(records)
    if long_df.empty:
        raise RuntimeError("No completed runs were found.")
    long_df.to_csv(args.output / "per_seed_dataset_means.csv", index=False)

    required_datasets = set(PIPELINES)
    usable_seeds = []
    for seed, group in long_df.groupby("seed"):
        if set(group["dataset"]) == required_datasets:
            usable_seeds.append(seed)
    if len(usable_seeds) < 2:
        raise RuntimeError("At least two seeds completed for both datasets are required.")

    long_df = long_df[long_df["seed"].isin(usable_seeds)]
    paired_parts = []
    for metric in MATRIX_FILES:
        wide = long_df.pivot(index="seed", columns="dataset", values=metric)
        part = pd.DataFrame(
            {
                "seed": wide.index,
                f"our_{metric}": wide["our"],
                f"deffrennes_{metric}": wide["deffrennes"],
                f"difference_{metric}": wide["deffrennes"] - wide["our"],
            }
        ).reset_index(drop=True)
        paired_parts.append(part.set_index("seed"))
    paired = pd.concat(paired_parts, axis=1).reset_index()
    paired.to_csv(args.output / "paired_seed_differences.csv", index=False)

    summary_records = []
    for metric in MATRIX_FILES:
        differences = paired[f"difference_{metric}"].to_numpy(float)
        bootstrap_low, bootstrap_high = percentile_bootstrap_ci(
            differences, args.bootstrap_samples
        )
        t_low, t_high = t_interval(differences)
        summary_records.append(
            {
                "metric": metric,
                "n_complete_seeds": len(differences),
                "our_mean": paired[f"our_{metric}"].mean(),
                "deffrennes_mean": paired[f"deffrennes_{metric}"].mean(),
                "mean_difference": differences.mean(),
                "difference_std": differences.std(ddof=1),
                "bootstrap_ci_low": bootstrap_low,
                "bootstrap_ci_high": bootstrap_high,
                "t_ci_low": t_low,
                "t_ci_high": t_high,
                "bootstrap_ci_excludes_zero": bool(
                    bootstrap_low > 0 or bootstrap_high < 0
                ),
            }
        )
    summary = pd.DataFrame(summary_records)
    summary.to_csv(args.output / "confidence_interval_summary.csv", index=False)
    plot_confidence_intervals(
        paired,
        summary,
        args.output / "probe_confidence_intervals.png",
    )

    report = build_report(paired, summary, args)
    (args.output / "confidence_interval_report.txt").write_text(
        report, encoding="utf-8"
    )
    config = vars(args).copy()
    config["output"] = str(args.output.resolve())
    config["usable_seeds"] = usable_seeds
    with (args.output / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)

    print("\n[DONE]")
    print(summary.to_string(index=False))
    print(f"Report: {(args.output / 'confidence_interval_report.txt').resolve()}")


if __name__ == "__main__":
    main()
