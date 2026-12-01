"""Repeat the full within/between protocol; bootstrap paired run-level means.

Intervals quantify sampling/training variability conditional on the fixed systems.
The 45 system pairs share encoders and are not independent bootstrap units.
"""
from copy import copy
from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "dataset", "dataset_label", "comparison", "system_a", "system_b",
    "metric", "value", "seed",
}


def cached_run_is_complete(result_path, meta_path, config, signature, seed):
    """Return whether a cached repetition is usable under the current protocol.

    ``metadata.json`` is written after ``values.csv`` and is therefore the
    completion marker.  We nevertheless validate the table itself, because an
    interrupted write or a manually edited CSV must be recomputed rather than
    silently entering the final summary.
    """
    if not result_path.exists() or not meta_path.exists():
        return False, "missing values.csv or metadata.json"
    try:
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_signature = cached["signature"]
        result = pd.read_csv(result_path)
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
        return False, f"unreadable cached result ({error})"

    # Settings and the data/model inputs determine the scientific result.
    # Do not invalidate completed repetitions merely because this resume and
    # plotting coordinator has been edited.
    for key in ("epochs", "batch_size", "learning_rate", "probe_per_system",
                "stratify_col", "train_per_replica", "knn_k", "threads",
                "seed", "dataset"):
        if cached_signature.get(key) != signature.get(key):
            return False, f"setting differs: {key}"
    cached_hashes = cached_signature.get("sha256", {})
    for path in (config["data"], config["model_file"]):
        path = str(path)
        if cached_hashes.get(path) != signature["sha256"].get(path):
            return False, f"input hash differs: {Path(path).name}"

    if not REQUIRED_COLUMNS.issubset(result.columns):
        return False, "required CSV columns are missing"
    n_systems = len(config["systems"])
    expected_rows = (n_systems + n_systems * (n_systems - 1) // 2) * 3
    if len(result) != expected_rows:
        return False, f"expected {expected_rows} rows, found {len(result)}"
    if result["value"].isna().any() or not np.isfinite(result["value"]).all():
        return False, "missing or non-finite metric value"
    if set(result["dataset"]) != {cached_signature["dataset"]}:
        return False, "dataset column is inconsistent"
    if set(result["seed"]) != {seed}:
        return False, "seed column is inconsistent"
    if set(result["metric"]) != set(("linear_cka", "distance_spearman", "knn_overlap")):
        return False, "metric set is incomplete"
    counts = result.groupby(["comparison", "metric"]).size()
    for metric in ("linear_cka", "distance_spearman", "knn_overlap"):
        if counts.get(("Within system", metric), 0) != n_systems:
            return False, "within-system rows are incomplete"
        if counts.get(("Between systems", metric), 0) != n_systems * (n_systems - 1) // 2:
            return False, "between-system rows are incomplete"
    return True, result


def plot_between_dataset_comparison(means, args):
    """Compare between-system run means from the two-replica protocol."""
    from probe_confidence_interval import (
        MATRIX_FILES, percentile_bootstrap_ci, plot_confidence_intervals,
    )

    between = means[means["comparison"] == "Between systems"]
    if not {"our", "deffrennes"}.issubset(set(between["dataset"])):
        return
    wide = between.pivot(index="seed", columns=["dataset", "metric"], values="value")
    wide = wide.dropna().sort_index()
    if len(wide) < 2:
        raise ValueError("Cross-dataset comparison requires at least two complete matched seeds.")
    paired = pd.DataFrame({"seed": wide.index})
    rows = []
    for metric in MATRIX_FILES:
        ours = wide[("our", metric)].to_numpy()
        deff = wide[("deffrennes", metric)].to_numpy()
        difference = deff - ours
        paired[f"our_{metric}"] = ours
        paired[f"deffrennes_{metric}"] = deff
        paired[f"difference_{metric}"] = difference
        low, high = percentile_bootstrap_ci(difference, args.bootstrap_samples)
        rows.append(dict(metric=metric, n_complete_seeds=len(wide),
                         our_mean=ours.mean(), deffrennes_mean=deff.mean(),
                         mean_difference=difference.mean(),
                         bootstrap_ci_low=low, bootstrap_ci_high=high))
    summary = pd.DataFrame(rows)
    paired.to_csv(args.output / "between_dataset_paired_seeds.csv", index=False)
    summary.to_csv(args.output / "between_dataset_confidence_summary.csv", index=False)
    for extension in ("png", "pdf"):
        plot_confidence_intervals(
            paired, summary,
            args.output / f"between_dataset_probe_comparison.{extension}",
        )
    print("[CROSS-DATASET] Between-system comparison: 20 encoders per dataset per seed.")
    print(summary.to_string(index=False), flush=True)


def plot_combined_metrics(paired, summary, args):
    """Two ticks; the three metrics are stacked on each tick, one colour per metric."""
    metrics = [("linear_cka", "Linear CKA", "#3282BD"),
               ("distance_spearman", "Distance Spearman correlation", "#FF992A"),
               ("knn_overlap", "kNN overlap", "#C62823")]
    dataset = "our"
    fs = {"tick": 16, "label": 18, "legend": 12, "value": 12, "title": 14}

    plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42,
                         "font.size": fs["tick"]})
    fig, ax = plt.subplots(figsize=(8.2, 6.0), layout="constrained")
    first_errorbar = None

    for metric, name, color in metrics:
        g = paired[(paired.dataset == dataset) & (paired.metric == metric)]
        for _, run in g.iterrows():
            ax.plot([0, 1], [run["Within system"], run["Between systems"]],
                    color=color, alpha=.35, lw=.6, zorder=1)
        ax.scatter(np.zeros(len(g)), g["Within system"], s=18, marker="o",
                   color=color, edgecolor="black", linewidths=0.4, zorder=2,
                   label=name)
        ax.scatter(np.ones(len(g)), g["Between systems"], s=18, marker="s",
                   facecolor="white", edgecolor=color, linewidths=1.1, zorder=2)
        for comp, x, marker in (("Within system", 0, "o"),
                                ("Between systems", 1, "s")):
            s = summary[(summary.dataset == dataset) & (summary.metric == metric)
                        & (summary.comparison == comp)].iloc[0]
            y = s["mean"]
            eb = ax.errorbar(x, y, yerr=[[y - s.ci_low], [s.ci_high - y]],
                             fmt="D", color="black", ecolor="black",
                             markeredgecolor="black", capsize=4, markersize=6,
                             zorder=3)
            if first_errorbar is None:
                first_errorbar = eb
                first_errorbar.set_label("Mean and bootstrap 95% CI")
            ax.text(x - 0.035 if x == 0 else x + 0.035, y, f"{y:.3f}",
                    ha="right" if x == 0 else "left", va="center",
                    fontsize=fs["value"], color=color, zorder=5,
                    bbox={"boxstyle": "round,pad=0.10", "fc": "white",
                          "ec": "none", "alpha": 0.9})

    ax.set_xticks([0, 1], ["Within-system", "Between-system"])
    ax.set_xlim(-0.20, 1.20)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Similarity value", fontsize=fs["label"], fontweight="bold")
    for tick_label in ax.get_xticklabels():
        tick_label.set_fontweight("bold")
    ax.tick_params(labelsize=fs["tick"])
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerErrorbar

    handles = [Line2D([], [], marker="o", markersize=6, linestyle="none",
                       markerfacecolor=c, markeredgecolor="black",
                       markeredgewidth=0.4, label=name)
               for _, name, c in metrics]
    handles.append(first_errorbar)
    legend = ax.legend(handles=handles, loc="upper right", fontsize=fs["legend"],
                       framealpha=1.0, edgecolor="black", facecolor="white",
                       fancybox=False,
                       handler_map={type(first_errorbar):
                                    HandlerErrorbar(xerr_size=0.6, yerr_size=0.7)})
    legend.get_frame().set_linewidth(1.8)
    legend.get_frame().set_alpha(1.0)
    for legend_text in legend.get_texts():
        legend_text.set_fontweight("bold")
    for extension in ("png", "pdf"):
        fig.savefig(args.output / f"within_between_probe_validation_combined.{extension}",
                    dpi=300, facecolor="white")
    plt.close(fig)


def summarise(values, args):
    means = values.groupby(
        ["dataset", "dataset_label", "seed", "metric", "comparison"],
        as_index=False,
    )["value"].mean()
    paired = means.pivot(
        index=["dataset", "dataset_label", "seed", "metric"],
        columns="comparison", values="value",
    ).reset_index()
    paired["within_minus_between"] = paired["Within system"] - paired["Between systems"]
    rng = np.random.default_rng(20261014)
    rows = []
    for (dataset, label, metric), group in paired.groupby(
        ["dataset", "dataset_label", "metric"], sort=True
    ):
        indices = rng.integers(0, len(group), size=(args.bootstrap_samples, len(group)))
        for column in ("Within system", "Between systems", "within_minus_between"):
            x = group[column].to_numpy()
            lo, hi = np.quantile(x[indices].mean(axis=1), [0.025, 0.975])
            rows.append(dict(dataset=dataset, dataset_label=label, metric=metric,
                             comparison=column, n_seeds=len(x), mean=x.mean(),
                             std=x.std(ddof=1) if len(x)>1 else np.nan,
                             ci_low=lo, ci_high=hi))
    summary = pd.DataFrame(rows)
    values.to_csv(args.output / "within_between_values.csv", index=False)
    means.to_csv(args.output / "run_level_means.csv", index=False)
    paired.to_csv(args.output / "paired_run_differences.csv", index=False)
    summary.to_csv(args.output / "within_between_summary.csv", index=False)
    labels = {"linear_cka": "Linear CKA",
              "distance_spearman": "Distance Spearman correlation",
              "knn_overlap": "kNN overlap"}
    # Only this work's row is drawn here. The reference-work row is reported in
    # the separate cross-dataset figure, so this figure is a single row of three
    # panels titled by metric only.
    datasets = [d for d in list(paired.dataset.unique()) if d == "our"]
    fs = {"tick": 18, "label": 18, "title": 18, "gap": 16,
          "legend": 11, "mean": 16, "suptitle": 22}
    plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42,
                         "font.size": fs["tick"]})
    # The canvas keeps its original 15.5 x (5 x rows) in size; the larger type
    # is fitted inside it by the constrained layout instead of growing the
    # figure.
    fig, axes = plt.subplots(len(datasets), 3, figsize=(15.5, 5.0*len(datasets)),
                             squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.12, wspace=0.04, hspace=0.02)
    for row, dataset in enumerate(datasets):
        for col, (metric, title) in enumerate(labels.items()):
            ax = axes[row, col]
            g = paired[(paired.dataset == dataset) & (paired.metric == metric)]
            for _, run in g.iterrows():
                ax.plot([0, 1], [run["Within system"], run["Between systems"]],
                        color="#bcbcbc", alpha=.6, lw=.6, zorder=1)
            for x, name, color, display in [(0, "Within system", "#2A9D8F", "Within-system"),
                                            (1, "Between systems", "#E76F51", "Between-system")]:
                ax.scatter(np.full(len(g), x), g[name], s=17, color=color,
                           label=display, zorder=2)
                s = summary[(summary.dataset==dataset)&(summary.metric==metric)&
                            (summary.comparison==name)].iloc[0]
                ax.errorbar(x, s["mean"], yerr=[[s["mean"]-s.ci_low], [s.ci_high-s["mean"]]],
                            fmt="D", color="black", capsize=4, markersize=5, zorder=3,
                            label="Mean and bootstrap 95% CI" if x == 0 else None)
                # Value of each mean, printed just outside its point column.
                ax.text(x - .10 if x == 0 else x + .10, s["mean"], f"{s['mean']:.3f}",
                        ha="right" if x == 0 else "left", va="center",
                        fontsize=fs["mean"], color="black", zorder=5,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white",
                              "ec": "none", "alpha": 0.85})
            gap = summary[(summary.dataset==dataset)&(summary.metric==metric)&
                          (summary.comparison=="within_minus_between")].iloc[0]
            # The metric name is on the y axis, so a duplicate panel title is omitted.
            ax.set_xticks([0, 1], ["Within-system", "Between-system"])
            ax.set_xlim(-.35, 1.35)
            for tick_label in ax.get_xticklabels():
                tick_label.set_fontweight("bold")
            # The y axis is labelled with the metric being compared, starts at
            # zero, and therefore prints the value at its lower end.
            ax.set_ylabel(title, fontsize=fs["label"], fontweight="bold")
            ax.set_ylim(bottom=0)
            ax.text(.5, -.21, f"Gap = {gap['mean']:.3f}; 95% CI [{gap.ci_low:.3f}, {gap.ci_high:.3f}]",
                    transform=ax.transAxes, ha="center", fontsize=fs["gap"],
                    fontweight="bold")
            legend = ax.legend(loc="upper right", fontsize=fs["legend"],
                               framealpha=1.0, edgecolor="black",
                               facecolor="white", fancybox=False)
            legend.get_frame().set_linewidth(1.8)
            legend.get_frame().set_alpha(1.0)
            for legend_text in legend.get_texts():
                legend_text.set_fontweight("bold")
            ax.tick_params(axis="x", which="major", top=False, bottom=True,
                           labeltop=False, labelbottom=True, length=4, width=0.8,
                           labelsize=fs["tick"])
            ax.tick_params(axis="y", which="major", left=True, right=False,
                           labelleft=True, labelright=False, length=4, width=0.8,
                           labelsize=fs["tick"])
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)
            for spine in ax.spines.values():
                spine.set_linewidth(1.0)
            ax.grid(False)  # no background grid
    # One y scale for the three panels so the three metrics can be compared
    # directly: every panel spans 0 .. the largest data-driven top.
    shared_top = max(axis.get_ylim()[1] for axis in axes.ravel())
    for axis in axes.ravel():
        axis.set_ylim(0, shared_top)
    fig.suptitle(f"Within-system and between-system similarity | {args.n_seeds} complete repetitions\n"
                 "Connected points: paired run means; diamonds: mean and bootstrap 95% CI",
                 fontsize=fs["suptitle"])
    # Keep the original canvas: no bbox_inches="tight".
    for extension in ("png", "pdf"):
        fig.savefig(args.output / f"within_between_probe_validation.{extension}", dpi=300,
                    facecolor="white")
    plt.close(fig)
    plot_combined_metrics(paired, summary, args)
    plot_between_dataset_comparison(means, args)
    print(summary.to_string(index=False), flush=True)
    return summary


def run_repeated(args, device, evaluate):
    configs = evaluate.__globals__["DATASETS"]
    source = Path(evaluate.__code__.co_filename)
    all_records = []
    for seed in range(args.seed, args.seed + args.n_seeds):
        for dataset in args.datasets:
            config = configs[dataset]
            signature = {key: getattr(args, key) for key in
                         ("epochs", "batch_size", "learning_rate", "probe_per_system",
                          "stratify_col", "train_per_replica", "knn_k", "threads")}
            signature.update(seed=seed, device=device, dataset=dataset,
                             torch_version=evaluate.__globals__["torch"].__version__)
            signature["sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in (source, Path(__file__), config["data"], config["model_file"])}
            directory = args.output / "runs" / dataset / f"seed_{seed:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            result_path = directory / "values.csv"
            meta_path = directory / "metadata.json"
            complete, cached_result = cached_run_is_complete(
                result_path, meta_path, config, signature, seed
            )
            if not complete:
                print(
                    f"[REPAIR] seed={seed} dataset={dataset} | {cached_result}",
                    flush=True,
                )
                run_args = copy(args)
                run_args.seed = seed
                records, metadata = evaluate(dataset, run_args, device)
                for record in records:
                    record["seed"] = seed
                result = pd.DataFrame(records)
                result.to_csv(result_path, index=False)
                # Metadata is the completion marker and is written last.
                meta_path.write_text(json.dumps(dict(signature=signature, metadata=metadata),
                                                ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                print(f"[RESUME] seed={seed} dataset={dataset}", flush=True)
                result = cached_result
            n = len(config["systems"])
            all_records.extend(result.to_dict("records"))
            (args.output / "progress.json").write_text(json.dumps({
                "completed_dataset_runs": len(all_records)//len(result),
                "requested_dataset_runs": args.n_seeds*len(args.datasets),
                "last_seed": seed, "last_dataset": dataset,
            }, indent=2), encoding="utf-8")
    summarise(pd.DataFrame(all_records), args)
    (args.output / "run_metadata.json").write_text(json.dumps({
        "n_seeds": args.n_seeds, "seeds": list(range(args.seed, args.seed+args.n_seeds)),
        "datasets": args.datasets, "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_unit": "complete run; within-minus-between paired by seed",
        "scope": "Fixed systems; intervals cover probe/split/training variability only.",
    }, indent=2), encoding="utf-8")
    print("[DONE] All requested repetitions and summaries completed.", flush=True)
