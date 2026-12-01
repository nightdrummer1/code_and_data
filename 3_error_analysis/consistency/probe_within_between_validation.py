"""
Validate the shared-probe method with within-system positive controls.

For every ternary system:
1. Extract probe rows that never participate in training.
2. Split the remaining rows into two disjoint, equally sized training subsets.
3. Train two independent DNN encoders.
4. Encode the same balanced shared-probe set with all encoders.
5. Compare representation similarity for:
   - within-system: replica 1 vs replica 2 of the same system;
   - between-system: the mean of all four replica combinations for each pair.

If the probe metrics capture system identity, within-system similarity should be
higher than between-system similarity.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import zlib
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 18
import torch
import torch.nn as nn
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset


HERE = Path(__file__).resolve().parent
DATASETS = {"our": {
        "label": "This work",
        "data": HERE / "dataset" / "our.csv" if (HERE / "dataset" / "our.csv").exists() else HERE.parent.parent / "dataset" / "our.csv",
        "model_file": HERE / "baseline DNN" / "use_model_train_oneself.py",
        "systems": [
            "Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
            "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al",
        ],
    },
    "deffrennes": {
        "label": "Reference work",
        "data": HERE / "dataset" / "deffrennes.csv" if (HERE / "dataset" / "deffrennes.csv").exists() else HERE.parent.parent / "dataset" / "deffrennes.csv",
        "model_file": (
            HERE / "baseline for deffrennes" / "use_model_train_oneself.py"
        ),
        "systems": [
            "Al-Cu-Mg", "Mg-Si-Zn", "Al-Cu-Si", "Al-Cu-Zn", "Al-Mg-Si",
            "Al-Mg-Zn", "Al-Si-Zn", "Cu-Mg-Si", "Cu-Mg-Zn", "Cu-Si-Zn",
        ],
    },}
METRIC_LABELS = {
    "linear_cka": "Linear CKA",
    "distance_spearman": "Distance Spearman correlation",
    "knn_overlap": "kNN overlap",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare within-system and between-system probe similarity."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
    )
    parser.add_argument("--probe-per-system", type=int, default=100)
    parser.add_argument(
        "--stratify-col",
        default="n_phases",
        help="Label column used for within-system stratified splitting.",
    )
    parser.add_argument(
        "--train-per-replica",
        type=int,
        default=600,
        help="Disjoint training rows used for each of the two system replicas.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=30,
                        help="Complete repetitions with seeds seed ... seed+n-seeds-1.")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--threads", type=int, default=1,
                        help="CPU threads for these small networks.")
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "probe_within_between_validation_30_repeats",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the PNG from an existing within_between_values.csv.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return requested


def stable_model_seed(base_seed: int, dataset: str, system: str, replica: int) -> int:
    token = f"{dataset}|{system}|{replica}".encode("utf-8")
    return int((base_seed + zlib.crc32(token)) % (2**31 - 1))


def load_model_module(dataset: str, path: Path) -> ModuleType:
    module_name = f"probe_validation_model_{dataset}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load model module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_splits(
    df: pd.DataFrame,
    systems: list[str],
    probe_per_system: int,
    train_per_replica: int,
    seed: int,
    stratify_col: str,
) -> tuple[pd.DataFrame, dict[str, tuple[pd.DataFrame, pd.DataFrame]], list[dict]]:
    probes = []
    splits = {}
    manifest = []

    for system_index, system in enumerate(systems):
        system_df = df[df["ternary_system"] == system]
        required = probe_per_system + 2 * train_per_replica
        if len(system_df) < required:
            raise ValueError(
                f"{system}: {len(system_df)} rows available, {required} required "
                "for probe + two disjoint training subsets."
            )

        if stratify_col not in system_df.columns:
            raise ValueError(f"Missing stratification column: {stratify_col}")
        class_counts = system_df[stratify_col].value_counts()
        if (class_counts < 2).any():
            rare = class_counts[class_counts < 2].to_dict()
            raise ValueError(
                f"{system}: classes too small for stratified splitting: {rare}"
            )

        # Split sequentially inside each system. Every step is stratified by
        # n_phases, while the three selected groups remain strictly disjoint.
        split_seed = seed + system_index * 10
        remaining, probe_part = train_test_split(
            system_df,
            test_size=probe_per_system,
            random_state=split_seed,
            shuffle=True,
            stratify=system_df[stratify_col],
        )
        train_1, remaining_after_1 = train_test_split(
            remaining,
            train_size=train_per_replica,
            random_state=split_seed + 1,
            shuffle=True,
            stratify=remaining[stratify_col],
        )
        train_2, unused = train_test_split(
            remaining_after_1,
            train_size=train_per_replica,
            random_state=split_seed + 2,
            shuffle=True,
            stratify=remaining_after_1[stratify_col],
        )

        probe_index = probe_part.index.to_numpy()
        train_1_index = train_1.index.to_numpy()
        train_2_index = train_2.index.to_numpy()
        probes.append(probe_part)
        splits[system] = (train_1, train_2)

        overlap_12 = len(set(train_1_index).intersection(train_2_index))
        overlap_probe = len(
            set(probe_index).intersection(set(train_1_index).union(train_2_index))
        )
        if overlap_12 or overlap_probe:
            raise RuntimeError(f"Split leakage detected for {system}.")
        manifest.append(
            {
                "system": system,
                "original_rows": len(system_df),
                "probe_rows": len(probe_part),
                "replica_1_train_rows": len(train_1),
                "replica_2_train_rows": len(train_2),
                "unused_rows": len(unused),
                "train_train_overlap": overlap_12,
                "probe_train_overlap": overlap_probe,
                "probe_indices": probe_index.tolist(),
                "replica_1_indices": train_1_index.tolist(),
                "replica_2_indices": train_2_index.tolist(),
                "class_counts": {
                    "original": {
                        str(key): int(value)
                        for key, value in system_df[stratify_col]
                        .value_counts()
                        .sort_index()
                        .items()
                    },
                    "probe": {
                        str(key): int(value)
                        for key, value in probe_part[stratify_col]
                        .value_counts()
                        .sort_index()
                        .items()
                    },
                    "replica_1_train": {
                        str(key): int(value)
                        for key, value in train_1[stratify_col]
                        .value_counts()
                        .sort_index()
                        .items()
                    },
                    "replica_2_train": {
                        str(key): int(value)
                        for key, value in train_2[stratify_col]
                        .value_counts()
                        .sort_index()
                        .items()
                    },
                    "unused": {
                        str(key): int(value)
                        for key, value in unused[stratify_col]
                        .value_counts()
                        .sort_index()
                        .items()
                    },
                },
            }
        )

    probe = pd.concat(probes, axis=0)
    return probe, splits, manifest


def train_encoder(
    model_module: ModuleType,
    train_df: pd.DataFrame,
    probe_df: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: str,
) -> tuple[np.ndarray, float]:
    set_seed(seed)
    scaler = StandardScaler()
    x_train_np = scaler.fit_transform(train_df[feature_cols])
    x_probe_np = scaler.transform(probe_df[feature_cols])
    y_train_np = train_df[target_cols].to_numpy(dtype=np.float32)

    x_train = torch.tensor(x_train_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    net = model_module.Net(len(feature_cols), len(target_cols)).to(device)
    optimizer = AdamW(net.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss().to(device)
    final_loss = np.nan

    net.train()
    for _ in range(epochs):
        total = 0.0
        batches = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            prediction = net(xb)
            loss = loss_fn(prediction, yb)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            batches += 1
        final_loss = total / batches

    net.eval()
    with torch.no_grad():
        probe_tensor = torch.tensor(x_probe_np, dtype=torch.float32, device=device)
        net(probe_tensor)
        embedding = net.last_x.detach().cpu().numpy()
    return embedding, float(final_loss)


def cosine_distance_vector(embedding: np.ndarray) -> np.ndarray:
    x = np.asarray(embedding, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms == 0):
        x = x.copy()
        x[norms == 0, 0] = np.finfo(float).eps
    return pdist(x, metric="cosine")


def representation_cache(embedding: np.ndarray, k: int) -> dict[str, np.ndarray]:
    centered = embedding - embedding.mean(axis=0, keepdims=True)
    distances = cosine_distance_vector(embedding)
    distance_matrix = squareform(distances)
    np.fill_diagonal(distance_matrix, np.inf)
    neighbors = np.argsort(distance_matrix, axis=1)[:, :k]
    return {
        "centered": centered.astype(np.float64),
        "distance_ranks": rankdata(distances).astype(np.float64),
        "neighbors": neighbors,
    }


def linear_cka(cache_a: dict, cache_b: dict) -> float:
    x = cache_a["centered"]
    y = cache_b["centered"]
    numerator = np.linalg.norm(x.T @ y, ord="fro") ** 2
    denominator = (
        np.linalg.norm(x.T @ x, ord="fro")
        * np.linalg.norm(y.T @ y, ord="fro")
    )
    if denominator <= 0:
        return np.nan
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def distance_spearman(cache_a: dict, cache_b: dict) -> float:
    a = cache_a["distance_ranks"]
    b = cache_b["distance_ranks"]
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 0 else np.nan


def knn_overlap(cache_a: dict, cache_b: dict) -> float:
    a = cache_a["neighbors"]
    b = cache_b["neighbors"]
    # Each neighbor appears only once per row, so equality count is intersection size.
    intersections = (a[:, :, None] == b[:, None, :]).sum(axis=(1, 2))
    return float(np.mean(intersections / a.shape[1]))


def all_metrics(cache_a: dict, cache_b: dict) -> dict[str, float]:
    return {
        "linear_cka": linear_cka(cache_a, cache_b),
        "distance_spearman": distance_spearman(cache_a, cache_b),
        "knn_overlap": knn_overlap(cache_a, cache_b),
    }


def evaluate_dataset(name: str, args: argparse.Namespace, device: str) -> tuple[list, dict]:
    config = DATASETS[name]
    df = pd.read_csv(config["data"])
    module = load_model_module(name, config["model_file"])
    helper = module.Model(config["systems"][0])
    feature_cols = helper.feature_cols
    target_cols = helper.target_cols

    probe, splits, split_manifest = prepare_splits(
        df,
        config["systems"],
        args.probe_per_system,
        args.train_per_replica,
        args.seed,
        args.stratify_col,
    )
    n_probe = len(probe)
    if not 1 <= args.knn_k < n_probe:
        raise ValueError(f"knn-k must be between 1 and {n_probe - 1}.")

    caches = {}
    losses = {}
    for system in config["systems"]:
        for replica, train_df in enumerate(splits[system], start=1):
            model_seed = stable_model_seed(args.seed, name, system, replica)
            print(
                f"[TRAIN] {config['label']} | {system} | replica {replica} "
                f"| n={len(train_df)} | seed={model_seed}",
                flush=True,
            )
            embedding, final_loss = train_encoder(
                module,
                train_df,
                probe,
                feature_cols,
                target_cols,
                args.epochs,
                args.batch_size,
                args.learning_rate,
                model_seed,
                device,
            )
            key = (system, replica)
            caches[key] = representation_cache(embedding, args.knn_k)
            losses[f"{system}|replica_{replica}"] = final_loss

    records = []
    for system in config["systems"]:
        metrics = all_metrics(caches[(system, 1)], caches[(system, 2)])
        for metric, value in metrics.items():
            records.append(
                {
                    "dataset": name,
                    "dataset_label": config["label"],
                    "comparison": "Within system",
                    "system_a": system,
                    "system_b": system,
                    "metric": metric,
                    "value": value,
                }
            )

    systems = config["systems"]
    for i, system_a in enumerate(systems):
        for system_b in systems[i + 1 :]:
            combination_metrics = {metric: [] for metric in METRIC_LABELS}
            for replica_a in (1, 2):
                for replica_b in (1, 2):
                    metrics = all_metrics(
                        caches[(system_a, replica_a)],
                        caches[(system_b, replica_b)],
                    )
                    for metric, value in metrics.items():
                        combination_metrics[metric].append(value)
            for metric, values in combination_metrics.items():
                records.append(
                    {
                        "dataset": name,
                        "dataset_label": config["label"],
                        "comparison": "Between systems",
                        "system_a": system_a,
                        "system_b": system_b,
                        "metric": metric,
                        "value": float(np.mean(values)),
                    }
                )

    metadata = {
        "dataset": name,
        "dataset_label": config["label"],
        "data_path": str(config["data"].resolve()),
        "systems": config["systems"],
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "split_manifest": split_manifest,
        "final_training_losses": losses,
        "total_shared_probes": n_probe,
    }
    return records, metadata


def plot_results(results: pd.DataFrame, output: Path) -> None:
    datasets = list(dict.fromkeys(results["dataset_label"]))
    metrics = list(METRIC_LABELS)
    # The canvas keeps its original size; larger type is fitted inside it.
    fig, axes = plt.subplots(
        len(datasets),
        len(metrics),
        figsize=(15.5, 5.4 * len(datasets)),
        squeeze=False,
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.12, wspace=0.04, hspace=0.02)
    palette = {"Within system": "#2A9D8F", "Between systems": "#E76F51"}

    for row, dataset_label in enumerate(datasets):
        for col, metric in enumerate(metrics):
            ax = axes[row, col]
            subset = results[
                (results["dataset_label"] == dataset_label)
                & (results["metric"] == metric)
            ]
            order = ["Within system", "Between systems"]
            xlabels = ["Within-system", "Between-system"]
            sns.boxplot(
                data=subset,
                x="comparison",
                y="value",
                hue="comparison",
                order=order,
                hue_order=order,
                palette=palette,
                width=0.55,
                showfliers=False,
                legend=False,
                ax=ax,
            )
            sns.stripplot(
                data=subset,
                x="comparison",
                y="value",
                order=order,
                color="black",
                alpha=0.55,
                size=4,
                jitter=0.16,
                ax=ax,
            )
            ax.set_xticks([0, 1], xlabels)
            means = subset.groupby("comparison")["value"].mean()
            within = float(means["Within system"])
            between = float(means["Between systems"])
            gap = within - between
            title_label = str(dataset_label).replace("Deffrennes", "Reference work")
            title_label = title_label.replace("deffrennes", "Reference work")
            ax.set_title(
                f"{title_label} — {METRIC_LABELS[metric]}",
                pad=12,
                fontsize=19,
            )
            ax.text(
                0.98,
                0.97,
                f"Mean within: {within:.3f}\n"
                f"Mean between: {between:.3f}\n"
                f"Gap: {gap:+.3f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=13,
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": "#777777",
                    "alpha": 0.88,
                    "linewidth": 0.7,
                },
                zorder=10,
            )
            ax.set_xlabel("")
            ax.set_ylabel(METRIC_LABELS[metric], fontsize=18)
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="x", which="major", top=True, bottom=True,
                           labeltop=False, labelbottom=True, length=4, width=0.8,
                           labelsize=18)
            ax.tick_params(axis="y", which="major", left=True, right=True,
                           labelleft=True, labelright=False, length=4, width=0.8,
                           labelsize=18)
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)
            for spine in ax.spines.values():
                spine.set_linewidth(2.0)
            ax.set_ylim(bottom=0)

    fig.suptitle(
        "Shared-probe validation: within-system vs between-system similarity",
        fontsize=22,
    )
    # Keep the original canvas: no bbox_inches="tight".
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.n_seeds < 1 or args.bootstrap_samples < 1 or args.threads < 1:
        raise ValueError("n-seeds, bootstrap-samples and threads must be positive.")
    torch.set_num_threads(args.threads)
    if args.epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if args.probe_per_system < 1 or args.train_per_replica < 1:
        raise ValueError("probe and training sizes must be positive.")
    device = choose_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        values_path = args.output / "within_between_values.csv"
        if not values_path.exists():
            raise FileNotFoundError(
                f"Cannot use --plot-only; missing result file: {values_path}"
            )
        results = pd.read_csv(values_path)
        results = results[results["dataset"].isin(args.datasets)].copy()
        if results.empty:
            selected = ", ".join(args.datasets)
            raise ValueError(
                f"Existing result file contains no selected dataset(s): {selected}"
            )
        png_path = args.output / "within_between_probe_validation.png"
        if "seed" in results.columns:
            from probe_within_between_repeats import summarise
            summarise(results, args)
        else:
            plot_results(results, png_path)
        print(f"PNG redrawn from existing results: {png_path.resolve()}")
        return

    if args.n_seeds > 1:
        from probe_within_between_repeats import run_repeated
        run_repeated(args, device, evaluate_dataset)
        return

    all_records = []
    metadata = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "probe_per_system": args.probe_per_system,
        "stratify_col": args.stratify_col,
        "train_per_replica": args.train_per_replica,
        "knn_k": args.knn_k,
        "device": device,
        "datasets": {},
    }
    for dataset in args.datasets:
        records, dataset_metadata = evaluate_dataset(dataset, args, device)
        all_records.extend(records)
        metadata["datasets"][dataset] = dataset_metadata

    results = pd.DataFrame(all_records)
    results.to_csv(args.output / "within_between_values.csv", index=False)
    summary = (
        results.groupby(["dataset_label", "metric", "comparison"])["value"]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .reset_index()
    )
    summary.to_csv(args.output / "within_between_summary.csv", index=False)
    with (args.output / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    png_path = args.output / "within_between_probe_validation.png"
    plot_results(results, png_path)
    print("\n[DONE]")
    print(summary.to_string(index=False))
    print(f"PNG: {png_path.resolve()}")


if __name__ == "__main__":
    main()
