"""Analyze saved 64D encodings and linear heads; never trains a model.

Run after train_margin_encodings.py:
    python analyze_encoding_margins.py
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent


def compute_margins(h, weight, bias, labels, radius):
    """Signed distance to the closest true-class pairwise halfspace.

    For correct samples this is distance to the linear decision-region boundary
    in ambient hidden Euclidean space. For incorrect samples it is a signed
    halfspace diagnostic, NOT exact distance back to the true-class region.
    """
    logits = h @ weight.T + bias
    y = np.asarray(labels, dtype=int)-1
    norms = np.linalg.norm(weight[y, None, :] - weight[None, :, :], axis=2)
    gaps = logits[np.arange(len(y)), y, None] - logits
    rivals = np.arange(weight.shape[0])[None, :] != y[:, None]
    if np.any((norms < 1e-12) & rivals):
        raise ValueError("Degenerate identical class-head weight vectors")
    pairwise = np.full_like(gaps, np.inf, dtype=float)
    np.divide(gaps, norms, out=pairwise, where=rivals)
    signed = pairwise.min(axis=1)
    return signed, signed / radius, logits.argmax(axis=1)+1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=HERE / "margin_encodings")
    p.add_argument("--output", type=Path, default=HERE / "margin_analysis")
    args = p.parse_args()
    files = sorted(args.input.glob("*/seed_*/metadata.json"))
    if not files:
        raise FileNotFoundError("No completed exports; run train_margin_encodings.py first")
    args.output.mkdir(parents=True, exist_ok=True)
    records, summaries = [], []
    for marker in files:
        directory = marker.parent
        meta = json.loads(marker.read_text(encoding="utf-8"))
        signature = meta["signature"]
        test, seed = signature["test_system"], signature["seed"]
        head = np.load(directory / "classifier_head.npz")
        train = np.load(directory / "train_hidden64.npy")
        radius = float(np.sqrt(np.mean(np.sum((train-train.mean(axis=0))**2, axis=1))))
        if radius <= 1e-12:
            raise ValueError(f"Collapsed training encoding: {directory}")
        for split in ("train", "dev", "test"):
            h = np.load(directory / f"{split}_hidden64.npy")
            labels = pd.read_csv(directory / f"{split}_labels.csv")
            saved_logits = np.load(directory / f"{split}_logits3.npy")
            assert np.allclose(h @ head["weight"].T+head["bias"], saved_logits, atol=1e-4, rtol=1e-4)
            margin, normalized, pred = compute_margins(h, head["weight"], head["bias"], labels.true_label, radius)
            assert np.array_equal(pred, labels.prediction.to_numpy())
            labels = labels.assign(test_system=test, dev_system=signature["dev_system"], seed=seed,
                                   split=split, margin=margin, normalized_margin=normalized,
                                   correct=pred == labels.true_label, training_rms_radius=radius)
            records.append(labels)
            groups = [("all", labels)] + [(str(c), labels[labels.true_label == c]) for c in (1, 2, 3)]
            for phase, g in groups:
                if g.empty:
                    continue
                correct = g[g.correct]
                summaries.append(dict(test_system=test, dev_system=signature["dev_system"], seed=seed,
                    split=split, phase=phase, n_samples=len(g), accuracy=g.correct.mean(),
                    median_signed_normalized_margin=g.normalized_margin.median(),
                    correct_q10=correct.normalized_margin.quantile(.1),
                    correct_median=correct.normalized_margin.median(),
                    completed_epochs=meta["completed_epochs"], reached_training_target=meta["reached_training_target"]))
    samples, summary = pd.concat(records, ignore_index=True), pd.DataFrame(summaries)
    samples.to_csv(args.output / "sample_margins.csv", index=False)
    summary.to_csv(args.output / "margin_summary.csv", index=False)
    plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42})
    for (test, seed), g in samples.groupby(["test_system", "seed"]):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for split, color in (("train", "#4472C4"), ("dev", "#E6A532"), ("test", "#C64B4B")):
            for ax, subset in ((axes[0], g[g.split == split]),
                               (axes[1], g[(g.split == split) & g.correct])):
                values = np.sort(subset.normalized_margin.to_numpy())
                if len(values):
                    ax.step(values, np.arange(1, len(values)+1)/len(values), where="post",
                            label=f"{split} (n={len(values)})", color=color)
        for ax in axes:
            ax.axvline(0, color="black", lw=.8, ls="--")
            ax.set_xlabel("Margin / training RMS radius")
            ax.set_ylabel("Empirical cumulative fraction")
            ax.legend(frameon=False, fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_title("All samples: signed halfspace margin")
        axes[1].set_title("Correct predictions: boundary distance")
        fig.suptitle(f"This work | Test: {test} | Seed: {seed}")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(args.output / f"{test}_seed_{seed:04d}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(summary[summary.phase == "all"].to_string(index=False))
    print(f"[DONE] {args.output.resolve()}")


if __name__ == "__main__":
    main()
