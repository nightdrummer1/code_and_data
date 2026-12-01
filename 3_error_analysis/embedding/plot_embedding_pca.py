"""
DNN Embedding PCA Visualization

For each system (test system) x dev system combination:
  1. Combined train/dev/test PCA colored by split + misclassified highlights
  2. Same, colored by n_phases + misclassified highlights
  3. Train-only PCA colored by train_label
  4. Combined PCA colored by split (clean, no highlights)
  5. Combined PCA colored by n_phases (clean, no highlights)

Output structure: embedding_pca/{type}/{test_system}/dev_{dev_sys}.png
  Types: split, nphase, train_phase, split_clean, nphase_clean
"""

import os
import re
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from baseline_background import enable_red_fade_background
enable_red_fade_background()
plt.rcParams['font.family'] = 'Times New Roman'
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(BASE, '..', 'our_dnn_dev', '1')
OUT_DIR = os.path.join(BASE, 'embedding_pca')
os.makedirs(OUT_DIR, exist_ok=True)
dpi = 600
# Load chosen dev mapping
with open(os.path.join(BASE, 'chosen.json'), 'r') as f:
    chosen = json.load(f)

# --chosen-only: restrict to the ten configurations listed in chosen.json
# (default: all 10 x 9 = 90 test/dev combinations).
ONLY_CHOSEN = '--chosen-only' in sys.argv
print(f'[MODE] {"chosen.json only" if ONLY_CHOSEN else "all 90 configurations"}')
OUT_DIR = os.path.join(BASE,'chosen_only') if ONLY_CHOSEN else OUT_DIR
# Sub-folders by plot type
PLOT_TYPES = ['split', 'nphase', 'train_phase', 'split_clean', 'nphase_clean', 'dev_distance']
for pt in PLOT_TYPES:
    os.makedirs(os.path.join(OUT_DIR, pt), exist_ok=True)

plt.rcParams['axes.unicode_minus'] = False

# ---- Pre-load misclassification indices ----
misclass_idx = {}
if os.path.isdir(PRED_DIR):
    for sub in os.listdir(PRED_DIR):
        sub_path = os.path.join(PRED_DIR, sub)
        if not os.path.isdir(sub_path):
            continue
        csv_path = os.path.join(sub_path, 'pred.csv')
        if not os.path.exists(csv_path):
            continue
        sys_name = re.sub(r'\d+$', '', sub)
        df = pd.read_csv(csv_path)
        if 'true' in df.columns and 'prediction' in df.columns:
            mis = (df['true'].values.astype(int) != df['prediction'].values.astype(int))
            misclass_idx[sys_name] = mis

SPLIT_COLORS = {'Train': '#4C72B0', 'Dev': '#DD8452', 'Test': '#E53935'}
# Phase-count colours follow the reference legend (sent 2026-11-05):
# one phase = blue, two-phase = orange, three-phase = red.
PHASE_COLORS = {1: '#3282BD', 2: '#FF992A', 3: '#C62823'}


def _darken(color, amount=0.45):
    """Return a darker version of ``color`` (same hue, lower luminance)."""
    rgb = np.asarray(to_rgb(color), dtype=float)
    return tuple(rgb * (1.0 - amount))


def _lighten(color, amount=0.58):
    """Return a lighter version of ``color`` (same hue, mixed towards white)."""
    rgb = np.asarray(to_rgb(color), dtype=float)
    return tuple(rgb + (1.0 - rgb) * amount)


# Every correctly classified sample is drawn in its phase colour from PHASE_COLORS;
# misclassified samples are the black crosses added by draw_misclassified().


def draw_misclassified(ax, points, labels, count):
    """Overlay every misclassified sample as one small semi-transparent cross.

    All error points now share a single style (black "x"), so the per-true-class
    colour split is gone and one legend entry covers them all.  ``labels`` and
    ``count`` are kept in the signature for the existing call sites.
    """
    if count == 0 or len(points) == 0:
        return
    ax.scatter(points[:, 0], points[:, 1], s=20, marker="x",
               color="black", linewidths=0.9, zorder=10, alpha=1,
               label="Misclassified")

def style_legend(ax):
    """Legend in the upper-left corner with a clear black frame."""
    leg = ax.legend(fontsize=14, loc="lower right", framealpha=1.0,
                    edgecolor="black", facecolor="white", fancybox=False,
                    handlelength=1.2,
                    handletextpad=0.5,  # 默认 0.8
                    borderpad=0.45,
                    labelspacing=0.35
                    )
    leg.get_frame().set_linewidth(2.2)
    leg.get_frame().set_alpha(1.0)
    return leg


def make_out_dirs(plot_type, test_sys):
    """Create and return output directory for a given plot type and test system."""
    d = os.path.join(OUT_DIR,plot_type,test_sys.replace('-','_'))
    os.makedirs(d, exist_ok=True)
    return d

train_avg = {}  # test_sys -> mean inter-class distance in train embedding
dev_avg = {}    # test_sys -> mean inter-class distance in chosen dev embedding
train_by_pair = {}  # '1-phase vs 2-phase' -> [dist_sys1, dist_sys2, ...]
dev_by_pair = {}    # same for chosen dev

for entry in sorted(os.listdir(BASE)):
    if not entry.endswith('_result'):
        continue

    test_sys = entry.replace('_result', '')
    sys_dir = os.path.join(BASE, entry)

    # Ensure all plot-type subdirs exist for this test system
    test_out = {pt: make_out_dirs(pt, test_sys) for pt in PLOT_TYPES}

    mis_mask = misclass_idx.get(test_sys, None)

    for sub in sorted(os.listdir(sys_dir)):
        sub_path = os.path.join(sys_dir, sub)
        if not os.path.isdir(sub_path):
            continue

        json_path = os.path.join(sub_path, 'result.json')
        if not os.path.exists(json_path):
            continue

        dev_sys = sub
        if ONLY_CHOSEN and dev_sys != chosen.get(test_sys):
            continue

        with open(json_path, 'r') as f:
            result = json.load(f)

        emb_train = np.array(result.get('train_embedding', []))
        emb_dev   = np.array(result.get('dev_embedding', []))
        emb_test  = np.array(result.get('test_embedding', []))

        lab_train = np.array(result.get('train_label', []))
        lab_dev   = np.array(result.get('dev_label', []))
        lab_test  = np.array(result.get('test_label', []))

        if len(emb_train) == 0 or len(emb_test) == 0:
            continue

        # ---- Combined PCA ----
        X = np.vstack([emb_train, emb_dev, emb_test])
        y_split = np.array(
            ['Train'] * len(emb_train) +
            ['Dev'] * len(emb_dev) +
            ['Test'] * len(emb_test)
        )
        y_phase = np.concatenate([lab_train, lab_dev, lab_test])

        scaler = StandardScaler()
        scaler.fit(X)
        X_pca_all = PCA(n_components=2).fit_transform(scaler.transform(X))

        n_train = len(emb_train)
        n_dev   = len(emb_dev)
        n_test  = len(emb_test)
        test_start = n_train + n_dev

        mis_global = None
        mis_count = 0
        if mis_mask is not None and len(mis_mask) == n_test:
            mis_local = np.where(mis_mask)[0]
            mis_global = test_start + mis_local
            mis_count = len(mis_local)

        # Train-only PCA
        X_pca_train = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(emb_train))

        fname = f'dev_{dev_sys.replace("-", "_")}.png'

        # ============ Figure 1: Split colored + misclass ============
        fig, ax = plt.subplots(figsize=(9, 7))
        for grp in ['Train', 'Dev', 'Test']:
            mask = y_split == grp
            if not mask.any():
                continue
            ax.scatter(X_pca_all[mask, 0], X_pca_all[mask, 1],
                       s=6, label=grp, color=SPLIT_COLORS[grp])
        if mis_global is not None and mis_count > 0:
            draw_misclassified(ax, X_pca_all[mis_global],
                               y_phase[mis_global], mis_count)
        ax.set_xlabel('PC1', fontsize=11)
        ax.set_ylabel('PC2', fontsize=11)
        ax.set_title(f'Test={test_sys}  |  Val={dev_sys}\nEmbedding PCA colored by Split',
                     fontsize=12, fontweight='bold')
        ax.tick_params(labelbottom=False, labelleft=False)
        style_legend(ax)
        plt.savefig(os.path.join(test_out['split'], fname),
                    dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()

        # ============ Figure 2: n_phases colored + misclass ============
        fig, ax = plt.subplots(figsize=(9, 7))
        for ph in sorted(np.unique(y_phase)):
            mask = y_phase == ph
            ax.scatter(X_pca_all[mask, 0], X_pca_all[mask, 1],
                       s=14,
                       color=PHASE_COLORS.get(int(ph), '#B0B0B0'),
                       edgecolors='none', zorder=2,
                       label=f'Phase-count class={int(ph)}')
        if mis_global is not None and mis_count > 0:
            draw_misclassified(ax, X_pca_all[mis_global],
                               y_phase[mis_global], mis_count)
        ax.set_xlabel('PCA1', fontsize=16)
        ax.set_ylabel('PCA2', fontsize=16)
        ax.set_title(f'Test={test_sys}  |  Val={dev_sys}\nEmbedding PCA colored by phase-count class',
                     fontsize=12, fontweight='bold')
        ax.tick_params(labelbottom=False, labelleft=False)
        style_legend(ax)
        plt.savefig(os.path.join(test_out['nphase'], fname),
                    dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()

        # ============ Figure 3: Train-only phase colored ============
        fig, ax = plt.subplots(figsize=(9, 7))
        for ph in sorted(np.unique(lab_train)):
            mask = lab_train == ph
            ax.scatter(X_pca_train[mask, 0], X_pca_train[mask, 1],
                       s=6, label=f'n_phases={int(ph)}',
                       color=PHASE_COLORS.get(int(ph), '#888888'))
        ax.set_xlabel('PC1', fontsize=11)
        ax.set_ylabel('PC2', fontsize=11)
        ax.set_title(f'Test={test_sys}  |  Val={dev_sys}\nTrain Embedding PCA colored by n_phases\n(n={n_train})',
                     fontsize=12, fontweight='bold')
        ax.tick_params(labelbottom=False, labelleft=False)
        style_legend(ax)
        plt.savefig(os.path.join(test_out['train_phase'], fname),
                    dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()

        # ============ Figure 4: Split colored (clean) ============
        fig, ax = plt.subplots(figsize=(9, 7))
        for grp in ['Train', 'Dev', 'Test']:
            mask = y_split == grp
            if not mask.any():
                continue
            ax.scatter(X_pca_all[mask, 0], X_pca_all[mask, 1],
                       s=6, label=grp, color=SPLIT_COLORS[grp])
        ax.set_xlabel('PC1', fontsize=11)
        ax.set_ylabel('PC2', fontsize=11)
        ax.set_title(f'Test={test_sys}  |  Val={dev_sys}\nEmbedding PCA colored by Split',
                     fontsize=12, fontweight='bold')
        ax.tick_params(labelbottom=False, labelleft=False)
        style_legend(ax)
        plt.savefig(os.path.join(test_out['split_clean'], fname),
                    dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()

        # ============ Figure 5: n_phases colored (clean) ============
        fig, ax = plt.subplots(figsize=(9, 7))
        for ph in sorted(np.unique(y_phase)):
            mask = y_phase == ph
            ax.scatter(X_pca_all[mask, 0], X_pca_all[mask, 1],
                       s=6, label=f'n_phases={int(ph)}',
                       color=PHASE_COLORS.get(int(ph), '#888888'))

        ax.set_xlabel('PC1', fontsize=11)
        ax.set_ylabel('PC2', fontsize=11)
        ax.set_title(f'Test={test_sys}  |  Val={dev_sys}\nEmbedding PCA colored by n_phases',
                     fontsize=12, fontweight='bold')
        ax.tick_params(labelbottom=False, labelleft=False)
        style_legend(ax)
        plt.savefig(os.path.join(test_out['nphase_clean'], fname),
                    dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()

        # ============ Figure 6: Inter-class distances in train embedding ============
        class_centroids = {}
        for ph in sorted(np.unique(lab_train)):
            mask = lab_train == ph
            class_centroids[int(ph)] = emb_train[mask].mean(axis=0)

        phases = sorted(class_centroids.keys())
        if len(phases) >= 2:
            dist_pairs = []
            dist_labels = []
            for i in range(len(phases)):
                for j in range(i + 1, len(phases)):
                    d = np.linalg.norm(class_centroids[phases[i]] - class_centroids[phases[j]])
                    dist_pairs.append(d)
                    dist_labels.append(f'{phases[i]}-phase vs {phases[j]}-phase')

            fig, ax = plt.subplots(figsize=(6, 5))
            bars = ax.bar(dist_labels, dist_pairs,
                          color=[PHASE_COLORS.get(phases[i], '#888888') for i in range(len(phases))],
                          alpha=0.85, edgecolor='white')
            for bar, v in zip(bars, dist_pairs):
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                        f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
            ax.set_ylabel('Euclidean Distance', fontsize=11)
            ax.set_title(f'Test={test_sys}  |  Val={dev_sys}\nInter-Class Distance in Train Embedding',
                         fontsize=12, fontweight='bold')
            ax.set_ylim(0, max(dist_pairs) * 1.2)
            plt.tight_layout()
            plt.savefig(os.path.join(test_out['train_phase'], fname.replace('.png', '_distance.png')),
                        dpi=dpi, bbox_inches='tight', facecolor='white')
            plt.close()

            train_avg.setdefault(test_sys, np.mean(dist_pairs))
            for lbl, d in zip(dist_labels, dist_pairs):
                train_by_pair.setdefault(lbl, []).append(d)

        # ============ Figure 7: Dev inter-class distances (chosen dev only) ============
        if dev_sys == chosen.get(test_sys):
            class_centroids_dev = {}
            for ph in sorted(np.unique(lab_dev)):
                mask = lab_dev == ph
                class_centroids_dev[int(ph)] = emb_dev[mask].mean(axis=0)

            phases_dev = sorted(class_centroids_dev.keys())
            if len(phases_dev) >= 2:
                dist_pairs_dev = []
                dist_labels_dev = []
                for i in range(len(phases_dev)):
                    for j in range(i + 1, len(phases_dev)):
                        d = np.linalg.norm(class_centroids_dev[phases_dev[i]] - class_centroids_dev[phases_dev[j]])
                        dist_pairs_dev.append(d)
                        dist_labels_dev.append(f'{phases_dev[i]}-phase vs {phases_dev[j]}-phase')

                fig, ax = plt.subplots(figsize=(6, 5))
                bars = ax.bar(dist_labels_dev, dist_pairs_dev,
                              color=[PHASE_COLORS.get(phases_dev[i], '#888888') for i in range(len(phases_dev))],
                              alpha=0.85, edgecolor='white')
                for bar, v in zip(bars, dist_pairs_dev):
                    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                            f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
                ax.set_ylabel('Euclidean Distance', fontsize=11)
                ax.set_title(f'Test={test_sys}  |  Chosen Val={dev_sys}\nInter-Class Distance in Val Embedding',
                             fontsize=12, fontweight='bold')
                ax.set_ylim(0, max(dist_pairs_dev) * 1.2)
                plt.tight_layout()
                plt.savefig(os.path.join(test_out['dev_distance'], fname.replace('.png', '_distance.png')),
                            dpi=dpi, bbox_inches='tight', facecolor='white')
                plt.close()

                dev_avg[test_sys] = np.mean(dist_pairs_dev)
                for lbl, d in zip(dist_labels_dev, dist_pairs_dev):
                    dev_by_pair.setdefault(lbl, []).append(d)

        print(f'  {test_sys} / dev={dev_sys}  ->  7 images')

    print(f'[DONE] {test_sys}')

print('\nAll embedding PCA plots generated!')

# ============ Summary: Average inter-class distance per system ============
if train_avg:
    systems = sorted(train_avg.keys())
    values = [train_avg[s] for s in systems]
    fig, ax = plt.subplots(figsize=(max(8, len(systems) * 0.8), 5))
    bars = ax.bar(systems, values, alpha=0.85, edgecolor='white', color='#4C72B0')
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                f'{v:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_ylabel('Mean Euclidean Distance', fontsize=11)
    ax.set_title('Average Inter-Class Distance in Train Embedding (per Test System)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(values) * 1.2)
    plt.xticks(rotation=30, ha='right', fontsize=9)
    plt.tight_layout()
    out_p = os.path.join(OUT_DIR, 'train_phase', '_summary_train_distance.png')
    plt.savefig(out_p, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Summary train distance saved: {out_p}')

if dev_avg:
    systems = sorted(dev_avg.keys())
    values = [dev_avg[s] for s in systems]
    fig, ax = plt.subplots(figsize=(max(8, len(systems) * 0.8), 5))
    bars = ax.bar(systems, values, alpha=0.85, edgecolor='white', color='#DD8452')
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                f'{v:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_ylabel('Mean Euclidean Distance', fontsize=11)
    ax.set_title('Average Inter-Class Distance in Chosen Val Embedding (per Test System)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(values) * 1.2)
    plt.xticks(rotation=30, ha='right', fontsize=9)
    plt.tight_layout()
    out_p = os.path.join(OUT_DIR, 'dev_distance', '_summary_dev_distance.png')
    plt.savefig(out_p, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Summary dev distance saved: {out_p}')

# ============ Summary: Cross-system average per pair type ============
if train_by_pair:
    pair_order = ['1-phase vs 2-phase', '1-phase vs 3-phase', '2-phase vs 3-phase']
    labels = [p for p in pair_order if p in train_by_pair]
    values = [np.mean(train_by_pair[p]) for p in labels]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, alpha=0.85, edgecolor='white',
                  color=[PHASE_COLORS[1], PHASE_COLORS[1], PHASE_COLORS[2]])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_ylabel('Mean Euclidean Distance', fontsize=11)
    ax.set_title(f'Cross-System Avg Inter-Class Distance in Train Embedding\n(n={len(train_by_pair.get(labels[0], []))} systems)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(values) * 1.2)
    plt.tight_layout()
    out_p = os.path.join(OUT_DIR, 'train_phase', '_summary_train_pair_avg.png')
    plt.savefig(out_p, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Summary train pair avg saved: {out_p}')

if dev_by_pair:
    pair_order = ['1-phase vs 2-phase', '1-phase vs 3-phase', '2-phase vs 3-phase']
    labels = [p for p in pair_order if p in dev_by_pair]
    values = [np.mean(dev_by_pair[p]) for p in labels]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, alpha=0.85, edgecolor='white',
                  color=[PHASE_COLORS[1], PHASE_COLORS[1], PHASE_COLORS[2]])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_ylabel('Mean Euclidean Distance', fontsize=11)
    ax.set_title(f'Cross-System Avg Inter-Class Distance in Chosen Val Embedding\n(n={len(dev_by_pair.get(labels[0], []))} systems)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(values) * 1.2)
    plt.tight_layout()
    out_p = os.path.join(OUT_DIR, 'dev_distance', '_summary_dev_pair_avg.png')
    plt.savefig(out_p, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Summary dev pair avg saved: {out_p}')

# ============ Self-Result Train Embedding Pairwise KS Heatmap ============
print('\n=== Generating Self-Result Train Embedding KS Heatmap ===')

# Collect train_embedding from each system's self_result
all_systems_self = []
self_embeddings = {}

for entry in sorted(os.listdir(BASE)):
    if not entry.endswith('_result'):
        continue
    sys_name = entry.replace('_result', '')
    self_json = os.path.join(BASE, entry, 'self_result', 'result.json')
    if not os.path.exists(self_json):
        print(f'  [SKIP] {sys_name}: self_result/result.json not found')
        continue
    with open(self_json, 'r') as f:
        data = json.load(f)
    emb = np.array(data.get('train_embedding', []))
    if len(emb) == 0:
        print(f'  [SKIP] {sys_name}: empty train_embedding')
        continue
    all_systems_self.append(sys_name)
    self_embeddings[sys_name] = emb
    print(f'  {sys_name}: train_embedding shape = {emb.shape}')

n_sys = len(all_systems_self)
ks_matrix = np.zeros((n_sys, n_sys))

for i, sys_i in enumerate(all_systems_self):
    for j, sys_j in enumerate(all_systems_self):
        if i == j:
            ks_matrix[i, j] = 0.0
            continue

        emb_i = self_embeddings[sys_i]
        emb_j = self_embeddings[sys_j]

        ks_vals = []
        for dim in range(emb_i.shape[1]):
            vals_i = emb_i[:, dim]
            vals_j = emb_j[:, dim]
            try:
                ks_stat, _ = ks_2samp(vals_i, vals_j)
                ks_vals.append(ks_stat)
            except Exception:
                pass

        ks_matrix[i, j] = np.mean(ks_vals) if ks_vals else np.nan

import seaborn as sns
fig, ax = plt.subplots(figsize=(max(8, n_sys * 0.8), max(6, n_sys * 0.7)))

sns.heatmap(ks_matrix, ax=ax, annot=True, fmt='.3f', cmap='YlOrRd',
            xticklabels=all_systems_self, yticklabels=all_systems_self,
            vmin=0, vmax=1, square=True,
            cbar_kws={'label': 'Average KS Statistic'})

ax.set_title('Self-Result Train Embedding\nPairwise KS Heatmap\n'
             f'(mean over {emb_i.shape[1]} embedding dims)',
             fontsize=12, fontweight='bold', pad=15)
ax.set_xlabel('System (column)', fontsize=10)
ax.set_ylabel('System (row)', fontsize=10)
ax.tick_params(axis='x', rotation=45, labelsize=8)
ax.tick_params(axis='y', rotation=0, labelsize=8)

plt.tight_layout()
ks_heatmap_path = os.path.join(OUT_DIR, 'self_embedding_ks_heatmap.png')
plt.savefig(ks_heatmap_path, dpi=dpi, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved self embedding KS heatmap: {ks_heatmap_path}')

print('\nAll embedding PCA plots and KS heatmap generated!')
