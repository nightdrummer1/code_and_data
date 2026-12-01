"""
特征分布可视化工具
- plot_feature_distributions: 绘制所有特征的训练集 vs 测试集分布对比，支持 RF 保留特征高亮
- plot_remaining_feature_distributions: 仅绘制 RF 保留特征的分布对比
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Times New Roman'
from scipy.stats import ks_2samp
import warnings
warnings.filterwarnings('ignore')


def get_numeric_features(df, property_list):
    """从 DataFrame 中筛选出 property_list 里存在的数值型列"""
    cols = []
    for c in property_list:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def plot_feature_distributions(df, test_dev_dict, all_systems, feature_cols,
                               dataset_name, save_dir, n_cols=4,
                               remain_property_dict=None):
    """
    绘制所有特征的分布对比图（train vs test），
    如果指定 remain_property_dict，则 RF 保留的特征会以金色边框 + ★ 高亮。

    参数
    ----------
    df : DataFrame
        包含 'ternary_system' 列和所有特征列的数据
    test_dev_dict : dict
        每个 test system 对应的 dev system 映射（此函数暂不使用，保留接口一致性）
    all_systems : list
        所有三元体系名称列表
    feature_cols : list
        要绘制的全部数值特征列名
    dataset_name : str
        数据集名称（用于图标题）
    save_dir : str
        图片保存目录
    n_cols : int
        子图列数
    remain_property_dict : dict or None
        RF 筛选结果字典，结构为 {system: {'features_use': [feat_names]}}
        提供后，被 RF 保留的特征子图会高亮显示
    """
    os.makedirs(save_dir, exist_ok=True)

    for test_system in all_systems:
        test_data = df[df['ternary_system'] == test_system]
        train_data = df[~df['ternary_system'].isin([test_system])]

        # 获取该体系下 RF 保留的特征
        retained_features = set()
        if remain_property_dict is not None and test_system in remain_property_dict:
            retained_features = set(remain_property_dict[test_system].get('features_use', []))

        n_features = len(feature_cols)
        n_rows = int(np.ceil(n_features / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]

        for i, feat in enumerate(feature_cols):
            ax = axes[i]
            train_vals = train_data[feat].dropna().values
            test_vals = test_data[feat].dropna().values

            if len(train_vals) == 0 or len(test_vals) == 0:
                ax.set_title(f'{feat}\n(no data)')
                ax.axis('off')
                continue

            all_min = min(train_vals.min(), test_vals.min())
            all_max = max(train_vals.max(), test_vals.max())
            bins = np.linspace(all_min, all_max, 30)

            ax.hist(train_vals, bins=bins, alpha=0.6,
                    label=f'Train (n={len(train_vals)})',
                    color='steelblue', density=True, edgecolor='white')
            ax.hist(test_vals, bins=bins, alpha=0.6,
                    label=f'Test={test_system} (n={len(test_vals)})',
                    color='coral', density=True, edgecolor='white')

            # 高亮 RF 保留的特征：金色边框
            is_retained = feat in retained_features
            if is_retained:
                for spine in ax.spines.values():
                    spine.set_color('gold')
                    spine.set_linewidth(3)

            try:
                ks_stat, ks_p = ks_2samp(train_vals, test_vals)
                title = f'{feat}\nKS={ks_stat:.3f}, p={ks_p:.2e}'
            except Exception:
                title = f'{feat}'

            if is_retained:
                title = f'\u2605 {title}'

            ax.set_title(title, fontsize=9,
                         fontweight='bold' if is_retained else 'normal')
            ax.legend(fontsize=7, loc='upper right')
            ax.tick_params(labelsize=7)

        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        legend_note = ' (\u2605 = retained by RF)' if remain_property_dict else ''
        fig.suptitle(
            f'{dataset_name} - Test System: {test_system}\n'
            f'Train=all others | Feature Distribution Comparison{legend_note}',
            fontsize=14, fontweight='bold', y=1.002)
        plt.tight_layout()
        safe_name = test_system.replace('-', '_')
        plt.savefig(f'{save_dir}/{safe_name}_distributions.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {save_dir}/{safe_name}_distributions.png')


def plot_pairwise_ks_heatmap(df, all_systems, feature_cols, dataset_name, save_path):
    """
    绘制体系两两之间的平均 KS 热图。

    每个单元格 (i, j) 表示体系 i 与体系 j 在所有数值特征上
    KS 统计量的平均值，反映两个体系数据分布的总体差异程度。

    参数
    ----------
    df : DataFrame
        包含 'ternary_system' 列和所有特征列的数据
    all_systems : list
        所有三元体系名称列表
    feature_cols : list
        用于计算 KS 的全部数值特征列名
    dataset_name : str
        数据集名称（用于图标题）
    save_path : str
        图片保存路径
    """
    import seaborn as sns

    n = len(all_systems)
    ks_matrix = np.zeros((n, n))

    for i, sys_i in enumerate(all_systems):
        for j, sys_j in enumerate(all_systems):
            if i == j:
                ks_matrix[i, j] = 0.0
                continue

            data_i = df[df['ternary_system'] == sys_i]
            data_j = df[df['ternary_system'] == sys_j]

            ks_vals = []
            for feat in feature_cols:
                vals_i = data_i[feat].dropna().values
                vals_j = data_j[feat].dropna().values
                if len(vals_i) > 0 and len(vals_j) > 0:
                    try:
                        ks_stat, _ = ks_2samp(vals_i, vals_j)
                        ks_vals.append(ks_stat)
                    except Exception:
                        pass

            ks_matrix[i, j] = np.mean(ks_vals) if ks_vals else np.nan

    fig, ax = plt.subplots(figsize=(max(8, n * 0.8), max(6, n * 0.7)))

    sns.heatmap(ks_matrix, ax=ax, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=all_systems, yticklabels=all_systems,
                vmin=0, vmax=1, square=True,
                cbar_kws={'label': 'Average KS Statistic'})

    ax.set_title(f'{dataset_name}\nPairwise Average KS Heatmap\n'
                 f'(mean over {len(feature_cols)} features)',
                 fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('System (column)', fontsize=10)
    ax.set_ylabel('System (row)', fontsize=10)
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.tick_params(axis='y', rotation=0, labelsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved pairwise KS heatmap: {save_path}')
    return ks_matrix


def plot_remaining_feature_distributions(df, test_dev_dict, remain_property_dict,
                                         all_systems, dataset_name, save_dir,
                                         n_cols=4):
    """
    仅绘制 RF 保留特征的分布对比图（train vs test+dev）。
    test+dev 的定义由 test_dev_dict 指定。
    """
    os.makedirs(save_dir, exist_ok=True)

    for test_system in all_systems:
        dev_system = test_dev_dict[test_system]
        test_data = df[df['ternary_system'].isin([test_system, dev_system])]
        train_data = df[~df['ternary_system'].isin([test_system, dev_system])]

        features_use = remain_property_dict[test_system]['features_use']
        feature_cols = [f for f in features_use
                        if f in df.columns and pd.api.types.is_numeric_dtype(df[f])]

        n_features = len(feature_cols)
        if n_features == 0:
            print(f'{test_system}: No valid numeric features found')
            continue

        n_rows = int(np.ceil(n_features / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]

        for i, feat in enumerate(feature_cols):
            ax = axes[i]
            train_vals = train_data[feat].dropna().values
            test_vals = test_data[feat].dropna().values

            if len(train_vals) == 0 or len(test_vals) == 0:
                ax.set_title(f'{feat}\n(no data)')
                ax.axis('off')
                continue

            all_min = min(train_vals.min(), test_vals.min())
            all_max = max(train_vals.max(), test_vals.max())
            bins = np.linspace(all_min, all_max, 30)

            ax.hist(train_vals, bins=bins, alpha=0.6,
                    label=f'Train (n={len(train_vals)})',
                    color='steelblue', density=True, edgecolor='white')
            ax.hist(test_vals, bins=bins, alpha=0.6,
                    label=f'Test={test_system}+{dev_system} (n={len(test_vals)})',
                    color='coral', density=True, edgecolor='white')

            try:
                ks_stat, ks_p = ks_2samp(train_vals, test_vals)
                title = f'{feat}\nKS={ks_stat:.3f}, p={ks_p:.2e}'
            except Exception:
                title = f'{feat}'

            ax.set_title(title, fontsize=9)
            ax.legend(fontsize=7, loc='upper right')
            ax.tick_params(labelsize=7)

        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        fig.suptitle(
            f'{dataset_name} - Test System: {test_system}\n'
            f'Train=all others | Remaining Features Distribution',
            fontsize=14, fontweight='bold', y=1.002)
        plt.tight_layout()
        safe_name = test_system.replace('-', '_')
        plt.savefig(f'{save_dir}/{safe_name}_remaining_features_dist.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {save_dir}/{safe_name}_remaining_features_dist.png')


def main():
    """独立运行入口：读取 CSV 和特征文件，生成全部图片"""
    data_dir = os.path.dirname(os.path.abspath(__file__))

    # ---- 数据加载 ----
    deffrennes_data = pd.read_csv(os.path.join(data_dir, 'deffrennes.csv'))
    our_data = pd.read_csv(os.path.join(data_dir, 'our.csv'))

    # ---- 三元体系列表 ----
    our_ternary = ['Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr', 'Fe-Co-Al', 'Fe-Co-Cr',
                   'Fe-Co-Ni', 'Fe-Cr-Al', 'Fe-Ni-Al', 'Fe-Ni-Cr', 'Ni-Cr-Al']
    deffrennes_ternary = ['Al-Cu-Mg', 'Mg-Si-Zn', 'Al-Cu-Si', 'Al-Cu-Zn',
                          'Al-Mg-Si', 'Al-Mg-Zn', 'Al-Si-Zn', 'Cu-Mg-Si',
                          'Cu-Mg-Zn', 'Cu-Si-Zn']

    # ---- test/dev 映射 ----
    deffrennes_test_dev_dict = {
        "Al-Cu-Mg": "Al-Mg-Si", "Al-Cu-Si": "Al-Si-Zn", "Al-Cu-Zn": "Al-Si-Zn",
        "Al-Mg-Si": "Al-Si-Zn", "Al-Mg-Zn": "Al-Mg-Si", "Al-Si-Zn": "Al-Mg-Si",
        "Cu-Mg-Si": "Al-Mg-Si", "Cu-Mg-Zn": "Al-Mg-Si", "Cu-Si-Zn": "Al-Si-Zn",
        "Mg-Si-Zn": "Al-Si-Zn"
    }
    our_test_dev_dict = {
        'Co-Cr-Al': 'Fe-Cr-Al', 'Co-Ni-Al': 'Co-Cr-Al', 'Co-Ni-Cr': 'Fe-Co-Cr',
        'Fe-Co-Al': 'Co-Ni-Cr', 'Fe-Co-Cr': 'Fe-Ni-Cr', 'Fe-Co-Ni': 'Fe-Ni-Al',
        'Fe-Cr-Al': 'Fe-Ni-Cr', 'Fe-Ni-Al': 'Co-Ni-Al', 'Fe-Ni-Cr': 'Co-Ni-Cr',
        'Ni-Cr-Al': 'Fe-Co-Ni'
    }

    # ---- 特征列表 ----
    deffrennes_property = [
        'Number mean', 'Number avg_dev', 'MendeleevNumber mean',
        'MendeleevNumber avg_dev', 'AtomicWeight mean', 'AtomicWeight avg_dev',
        'MeltingT mean', 'MeltingT avg_dev', 'Column mean', 'Column avg_dev',
        'Row mean', 'Row avg_dev', 'CovalentRadius mean', 'CovalentRadius avg_dev',
        'Electronegativity mean', 'Electronegativity avg_dev', 'NsValence mean',
        'NsValence avg_dev', 'NpValence mean', 'NpValence avg_dev',
        'NdValence mean', 'NdValence avg_dev', 'NValence mean', 'NValence avg_dev',
        'NsUnfilled mean', 'NsUnfilled avg_dev', 'NpUnfilled mean',
        'NpUnfilled avg_dev', 'NUnfilled mean', 'NUnfilled avg_dev',
        'GSvolume_pa mean', 'GSvolume_pa avg_dev', 'S mean', 'S avg_dev',
        'HeatCont mean', 'HeatCont avg_dev', 'Sfus mean', 'Sfus avg_dev',
        'Hfus mean', 'Hfus avg_dev', 'Cp mean', 'Cp avg_dev', 'Gex Liq',
        'G binary', 'Label binary', 'ternary_system'
    ]
    our_property = [
        "GSmagmom range", "GSmagmom mean", "GSmagmom avg_dev",
        "GSvolume_pa range", "GSvolume_pa mean", "GSvolume_pa avg_dev",
        "MendeleevNumber range", "MendeleevNumber mean", "MendeleevNumber avg_dev",
        "NdValence range", "NdValence mean", "NdValence avg_dev",
        "NdUnfilled range", "NdUnfilled mean", "NdUnfilled avg_dev",
        "NsValence range", "NsValence mean", "NsValence avg_dev",
        "NsUnfilled range", "NsUnfilled mean", "NsUnfilled avg_dev",
        "SpaceGroupNumber range", "SpaceGroupNumber mean", "SpaceGroupNumber avg_dev",
        "Column range", "Column mean", "Column avg_dev",
        "Row range", "Row mean", "Row avg_dev",
        "Electronegativity range", "Electronegativity mean", "Electronegativity avg_dev",
        "Cp_mean", "Cp_avgdev", "H_mean", "H_avgdev", "S_mean", "S_avgdev",
        "G binary", "Label binary", 'G_BCC'
    ]

    # ---- RF 保留特征字典 ----
    with open(os.path.join(data_dir, 'our_features.txt'), 'r') as f:
        our_remain_property = eval(f.read())
    with open(os.path.join(data_dir, 'deffrennes_features.txt'), 'r') as f:
        deffrennes_remain_property = eval(f.read())

    # ---- 获取全部数值特征 ----
    deffrennes_features = get_numeric_features(deffrennes_data, deffrennes_property)
    print(f'Deffrennes numeric features ({len(deffrennes_features)}): {deffrennes_features}')
    our_features = get_numeric_features(our_data, our_property)
    print(f'Our numeric features ({len(our_features)}): {our_features}')

    # ---- 绘图：全特征分布（RF 保留特征高亮） ----
    print('\n=== Plotting Deffrennes dataset (all features, RF-highlighted) ===')
    plot_feature_distributions(
        df=deffrennes_data,
        test_dev_dict=deffrennes_test_dev_dict,
        all_systems=deffrennes_ternary,
        feature_cols=deffrennes_features,
        dataset_name='Deffrennes Dataset',
        save_dir=os.path.join(data_dir, 'plots_deffrennes'),
        n_cols=4,
        remain_property_dict=deffrennes_remain_property
    )

    print('\n=== Plotting Our dataset (all features, RF-highlighted) ===')
    plot_feature_distributions(
        df=our_data,
        test_dev_dict=our_test_dev_dict,
        all_systems=our_ternary,
        feature_cols=our_features,
        dataset_name='This work',
        save_dir=os.path.join(data_dir, 'plots_our'),
        n_cols=4,
        remain_property_dict=our_remain_property
    )

    # ---- 绘图：仅 RF 保留特征分布 ----
    print('\n=== Plotting Deffrennes Remaining Features ===')
    plot_remaining_feature_distributions(
        df=deffrennes_data,
        test_dev_dict=deffrennes_test_dev_dict,
        remain_property_dict=deffrennes_remain_property,
        all_systems=deffrennes_ternary,
        dataset_name='Deffrennes Dataset',
        save_dir=os.path.join(data_dir, 'plots_deffrennes'),
        n_cols=4
    )

    print('\n=== Plotting Our Remaining Features ===')
    plot_remaining_feature_distributions(
        df=our_data,
        test_dev_dict=our_test_dev_dict,
        remain_property_dict=our_remain_property,
        all_systems=our_ternary,
        dataset_name='This work',
        save_dir=os.path.join(data_dir, 'plots_our'),
        n_cols=4
    )

    # ---- 绘图：体系两两平均 KS 热图 ----
    print('\n=== Generating Pairwise KS Heatmaps ===')
    plot_pairwise_ks_heatmap(
        df=deffrennes_data,
        all_systems=deffrennes_ternary,
        feature_cols=deffrennes_features,
        dataset_name='Deffrennes Dataset',
        save_path=os.path.join(data_dir, 'plots_deffrennes', 'pairwise_ks_heatmap.png')
    )
    plot_pairwise_ks_heatmap(
        df=our_data,
        all_systems=our_ternary,
        feature_cols=our_features,
        dataset_name='This work',
        save_path=os.path.join(data_dir, 'plots_our', 'pairwise_ks_heatmap.png')
    )

    print('\nAll plots generated successfully!')


if __name__ == '__main__':
    main()
