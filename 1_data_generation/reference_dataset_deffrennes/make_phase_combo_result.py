"""
从 dataset 文件夹中的 CSV 文件生成 phase_combo_result.json

每个 CSV 文件代表一个三元系（Al-Cu-Mg-Si-Zn 中选 3 个）。
文件中只有 2 个非零元素的行是该三元系的边界，也属于该三元系。
"""
import json
import os
from collections import Counter
import pandas as pd
import numpy as np

DATASET_DIR = "dataset"
OUTPUT_FILE = "phase_combo_result.json"
ELEMENTS = ["Al", "Cu", "Mg", "Si", "Zn"]


def get_dominant_ternary(df: pd.DataFrame) -> str:
    """找出该 CSV 中最常见的三元元素组合作为其体系名"""
    cnt = Counter()
    for _, row in df.iterrows():
        present = tuple(sorted(e for e in ELEMENTS if row.get(e, 0) != 0))
        if len(present) == 3:
            cnt[present] += 1
    if cnt:
        return "-".join(cnt.most_common(1)[0][0])
    return "Unknown"


def main():
    files = sorted(f for f in os.listdir(DATASET_DIR) if f.endswith(".csv"))
    print(f"CSV 文件数: {len(files)}")

    result = {}
    for fname in files:
        df = pd.read_csv(os.path.join(DATASET_DIR, fname))
        sys_name = get_dominant_ternary(df)
        total_rows = len(df)

        if sys_name not in result:
            result[sys_name] = {}
        else:
            print(f"  警告: {sys_name} 重复出现（来自 {fname}）")

        for n in sorted(df["n_phases"].unique()):
            n_df = df[df["n_phases"] == n]
            phase_combo_counts = n_df["phase_name"].value_counts()

            phase_combo_weights = {}
            for combo, count in phase_combo_counts.items():
                phase_combo_weights[combo] = round(float(count / total_rows), 6)

            result[sys_name][f"{n}phases"] = phase_combo_weights

        print(f"  {fname} → {sys_name}: {total_rows} 行")

    # 排序输出
    result = dict(sorted(result.items()))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

    print(f"\n三元系数: {len(result)}")
    print(f"体系列表: {list(result.keys())}")
    print(f"结果已保存到: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
