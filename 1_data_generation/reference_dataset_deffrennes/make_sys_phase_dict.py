"""
从 dataset 文件夹中的 CSV 文件生成 sys_phase_dict.json

每个 CSV 文件代表一个三元系。统计该体系中各相的出现概率。
"""
import json
import os
from collections import Counter, defaultdict
import pandas as pd

DATASET_DIR = "dataset"
OUTPUT_FILE = "sys_phase_dict.json"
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

    result = {}
    for fname in files:
        df = pd.read_csv(os.path.join(DATASET_DIR, fname))
        sys_name = get_dominant_ternary(df)
        total_rows = len(df)

        phase_counts = defaultdict(float)
        for phase_name in df["phase_name"]:
            for p in phase_name.split("+"):
                phase_counts[p] += 1.0

        phase_weights = {
            p: round(count / total_rows, 6)
            for p, count in sorted(phase_counts.items())
        }
        result[sys_name] = phase_weights

    result = dict(sorted(result.items()))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

    print(f"三元系数: {len(result)}")
    print(f"结果已保存到: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
