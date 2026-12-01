"""
计算各体系之间的加权 Jaccard 相似度（基于相组合和相出现概率）。
参考: f:\FindX\model\analize_data\get_weighted_jaccard.py
"""
import numpy as np
import json
from itertools import combinations
from collections import defaultdict


def get_weighted_jaccard(A: dict, B: dict, share=False) -> float | tuple:
    """
    计算两个体系的加权 Jaccard 相似度。
    """
    set_A = set(A.keys())
    set_B = set(B.keys())
    upper = set_A & set_B
    lower = set_A | set_B

    upper_weight_A = np.array([A[k] for k in upper])
    upper_weight_B = np.array([B[k] for k in upper])
    upper_weight_sum = np.sum(upper_weight_A + upper_weight_B)

    lower_weight_A = np.array([A[k] for k in lower if k in set_A])
    lower_weight_B = np.array([B[k] for k in lower if k in set_B])
    lower_weight_sum = np.sum(lower_weight_A) + np.sum(lower_weight_B)

    jaccard = float(upper_weight_sum / lower_weight_sum)
    if share:
        return round(jaccard, 4), len(upper)
    else:
        return round(jaccard, 4)


def main():
    with open('sys_phase_dict.json', 'r') as f1, open('phase_combo_result.json', 'r') as f2:
        phase_dict = json.load(f1)
        combo_dict = json.load(f2)

    system_list = sorted(phase_dict.keys())
    print(f"体系数量: {len(system_list)}")
    print(f"体系: {system_list}")

    phase_jaccard = defaultdict(dict)
    phase_comb_jaccard = defaultdict(dict)

    for sys1, sys2 in combinations(system_list, 2):
        # 基于相分布的 Jaccard
        phase_set_dict1 = phase_dict[sys1]
        phase_set_dict2 = phase_dict[sys2]
        this_jaccard, share = get_weighted_jaccard(phase_set_dict1, phase_set_dict2, True)
        phase_jaccard[f'{sys1}->{sys2}'] = {'jaccard': this_jaccard, 'share': share}

        # 按 n_phases 计算 Jaccard
        n_phase_jaccard = 0.0
        n_valid = 0
        for n_key in ['1phases', '2phases', '3phases']:
            comb_set_dict1 = combo_dict[sys1].get(n_key, {})
            comb_set_dict2 = combo_dict[sys2].get(n_key, {})

            if comb_set_dict1 and comb_set_dict2:
                this_phases_jaccard, this_shared = get_weighted_jaccard(
                    comb_set_dict1, comb_set_dict2, True
                )
                n_phase_jaccard += this_phases_jaccard
                n_valid += 1
                phase_comb_jaccard[f'{sys1}->{sys2}'][n_key] = {
                    'jaccard': this_phases_jaccard,
                    'share': this_shared
                }
            else:
                phase_comb_jaccard[f'{sys1}->{sys2}'][n_key] = {
                    'jaccard': 0.0,
                    'share': 0
                }

        phase_comb_jaccard[f'{sys1}->{sys2}']['jaccard'] = round(
            n_phase_jaccard / n_valid if n_valid > 0 else 0.0, 4
        )

    with open('phase_comb_jaccard.json', 'w') as f1, open('phase_jaccard.json', 'w') as f2:
        json.dump(phase_comb_jaccard, f1, indent=4, ensure_ascii=False)
        json.dump(phase_jaccard, f2, indent=4, ensure_ascii=False)

    print(f"结果已保存到: phase_comb_jaccard.json, phase_jaccard.json")


if __name__ == "__main__":
    main()
