import json

import numpy as np
import pandas as pd

# ====== 配置区 ======
json_path = "phase_combo_result.json"
test_sys = "Co-Ni-Cr"
dev_sys = 'Fe-Co-Al'  # 可以是 None，也可以是 "Fe-Cr-Al"


# ====================

def weight_compute(train_combo_num, test_combo_num,sys_count):
    x = train_combo_num/test_combo_num

    return x/sys_count if x < sys_count else 1





def load_data(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_train_sys(all_sys, test_sys, dev_sys):
    excluded = {test_sys}
    if dev_sys is not None:
        excluded.add(dev_sys)
    return [s for s in all_sys if s not in excluded]


def calculate_distributions(test_sys_data, other_sys_data,trian_count):
    result = {}

    sys_count = trian_count

    comb_count = 0
    for _,combos in test_sys_data.items():
        for _ in combos:
            comb_count += 1
    print(comb_count)

    for phase_key, combos in test_sys_data.items():
        result[phase_key] = {}

        for combo in combos:
            other_combo_num  = other_sys_data.get(phase_key, {}).get(combo, 0.0)
            weight = weight_compute(other_combo_num,test_sys_data[phase_key][combo],sys_count)
            result[phase_key][combo] = (weight/comb_count,int(other_sys_data.get(phase_key, {}).get(combo,0)*1326))

    return result


def average_train_sys_data(data, train_sys_list):
    train_sys_data = {}

    for sys_name in train_sys_list:
        for phase_key, combos in data[sys_name].items():
            train_sys_data.setdefault(phase_key, {})

            for combo, value in combos.items():
                train_sys_data[phase_key][combo] = (
                    train_sys_data[phase_key].get(combo, 0.0) + value
                )

    train_count = len(train_sys_list)
    #
    # for phase_key, combos in train_sys_data.items():
    #     for combo in combos:
    #         combos[combo] /= train_count

    return train_sys_data,train_count


def add_phase_totals(result):
    all_total = [0.0,0.0]

    for phase_key in list(result.keys()):

        phase_total = (sum([i[0] for i in result[phase_key].values()]),sum([i[1] for i in result[phase_key].values()]))
        result[f"{phase_key}_comb_total"] = phase_total
        all_total[0] += phase_total[0]
        all_total[1] += phase_total[1]

    result["all_phases_comb"] = all_total


def main(pre_test_system = None,pre_dev_system = None):
    data = load_data(json_path)
    global test_sys
    global dev_sys
    if pre_test_system is not None:
        test_sys = pre_test_system
        dev_sys = pre_dev_system

    if test_sys not in data:
        raise ValueError(f"test_sys 不存在: {test_sys}")

    if dev_sys is not None and dev_sys not in data:
        raise ValueError(f"dev_sys 不存在: {dev_sys}")

    train_sys_list = get_train_sys(list(data.keys()), test_sys, dev_sys)

    if len(train_sys_list) == 0:
        raise ValueError("train_sys 为空，无法计算平均值")

    train_sys_data,trian_count = average_train_sys_data(data, train_sys_list)

    train_sys_result = calculate_distributions(data[test_sys], train_sys_data,trian_count)
    add_phase_totals(train_sys_result)

    if dev_sys is None:
        dev_sys_result = {}
    else:
        dev_sys_result = calculate_distributions(data[test_sys], data[dev_sys],1)

    output = {
        "dev_sys": dev_sys_result,
        "train_sys": train_sys_result
    }

    output_file = f"{test_sys}_{dev_sys}distribution.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    print(f"train_sys 数量: {len(train_sys_list)}")
    print(f"结果已保存到: {output_file}")


if __name__ == "__main__":
    ternary_system = ['Al-Cu-Mg', 'Mg-Si-Zn', 'Al-Cu-Si', 'Al-Cu-Zn', 'Al-Mg-Si', 'Al-Mg-Zn',
 'Al-Si-Zn', 'Cu-Mg-Si', 'Cu-Mg-Zn', 'Cu-Si-Zn']
    for test_idx in range(len(ternary_system))[:-1]:
        for dev_idx in range(len(ternary_system))[test_idx+1:]:
            main(pre_test_system=ternary_system[test_idx],pre_dev_system=ternary_system[dev_idx])