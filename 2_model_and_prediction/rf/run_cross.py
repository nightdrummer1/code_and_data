# -*- coding: utf-8 -*-
"""
运行 dev_mode=False 两次，结果分别保存到 F:\FindX\result\rf_粗\cross_1\ 和 cross_2\
使用方式：在本脚本所在目录（与 use_handly_loop.py 同级）直接运行
"""
import os
import sys
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_SCRIPT = os.path.join(SCRIPT_DIR, 'use_handly_loop.py')
BASE_OUTPUT = r'F:\FindX\result\rf_粗'


def build_temp_script(target_dir_forward_slash, dev_mode_flag):
    """读取原始脚本，替换输出路径和 dev_mode，生成临时脚本"""
    with open(SOURCE_SCRIPT, 'r', encoding='utf-8') as f:
        code = f.read()

    # 将所有 ../../results 替换为目标的绝对路径（用正斜杠避免转义问题）
    code = code.replace('../../results', target_dir_forward_slash)
    # 修改第 413 行的 dev_mode
    code = code.replace('dev_mode = True', f'dev_mode = {dev_mode_flag}')

    temp_path = os.path.join(SCRIPT_DIR, '_temp_run.py')
    with open(temp_path, 'w', encoding='utf-8') as f:
        f.write(code)
    return temp_path


def main():
    for i in (1, 2):
        label = f'cross_{i}'
        dest = os.path.join(BASE_OUTPUT, label)
        dest_safe = dest.replace('\\', '/')  # 正斜杠，避免字符串转义问题
        os.makedirs(dest, exist_ok=True)

        print(f'\n{"=" * 60}')
        print(f'  [{label}] 开始运行 (dev_mode=False)')
        print(f'  输出目录: {dest}')
        print(f'{"=" * 60}\n')

        tmp = build_temp_script(dest_safe, False)
        try:
            proc = subprocess.run([sys.executable, tmp], cwd=SCRIPT_DIR)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

        if proc.returncode != 0:
            print(f'\n[错误] {label} 运行失败，返回码: {proc.returncode}')
            sys.exit(1)
        print(f'\n[完成] {label} 运行成功\n')

    print(f'{"=" * 60}')
    print(f'  全部完成！结果在: {BASE_OUTPUT}')
    print(f'{"=" * 60}')


if __name__ == '__main__':
    main()
