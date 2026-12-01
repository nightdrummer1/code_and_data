import tkinter as tk
from tkinter import simpledialog

def gui_input(prompt, timeout, default=""):
    root = tk.Tk()
    root.withdraw()  # 隐藏主窗口
    # 设置定时器，超时后自动关闭对话框并返回默认值
    result = default
    def timeout_close():
        nonlocal result
        if dialog.winfo_exists():
            dialog.destroy()
    dialog = simpledialog.Dialog(root, title="输入")
    root.after(timeout * 1000, timeout_close)
    root.wait_window(dialog)
    if dialog.result is not None:
        result = dialog.result
    root.destroy()
    return result

# 调用
value = gui_input("请输入：", timeout=5, default="默认值")
print(value)