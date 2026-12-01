from time import sleep
import pandas as pd
import numpy as np
import pyautogui
import time
from tkinter import messagebox
from tkinter import Tk
from turn_symmetry import Symmetry_in_turn
pyautogui.FAILSAFE = True
windows=pyautogui.getWindowsWithTitle('pandat')[0]
windows.activate()

# 对于对应的元素，执行一次计算操作
def one_caulc(input1,input2,step):

    pyautogui.moveTo([515,74])
    pyautogui.click()
    time.sleep(0.1)


    for i in range(4):
        if i == 0 :
            pyautogui.moveTo([730,348])
            pyautogui.click()
        pyautogui.write(input1[i])
        pyautogui.press('enter')
    for i in range(4):
        if i == 0 :
            pyautogui.moveTo([1077,348])
            pyautogui.click()
        pyautogui.write(input2[i])
        pyautogui.press('enter')
    pyautogui.moveTo([739,749])
    pyautogui.click()
    pyautogui.press('backspace',presses=4)
    pyautogui.write(f'{step}')
    pyautogui.moveTo(1303,313)
    pyautogui.click()


windows=pyautogui.getWindowsWithTitle('pandat')[0]
windows.activate()

# 每次开始的时候创建工作铺，选择元素。
def everystart(ternary):
    pyautogui.moveTo(x=29, y=49)
    pyautogui.click()
    pyautogui.moveTo(x=78, y=103)
    pyautogui.click()
    pyautogui.moveTo(x=1035, y=590)
    pyautogui.click()
    pyautogui.write('_'.join(ternary)+'SUPPLY')
    pyautogui.moveTo(x=1746, y=758)
    pyautogui.click()
    pyautogui.moveTo([223,41])
    pyautogui.click()
    pyautogui.moveTo([253,192])
    pyautogui.click()
    for i in range(3):

        pyautogui.moveTo([1009,355])
        pyautogui.click()
        pyautogui.moveTo([906,545])
        pyautogui.click()

    pyautogui.moveTo(x=639, y=395)
    pyautogui.click()
    pyautogui.moveTo([904, 460])
    pyautogui.click()

    pyautogui.moveTo(x=635, y=380)
    pyautogui.click()
    pyautogui.moveTo([904, 460])
    pyautogui.click()

    pyautogui.moveTo(x=638, y=356)
    pyautogui.click()
    pyautogui.moveTo([904, 460])
    pyautogui.click()


    pyautogui.moveTo(1234,355)
    pyautogui.click()
def caulc_point(lst):
    pyautogui.moveTo(x=489, y=76)
    pyautogui.click()
    pyautogui.moveTo(867, 371)
    pyautogui.click()

    for i in [800]+lst:
        pyautogui.write(f'{i}')
        pyautogui.press('enter')
    pyautogui.moveTo(x=1146, y=336)
    pyautogui.click()
    sleep(10)
if __name__ == '__main__':
    flag=0
    root=Tk()
    # py=pyautogui.getWindowsWithTitle('python')
    # py.minimize()

    system_pos = {'Fe': [957, 614], 'Co': [957, 580], 'Ni': [957, 651], 'Cr': [957, 598], 'Al': [957, 543]}
    ternary = Symmetry_in_turn(['Fe', 'Co', 'Ni', 'Cr', 'Al']).L_A_combination(3)
    for j in ternary[5:]:
        messagebox.showinfo('注意', f'本次的体系是:{j}')
        windows.activate()
        sleep(1)
        everystart(j)
        T='800'
        with open('Binary_point/'+'_'.join(j)+'.txt','r') as f:

            which_ele=eval(f.readline())
        print(which_ele)
        ele_lst = pd.Series({'Fe': 0, 'Co': 1, 'Ni': 2, 'Cr': 3, 'Al': 4})

        tru_lst = []
        for i in j:
            tru_lst.append((i, system_pos[i]))
        tru_lst.sort(key=lambda x: x[1][1])
        print(tru_lst)
        r_lst = []
        for j in range(len(tru_lst)):
            r_lst.append(tru_lst[j][0])
        print(r_lst)

        ele_pos = [i for i in ele_lst[r_lst]]
        for i in which_ele:
            i = np.array(i)

            lst = i[ele_pos].tolist()
            caulc_point(lst)
            while True:
                simulate=pyautogui.getWindowsWithTitle('simulation')
            #     if len(pyautogui.getWindowsWithTitle('Pandat Error Message'))>0:
            #         with open('log/log.txt','a',encoding='utf-8') as f:
            #             f.write(f'出现错误\n参数：{input1,input2,step}\n'+"_".join(j))
            #         exit()
                if not simulate:
                    break


        pyautogui.press(('ctrl','s'))

