from time import sleep
import pandas as pd
import numpy as np
import pyautogui
import time
from turn_symmetry import Symmetry_in_turn
pyautogui.FAILSAFE = True
windows=pyautogui.getWindowsWithTitle('pandat')[0]
windows.activate()
from tkinter import messagebox

# 对于对应的元素，执行一次计算操作
def one_caulc(input1,input2,step):

    pyautogui.moveTo([523,77])
    pyautogui.click()
    time.sleep(0.1)


    for i in range(4):
        if i == 0 :
            pyautogui.moveTo([1057,529])
            pyautogui.click()
        pyautogui.write(input1[i])
        pyautogui.press('enter')
    for i in range(4):
        if i == 0 :
            pyautogui.moveTo([1409,528])
            pyautogui.click()
        pyautogui.write(input2[i])
        pyautogui.press('enter')
    pyautogui.moveTo([1056,928])
    pyautogui.click()
    pyautogui.press('backspace',presses=4)
    pyautogui.write(f'{step}')
    pyautogui.moveTo(1610,491)
    pyautogui.click()


windows=pyautogui.getWindowsWithTitle('pandat')[0]
windows.activate()

# 每次开始的时候创建工作铺，选择元素。
def everystart(ternary):
    pyautogui.moveTo(x=18, y=40)
    pyautogui.click()
    pyautogui.moveTo(x=69, y=96)
    pyautogui.click()
    pyautogui.moveTo(x=1143, y=776)
    pyautogui.click()
    pyautogui.write('_'.join(ternary))
    pyautogui.moveTo(x=2062, y=938)
    pyautogui.click()
    pyautogui.moveTo([214,47])
    pyautogui.click()
    pyautogui.moveTo([208,198])
    pyautogui.click()
    for i in range(3):

        pyautogui.moveTo([1262,538])
        pyautogui.click()
        pyautogui.moveTo([1219,720])
        pyautogui.click()

    tru_lst = []
    for i in ternary:
        tru_lst.append((i, system_pos[i]))
    tru_lst.sort(key=lambda x: x[1][1], reverse=True)
    print(tru_lst)
    r_lst = []
    for j in range(len(tru_lst)):
        r_lst.append(tru_lst[j][0])
    print(r_lst)

    for i in r_lst:

        pyautogui.moveTo(system_pos[i][0],system_pos[i][1])
        pyautogui.click()
        pyautogui.moveTo([1219,647])
        pyautogui.click()


    pyautogui.moveTo(1559,537)
    pyautogui.click()
    messagebox.showinfo('请筛选相')


def caulc_point(lst):
    pyautogui.moveTo(x=484, y=78)
    pyautogui.click()
    pyautogui.moveTo(x=1305, y=535)
    pyautogui.click()
    for i in lst:
        pyautogui.write(f'{i}')
        pyautogui.press('enter')
    pyautogui.moveTo(x=1474, y=502)
    pyautogui.click()
if __name__ == '__main__':
    flag=0
    # py=pyautogui.getWindowsWithTitle('python')
    # py.minimize()
    system_pos = {'Fe': [957, 614], 'Co': [957, 580], 'Ni': [957, 651], 'Cr': [957, 598], 'Al': [957, 543]}

    ternary = Symmetry_in_turn(['Fe', 'Co', 'Ni', 'Cr', 'Al']).L_A_combination(3)
    for j in ternary[1:]:
        with open('SUPPLY/' + '_'.join(j) + '.txt', 'r') as f:
            try:
                which_ele = eval(f.readline())
            except SyntaxError:
                continue
        print(which_ele)

        if flag:
            start_ = 24
            flag = 0
        else:
            start_ = 100
            everystart(j)
        T='600'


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


        ele_pos=[i for i in ele_lst[r_lst]]



        windows.activate()
        for i in which_ele:
            i=np.array(i)
            lst=i[ele_pos].tolist()
            print(i,lst)
            caulc_point([T]+lst)
            while True:
                simulate=pyautogui.getWindowsWithTitle('simulation')
                # if len(pyautogui.getWindowsWithTitle('Pandat Error Message'))>0:
                #     with open('log/log.txt','a',encoding='utf-8') as f:
                #         f.write(f'出现错误\n参数：{input1,input2,step}\n'+"_".join(j))
                #     exit()
                sleep(0.5)
                if not simulate:
                    break
            sleep(0.5)

            if pyautogui.getWindowsWithTitle('pandat Err'):
                pyautogui.moveTo(x=1410, y=797)
                pyautogui.click()

            try:
                windows.activate()
            except Exception as e:
                print(e)
                print('窗口因莫名原因关闭。')
                exit()

        pyautogui.press(('ctrl','s'))

