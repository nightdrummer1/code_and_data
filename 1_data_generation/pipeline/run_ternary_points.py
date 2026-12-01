from time import sleep
import os
import pyautogui
import time
from turn_symmetry import Symmetry_in_turn
from tkinter import messagebox
from tkinter import Tk


pyautogui.FAILSAFE = True
windows=pyautogui.getWindowsWithTitle('pandat')[0]
windows.activate()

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
    sleep(1)
    # 接下来把相给选到只剩一个
    # pyautogui.moveTo([214, 47])
    # pyautogui.click()
    # pyautogui.moveTo(x=245, y=227)
    # pyautogui.click()
    # pyautogui.moveTo(x=1421, y=539)
    # pyautogui.click()
    # pyautogui.moveTo(x=888, y=595)
    # pyautogui.click()
    # pyautogui.moveTo(x=1345, y=710)
    # pyautogui.click()
    # pyautogui.moveTo(x=1091, y=710)
    # pyautogui.click()
    # pyautogui.moveTo(x=1657, y=508)
    # pyautogui.click()


def get_TDB(system):
    pass
if __name__ == '__main__':
    root=Tk()
    # py=pyautogui.getWindowsWithTitle('python')
    # py.minimize()
    system_pos = {'Fe': [957, 614], 'Co': [957, 580], 'Ni': [957, 651], 'Cr': [957, 598], 'Al': [957, 543]}
    ternary = Symmetry_in_turn(['Fe', 'Co', 'Ni', 'Cr', 'Al']).L_A_combination(3)
    print(ternary)
    for j in ternary:
        print(j)
        get_TDB(j)
        everystart(j)

        windows.activate()
        T='800'
        for i in range(100,0,-2):
            input1=[T,f'{i}','0',f'{100-i}']
            input2=[T,'0',f'{i}',f'{100-i}']
            step=i/2
            one_caulc(input1,input2,step)
            while True:
                simulate = pyautogui.getWindowsWithTitle('simulatio')
                sleep(1)
                if not simulate:
                    break
            sleep(0.5)
            if pyautogui.getWindowsWithTitle('pandat Err'):
                pyautogui.moveTo(x=1410, y=797)
                pyautogui.click()
            sleep(0.5)
            try:
                windows.activate()
            except Exception as e:
                print(e)
                print('窗口因莫名原因关闭。')
                with open('break_points.txt', 'w') as f:
                    f.write(f'{{\'the_system\':{j},\'the_times\':{i}}}')
                exit()
        pyautogui.moveTo(x=484, y=78)
        pyautogui.click()
        pyautogui.moveTo(x=1305, y=535)
        pyautogui.click()
        for i in [T,0,0,100]:
            pyautogui.write(f'{i}')
            pyautogui.press('enter')
        pyautogui.moveTo(x=1474, y=502)
        pyautogui.click()
        while True:
            simulate = pyautogui.getWindowsWithTitle('simulation')
            if not simulate:
                break
        sleep(3)
        pyautogui.press(('ctrl','s'))
    if os.path.exists('break_points.txt'):
        os.remove(os.path.abspath('break_points.txt'))
