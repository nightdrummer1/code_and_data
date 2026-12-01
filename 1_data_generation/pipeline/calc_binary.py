from time import sleep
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


    pyautogui.moveTo(961,539)
    pyautogui.click()
    pyautogui.moveTo([1219,647])
    pyautogui.click()

    pyautogui.moveTo(961,539)
    pyautogui.click()
    pyautogui.moveTo([1219,647])
    pyautogui.click()

    pyautogui.moveTo(961,539)
    pyautogui.click()
    pyautogui.moveTo([1219,647])
    pyautogui.click()


    pyautogui.moveTo(1559,537)
    pyautogui.click()
def get_TDB(system):
    pass
if __name__ == '__main__':
    root=Tk()
    # py=pyautogui.getWindowsWithTitle('python')
    # py.minimize()
    ternary = Symmetry_in_turn(['Fe', 'Co', 'Ni', 'Cr', 'Al']).L_A_combination(3)

    for j in ternary[ternary.index(['Al', 'Co', 'Ni']):]:
        messagebox.showinfo('体系', f'本次的体系是：{j}')
        windows.activate()
        sleep(2)
        print(j)
        get_TDB(j)
        everystart(j)
        T='800'
        for i in range(100,0,-2):
            input1=[T,f'{i}','0',f'{100-i}']
            input2=[T,'0',f'{i}',f'{100-i}']
            step=i/2
            one_caulc(input1,input2,step)
            while True:
                simulate=pyautogui.getWindowsWithTitle('simulation')
                if not simulate:
                    break
            sleep(3)
            try:
                windows.activate()
            except Exception as e:
                print(e)
                print('窗口因莫名原因关闭。')
                exit()
        pyautogui.moveTo(x=489, y=76)
        pyautogui.click()
        pyautogui.moveTo(x=1191, y=553)
        pyautogui.click()
        for i in [800,0,0,100]:
            pyautogui.write(f'{i}')
            pyautogui.press('enter')
        pyautogui.moveTo(x=1478, y=515)
        pyautogui.click()
        messagebox.showinfo("温馨提示", "操作已成功完成！")
        print('_'.join(j))
        a=input('是否继续？Y/N')
        try:
            messagebox.showinfo('注意',f"下一个体系是：{ternary[ternary.index(j)+1]},\n请核对体系名称！！！！")
            sleep(1)
        except IndexError:
            messagebox.showerror('已到达最后一个')
            exit()
        windows.activate()
        if a == 'Y':
            continue
        else:
            exit()

