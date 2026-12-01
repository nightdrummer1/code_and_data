import pyautogui



windows=pyautogui.getWindowsWithTitle('pandat')[0]
windows.activate()
import pytesseract
from PIL import Image, ImageGrab
import pyautogui
from turn_symmetry import Symmetry_in_turn


# 设置tesseract路径（如果需要）
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def find_text_position(text_to_find,region=None):
    """
    在屏幕上查找指定文本的位置

    参数:
        text_to_find: 要查找的文本
        region: 截图区域 (left, top, width, height)，不指定则为全屏
    """
    # 截取屏幕
    if region:
        screenshot = ImageGrab.grab(bbox=region)
    else:
        screenshot = ImageGrab.grab()

    # 使用OCR识别文本和位置
    data = pytesseract.image_to_data(screenshot, output_type=pytesseract.Output.DICT)

    # 查找目标文本
    found_positions = []
    for i, text in enumerate(data['text']):
        if text_to_find.lower() in text.lower():
            # 获取文本位置
            x = data['left'][i]
            y = data['top'][i]
            w = data['width'][i]
            h = data['height'][i]
            found_positions.append((x, y, w, h, text))

    return found_positions


def click_on_text(text_to_click, region=None):
    """找到文本并点击其中心位置"""
    positions = find_text_position(text_to_click, region)

    if positions:
        # 点击第一个找到的位置
        x, y, w, h, text = positions[0]
        center_x = x + w // 2
        center_y = y + h // 2

        print(f"找到文本 '{text}'，位置: ({center_x}, {center_y})")
        pyautogui.click(center_x, center_y)
        return True
    else:
        print(f"未找到文本: {text_to_click}")
        return False
if __name__ == '__main__':
    x1, y1 = 616, 345
    x2, y2 = 871, 704
    region = (x1, y1, x2 , y2)
    windows = pyautogui.getWindowsWithTitle('pandat')[0]
    windows.activate()
    system_pos = {'Fe': [642, 432], 'Co': [662, 395], 'Ni': [644, 473], 'Cr': [643, 408], 'Al': [644, 355]}
    ternary = Symmetry_in_turn(['Fe', 'Co', 'Ni', 'Cr', 'Al']).L_A_combination(3)
    for i in ternary[0]:
        click_on_text(i,region)