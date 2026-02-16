import sys
import os
# tessdata_dir = os.path.expanduser('/home/lm2/projects/ET/tools/tesseract/tessdata_custom')
# os.environ['TESSDATA_PREFIX'] = tessdata_dir

import cv2
import numpy as np
import pytesseract
pytesseract.pytesseract.tesseract_cmd = "/usr/bin/tesseract"  # 根据你的系统路径修改
import time
from typing import Union
import math
# import resource

# tesseract_exe_path = os.path.expanduser('/home/lm2/projects/ET/tools/tesseract/local/bin/tesseract')
# pytesseract.pytesseract.tesseract_cmd = tesseract_exe_path

# DEBUG_DIR= "./demo/debug_dir"

def find_number_bboxes(image_path: str, debug: bool = False) -> list:
    """
    Args:
        image_path (str)
    Returns:
        list: {'number': str, 'bbox': [x, y, w, h]}
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"错误：无法读取图片，请检查路径：{image_path}")
            return []
        h, w, _ = image.shape
        if debug:
            print(f"图片加载成功，尺寸：{w}x{h}")
    except Exception as e:
        print(f"加载图片时发生错误：{e}")
        return []

    # 转换到HSV、设定阈值、创建掩码
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 60]) # 60
    black_mask = cv2.inRange(hsv_image, lower_black, upper_black)
    
    # 去除噪点
    kernel = np.ones((3,3), np.uint8)
    black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 查找轮廓
    contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if debug:
        print(f"初步找到 {len(contours)} 个黑色区域的轮廓。开始进行筛选...")

    # 筛选
    results = []
    min_area = 50  # 最小面积，过滤掉噪点
    max_area = 4000 # 最大面积，过滤掉电脑等大型物体
    for i, contour in enumerate(contours):
        # 按面积
        area = cv2.contourArea(contour)
        if not (min_area < area < max_area):
            continue

        x, y, w, h = cv2.boundingRect(contour)
        # 按形状
        aspect_ratio = w / float(h)
        if not (0.5 < aspect_ratio < 3):
            continue
        solidity = area / float(w * h)
        if solidity < 0.9:
            continue
        
        if debug:
            print(f"轮廓 {i} 通过面积和形状筛选，准备进行OCR终审...")

        roi = image[y:y+h, x:x+w]
        if debug:
            cv2.imwrite(f'{DEBUG_DIR}debug_{i}_01_roi_original.png', roi)

        # 预处理
        roi_large = cv2.resize(roi, (w*4, h*4), interpolation=cv2.INTER_CUBIC)
        roi_gray = cv2.cvtColor(roi_large, cv2.COLOR_BGR2GRAY)
        if debug:
            cv2.imwrite(f'{DEBUG_DIR}debug_{i}_02_roi_gray.png', roi_gray)
        _, roi_binary_inv = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        if debug:
            cv2.imwrite(f'{DEBUG_DIR}debug_{i}_04_roi_binary_inv.png', roi_binary_inv)

        roi_to_process = roi_binary_inv
        custom_config = r'--oem 3 --psm 10 -c tessedit_char_whitelist=0123456789'
        text = pytesseract.image_to_string(roi_to_process, config=custom_config).strip()
            
        if text.isdigit():
            if debug:
                print(f"  轮廓 {i} OCR识别成功，数字: '{text}'，bbox: {[x, y, w, h]}")
            results.append({
                'number': text,
                'bbox': [x, y, w, h]
            })
        else:
            if debug:
                print(f"  轮廓 {i} 最终识别文本为'{text}'，最终排除。")
            
    return results

def find_and_mark_numbers(target_number:int, image_path: str, debug: bool = False) -> str:
    found_numbers = find_number_bboxes(image_path, debug)
    if not found_numbers:
        print("未在图中找到符合条件的数字序号。")
        return ""
    target_found_numbers = [item for item in found_numbers if item['number'] == str(target_number)]
    if not target_found_numbers:
        print(f"未找到序号 {target_number}。")
        return ""

    image = cv2.imread(image_path)
    for item in target_found_numbers:
        x, y, w, h = item['bbox']
        cv2.circle(image, (x + w // 2, y + h // 2), max(w, h) // 2, (0, 0, 255), 2)

    # output_dir = os.path.join(os.path.dirname(image_path), 'marked_images')
    # if not os.path.exists(output_dir):
    #     os.makedirs(output_dir)
    # output_image_path = os.path.join(output_dir, f'{os.path.basename(image_path).split(".")[0]}_marked_{target_number}.png')
    # cv2.imwrite(output_image_path, image)
    # print(f"找到序号{target_number}，结果图像已保存到：{output_image_path}")
    return image


def find_and_mark_prediction_and_answer(extracted_answer: str, gt_answer: str, image_path: str, check_nearby: bool = True, debug: bool = False):
    """
    修改后的版本：
    1. 顶部始终显示文本。
    2. 独立判断：只要预测值或真值其中一个是数字，就尝试在图上圈出。
    3. 正确性判断兼容：字符串完全匹配或数字邻近匹配。
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误：无法读取图片 {image_path}")
        return None, False

    h, w, _ = image.shape
    is_correct = False
    
    # --- 1. 顶部文本显示 (始终执行) ---
    cv2.rectangle(image, (0, 0), (w, 80), (255, 255, 255), -1)
    text_info = f"Pred: {extracted_answer} | GT: {gt_answer}"
    cv2.putText(image, text_info, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    # --- 2. 核心圈选逻辑 (只要出现数字就执行) ---
    is_pred_digit = extracted_answer.isdigit()
    is_gt_digit = gt_answer.isdigit()

    if is_pred_digit or is_gt_digit:
        # 只要其中一个是数字，就需要扫描全图的数字 BBox
        found_numbers = find_number_bboxes(image_path, debug)
        
        # 预测值是数字 -> 圈红色
        if is_pred_digit:
            pred_items = [it for it in found_numbers if it['number'] == extracted_answer]
            for it in pred_items:
                x, y, w_box, h_box = it['bbox']
                cv2.circle(image, (x + w_box // 2, y + h_box // 2), max(w_box, h_box) // 2, (0, 0, 255), 3)
        
        # 真值是数字 -> 圈绿色
        if is_gt_digit:
            gt_items = [it for it in found_numbers if it['number'] == gt_answer]
            for it in gt_items:
                x, y, w_box, h_box = it['bbox']
                cv2.circle(image, (x + w_box // 2, y + h_box // 2), max(w_box, h_box) // 2 + 5, (0, 255, 0), 2)

    # --- 3. 判定逻辑 ---
    # 情况 A: 字符串完全匹配 (动作对动作，或数字完全一致)
    if extracted_answer.strip().lower() == gt_answer.strip().lower():
        is_correct = True
    # 情况 B: 都是数字，虽然不完全一致，但属于邻近数字
    elif is_pred_digit and is_gt_digit and check_nearby:
        nearby_res = find_target_number_with_nearby(image_path, gt_answer)
        if nearby_res['target_found']:
            nearby_list = [n['number'] for n in nearby_res['nearby_numbers']]
            if extracted_answer in nearby_list:
                is_correct = True

    # --- 4. 结果可视化 ---
    status_text = "CORRECT" if is_correct else "WRONG"
    status_color = (0, 255, 0) if is_correct else (0, 0, 255)
    cv2.putText(image, status_text, (w - 250, 50), cv2.FONT_HERSHEY_DUPLEX, 1.2, status_color, 2)

    return image, is_correct


def find_target_number_with_nearby(image_path: str, target_number: Union[str, int], neighbor_distance: int = 165):
    """
    查找指定数字的边界框，并按像素距离返回该数字一定范围内的数字。
    Args:
        image_path (str): 输入图片的路径
        target_number (int or str): 要查找的目标数字，可以是字符串或整数
        neighbor_distance (int): 像素距离阈值，默认为165像素 
    Returns:
        dict: 包含以下键的字典：
            - 'target_found' (bool): 是否找到目标数字
            - 'target_bbox' (list or None): 目标数字的边界框 [x, y, w, h]，未找到时为None
            - 'nearby_numbers' (list): 距离目标数字在neighbor_distance范围内的其他数字列表，
                                      每个元素格式为 {'number': str, 'bbox': [x, y, w, h], 'distance': float}
            - 'error_message' (str or None): 错误信息，无错误时为None
    """
    if isinstance(target_number, int):
        target_number = str(target_number)
        
    try:
        all_numbers = find_number_bboxes(image_path)
        
        if not all_numbers:
            return {
                'target_found': False,
                'target_bbox': None,
                'nearby_numbers': [],
                'error_message': '图片中未找到任何数字'
            }
        
        target_bbox = None
        target_center = None
        
        for item in all_numbers:
            if item['number'] == target_number:
                target_bbox = item['bbox']
                x, y, w, h = target_bbox
                target_center = (x + w/2, y + h/2)
                break
        
        if target_bbox is None:
            return {
                'target_found': False,
                'target_bbox': None,
                'nearby_numbers': [],
                'error_message': f'未找到目标数字 "{target_number}"'
            }
        
        nearby_numbers = []
        
        for item in all_numbers:
            if item['number'] != target_number:
                x, y, w, h = item['bbox']
                current_center = (x + w/2, y + h/2)
                
                if abs(current_center[0] - target_center[0]) > neighbor_distance or abs(current_center[1] - target_center[1]) > neighbor_distance:
                    continue
                
                distance = math.sqrt(
                    (current_center[0] - target_center[0])**2 + 
                    (current_center[1] - target_center[1])**2
                )
                
                if distance <= neighbor_distance:
                    nearby_numbers.append({
                        'number': item['number'],
                        'bbox': item['bbox'],
                        'distance': round(distance, 2)
                    })
        
        nearby_numbers.sort(key=lambda x: x['distance'])
        
        return {
            'target_found': True,
            'target_bbox': target_bbox,
            'nearby_numbers': nearby_numbers,
            'error_message': None
        }
        
    except Exception as e:
        return {
            'target_found': False,
            'target_bbox': None,
            'nearby_numbers': [],
            'error_message': f'处理过程中发生错误: {str(e)}'
        }


if __name__ == "__main__":
    # image_file_path = './demo/demoimage.png'
    # start_time = time.time()
    # marked_image_path = find_and_mark_numbers(5, image_file_path, debug=False)
    # end_time = time.time()
    # print(f"marked_image_path:{marked_image_path}, time:{end_time - start_time:.2f} 秒")

    image_file_path = './demo/look_at_obj_in_light-AlarmClock-None-DeskLamp-301_trial_T20190907_174157_650656_000000002_marked_var0.png'
    start_time = time.time()
    test_result = find_target_number_with_nearby(image_file_path, "48", neighbor_distance=120)
    end_time = time.time()
    print(f"time:{end_time - start_time:.2f} 秒")
    target_found = test_result['target_found']
    nearby_numbers = [i['number'] for i in test_result['nearby_numbers']]
    error_message = test_result['error_message']
    print(f"target_found:{target_found}, nearby_numbers:{nearby_numbers}, error_message:{error_message}")

    


    # peak_memory_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # peak_memory_mb = peak_memory_kb / 1024
    # print(f"{peak_memory_mb:.2f} MB")