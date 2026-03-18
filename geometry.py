import cv2
import numpy as np
import os
import sys
import importlib.util

"""Geometry transforms: use original horizon.py & vertical.py logic on in-memory images.
Return rectified plate image (100x300).
"""

TARGET_H, TARGET_W = 100, 300


def _load_module(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块: {module_name} ({file_path})")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _base_dir():
    # 当以 PyInstaller 可执行文件运行时，资源会位于 _MEIPASS 临时目录
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        return meipass
    # 正常运行时，使用当前模块所在目录
    return os.path.dirname(__file__)

# Resolve module paths within current project folder
_root = _base_dir()
_horizon_path = os.path.join(_root, 'char_split', 'horizon.py')
_vertical_path = os.path.join(_root, 'char_split', 'vertical.py')

_horizon = _load_module('horizon_orig', _horizon_path)
_vertical = _load_module('vertical_orig', _vertical_path)


def horizon_transform(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    params = {
        'rho': 1,
        'theta': np.pi/180,
        'threshold': 60,
        'minLineLength': 80,
        'maxLineGap': 5
    }
    # 使用原始逻辑检测直线
    _, lines = _horizon.find_lines(gray, sobel_thresh=50, hough_params=params, morph_ops=True, visualize=False)
    h, w = gray.shape
    top4_up, top4_down = _horizon.find_top4_longest_horizontal_lines(lines, angle_threshold=50, sep=h/2)
    side = _horizon.top2_farthest(top4_up, top4_down, h, w)
    func = _horizon.func_line(side)
    transformed = _horizon.transform_to_rectangle(img_bgr, func, H=TARGET_H, W=TARGET_W)

    # 再进行一次细化迭代（与原脚本一致）
    transformed_gray = cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY)
    _, lines2 = _horizon.find_lines(transformed_gray, sobel_thresh=50, hough_params=params, morph_ops=True, visualize=False)
    top4_up2, top4_down2 = _horizon.find_top4_longest_horizontal_lines(lines2, angle_threshold=50, sep=TARGET_H/2)
    side2 = _horizon.top2_farthest(top4_up2, top4_down2, TARGET_H, TARGET_W)
    func2 = _horizon.func_line(side2)
    transformed2 = _horizon.transform_to_rectangle(transformed, func2, H=TARGET_H, W=TARGET_W)
    return transformed2


def vertical_transform(img_bgr):
    # 预处理 + 检测直线（使用原始参数）
    processed = _vertical.preprocess_plate_image(img_bgr)
    hough_params = {
        'rho': 1,
        'theta': np.pi/180,
        'threshold': 20,
        'minLineLength': 30,
        'maxLineGap': 15
    }
    _, lines = _vertical.find_lines(processed, sobel_thresh=40, hough_params=hough_params, morph_ops=True)
    h, w = processed.shape
    top4_l, top4_r = _vertical.find_top4_longest_vertical_lines(lines, angle_threshold=50, sep=w//2)
    side_v = _vertical.top2_vertical_farthest(top4_l, top4_r, h, w)
    side_v = _vertical.adjust_edge_lines_if_needed(side_v, w, threshold_ratio=1/6)
    func_v = _vertical.func_line(side_v)
    transformed = _vertical.transform_to_rectangle(img_bgr, func_v, H=TARGET_H, W=TARGET_W)
    return transformed


def rectify_plate(img_bgr):
    # 先水平矫正，再垂直矫正
    step1 = horizon_transform(img_bgr)
    step2 = vertical_transform(step1)
    return step2
