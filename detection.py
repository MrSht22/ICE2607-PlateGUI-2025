import os
import cv2
from ultralytics import YOLO
import numpy as np

"""Detection module: uses a trained YOLO model (best.pt) to find and crop plate."""

DEFAULT_DETECTION_MODEL = os.path.join('full_pipeline', 'best.pt')  # default within this folder

class PlateDetector:
    def __init__(self, model_path: str = None, device: str = 'cuda'):
        path = model_path or DEFAULT_DETECTION_MODEL
        if not os.path.exists(path):
            raise FileNotFoundError(f"未找到检测模型: {path}")
        self.model = YOLO(path)
        self.device = device

    def detect(self, image_path: str, conf_threshold: float = 0.5):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        results = self.model(img, verbose=False, device=self.device)
        best_box = None
        best_conf = 0.0
        for box in results[0].boxes:
            conf = float(box.conf)
            if conf >= conf_threshold and conf > best_conf:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                best_box = (x1, y1, x2, y2)
                best_conf = conf
        if best_box is None:
            return None, None, img
        x1, y1, x2, y2 = best_box
        crop = img[y1:y2, x1:x2]
        return crop, best_box, img


def detect_plate_color(plate_img):
    """HSV颜色判定蓝/绿/未知"""
    hsv = cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([90, 70, 40]); upper_blue = np.array([130, 255, 255])
    lower_green = np.array([35, 70, 40]); upper_green = np.array([85, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    blue_ratio = np.sum(mask_blue == 255) / (plate_img.shape[0] * plate_img.shape[1])
    green_ratio = np.sum(mask_green == 255) / (plate_img.shape[0] * plate_img.shape[1])
    if max(blue_ratio, green_ratio) < 0.08:
        return 'unknown'
    return 'blue' if blue_ratio >= green_ratio else 'green'
