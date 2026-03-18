import argparse
import json
import cv2
import os

from detection import PlateDetector, detect_plate_color
from geometry import rectify_plate
from segmentation import segment_characters
from recognition import CharacterRecognizer
from split import split_char

"""Main pipeline script.
Steps: detection -> rectification -> color -> segmentation -> recognition
"""

BASE_DIR = os.path.dirname(__file__)
def abs_path(*parts):
    return os.path.abspath(os.path.join(BASE_DIR, *parts))

def run_pipeline(image_path: str,
                 detect_model: str,
                 chinese_w: str,
                 english_w: str,
                 alnum_w: str,
                 device: str = 'cpu',
                 trace: bool = False):
    # 将输入与模型路径标准化为绝对路径
    image_path = abs_path(image_path) if not os.path.isabs(image_path) else image_path
    detect_model = abs_path(detect_model) if not os.path.isabs(detect_model) else detect_model
    chinese_w = abs_path(chinese_w) if not os.path.isabs(chinese_w) else chinese_w
    english_w = abs_path(english_w) if not os.path.isabs(english_w) else english_w
    alnum_w = abs_path(alnum_w) if not os.path.isabs(alnum_w) else alnum_w

    # 1. Detect plate
    detector = PlateDetector(model_path=detect_model, device=device)
    plate_img, box, original = detector.detect(image_path)
    if plate_img is None:
        return {'success': False, 'message': '未检测到车牌'}

    # 2. Color & rectification
    plate_color = detect_plate_color(plate_img)
    rectified = rectify_plate(plate_img)
    rectified = rectify_plate(rectified)

    # 3. Segmentation
    char_images = segment_characters(rectified, plate_color)

    # 4. Recognition
    recognizer = CharacterRecognizer(chinese_w, english_w, alnum_w, device=device)
    plate_text, detail = recognizer.recognize(char_images, trace=trace)

    return {
        'success': True,
        'image': image_path,
        'detected_box': box,
        'plate_color': plate_color,
        'char_count': len(char_images),
        'plate_text': plate_text,
        'detail': detail
    }


def pipeline(image_path: str,
            detect_model: str,
            chinese_w: str,
            english_w: str,
            alnum_w: str,
            device: str = 'cpu',
            trace: bool = False):
    # 规范路径为绝对路径
    image_path = abs_path(image_path) if not os.path.isabs(image_path) else image_path
    detect_model = abs_path(detect_model) if not os.path.isabs(detect_model) else detect_model
    chinese_w = abs_path(chinese_w) if not os.path.isabs(chinese_w) else chinese_w
    english_w = abs_path(english_w) if not os.path.isabs(english_w) else english_w
    alnum_w = abs_path(alnum_w) if not os.path.isabs(alnum_w) else alnum_w
    
    # 1. Detect plate
    detector = PlateDetector(model_path=detect_model, device=device)
    plate_img, box, original = detector.detect(image_path)
    if plate_img is None:
        return {'success': False, 'message': '未检测到车牌'}

    # 2. Color & rectification
    plate_color = detect_plate_color(plate_img)
    rectified = rectify_plate(plate_img)
    # rectified = rectify_plate(rectified)

    # 3. Save rectified image for split module
    out_dir = abs_path('rectified')
    os.makedirs(out_dir, exist_ok=True)
    rectified_path = os.path.join(out_dir, 'rectified.jpg')
    ok = cv2.imwrite(rectified_path, rectified)
    if not ok or not os.path.exists(rectified_path):
        return {'success': False, 'message': f'保存矫正图失败：{rectified_path}'}
    
    # 4. OCR using split module
    result = split_char(rectified_path)

    # 5. using recognition module for detail (optional)
    char_images = segment_characters(rectified, plate_color)
    recognizer = CharacterRecognizer(chinese_w, english_w, alnum_w, device=device)
    plate_text, detail = recognizer.recognize(char_images, trace=trace)
    output = plate_text if (plate_text == result) else result
    print(plate_text == result, result, plate_text)
    return {
        'success': True,
        'rectified': rectified_path,
        'detected_box': box,
        'plate_color': plate_color,
        'plate_text': result
    }



def save_debug(rectified, char_images, out_dir='full_pipeline/output_debug'):
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, 'rectified.jpg'), rectified)
    for i, im in enumerate(char_images):
        cv2.imwrite(os.path.join(out_dir, f'char_{i}.png'), im)


def main():
    parser = argparse.ArgumentParser(description='Full License Plate Recognition Pipeline')
    parser.add_argument('--image', required=True, help='输入图片路径')
    parser.add_argument('--detect_model', default='full_pipeline/best.pt', help='检测模型路径 best.pt')
    parser.add_argument('--chinese_model', default='full_pipeline/model/chinese_char_classifier.pth', help='中文模型权重')
    parser.add_argument('--english_model', default='full_pipeline/model/english_char_classifier.pth', help='英文模型权重')
    parser.add_argument('--alnum_model', default='full_pipeline/model/char_classifier.pth', help='字母数字组合模型权重')
    parser.add_argument('--device', default='cpu', help='cuda 或 cpu')
    parser.add_argument('--trace_recognition', action='store_true', help='打印每个字符使用的模型')
    parser.add_argument('--save_debug', action='store_true', help='保存中间结果')
    args = parser.parse_args()

    result = run_pipeline(args.image,
                          args.detect_model,
                          args.chinese_model,
                          args.english_model,
                          args.alnum_model,
                          device=args.device,
                          trace=args.trace_recognition)

    if result.get('success') and args.save_debug:
        # 重新执行分割以获取图像对象供保存
        detector = PlateDetector(model_path=args.detect_model, device=args.device)
        plate_img, _, _ = detector.detect(args.image)
        rectified = rectify_plate(plate_img)
        # rectified = rectify_plate(rectified)
        char_images = segment_characters(rectified, result['plate_color'])
        save_debug(rectified, char_images)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    # main()
    result = pipeline('test_car.jpg',
                      'best.pt',
                      'model/chinese_char_classifier.pth',
                      'model/english_char_classifier.pth',
                      'model/char_classifier.pth',
                      device='cpu',
                      trace=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))
