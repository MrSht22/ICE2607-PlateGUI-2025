import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# =============================
# 1. 图像预处理函数（增强对比度与边缘）
# =============================
def preprocess_plate_image(plate_img):
    """车牌图像预处理：CLAHE + 锐化"""
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    
    # 自适应直方图均衡化（CLAHE）
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # 边缘保留滤波（降噪）
    filtered = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    # 锐化边缘（增强线条清晰度）
    kernel = np.array([[-1, -1, -1],
                       [-1, 9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(filtered, -1, kernel)
    
    return sharpened


# =============================
# 2. 直线检测函数（优化版）
# =============================
def find_lines(gray_image, sobel_thresh=40, hough_params=None, morph_ops=True, visualize=False):
    """
    优化版直线检测函数
    """
    if len(gray_image.shape) != 2:
        raise ValueError("输入必须是单通道灰度图像")

    # 1. Scharr边缘检测
    sobel_x = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
    sobel_y = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mag = np.uint8(sobel_mag * 255 / np.max(sobel_mag))

    # 2. 自适应二值化
    _, binary = cv2.threshold(sobel_mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.threshold(binary, sobel_thresh, 255, cv2.THRESH_BINARY)[1]

    # 3. 形态学闭运算（可选，避免过度连接）
    if morph_ops:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))  # 改为矩形核
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # 4. 霍夫直线检测（放宽条件）
    default_params = {
        'rho': 1,
        'theta': np.pi / 180,
        'threshold': 20,           # 降低阈值，允许更弱的线
        'minLineLength': 30,       # 允许更短的线
        'maxLineGap': 15           # 允许更大间隙
    }
    params = hough_params or default_params

    required_params = ['rho', 'theta', 'threshold', 'minLineLength', 'maxLineGap']
    if not all(p in params for p in required_params):
        raise ValueError(f"霍夫参数必须包含: {required_params}")

    lines = cv2.HoughLinesP(
        binary,
        params['rho'],
        params['theta'],
        params['threshold'],
        minLineLength=params['minLineLength'],
        maxLineGap=params['maxLineGap']
    )

    # 5. 绘制结果
    line_image = np.zeros_like(gray_image)
    line_list = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            line_length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            line_list.append((x1, y1, x2, y2))
            thickness = max(1, int(line_length / 100))
            cv2.line(line_image, (x1, y1), (x2, y2), 255, thickness)

    return line_image, line_list


# =============================
# 3. 提取最长的四条接近垂直的线
# =============================
def find_top4_longest_vertical_lines(lines, angle_threshold=50, sep=30):
    """
    找出最长的四条接近垂直的线
    """
    if not lines or len(lines) < 2:
        return [], []

    vertical_lines1 = []  # 左半部分
    vertical_lines2 = []  # 右半部分

    for line in lines:
        x1, y1, x2, y2 = line
        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
        angle = angle if angle >= 0 else angle + 180

        if abs(angle - 90) <= angle_threshold:
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            if y1 > y2:
                x1, y1, x2, y2 = x2, y2, x1, y1
            if x1 < sep:
                vertical_lines1.append((x1, y1, x2, y2, length, angle))
            else:
                vertical_lines2.append((x1, y1, x2, y2, length, angle))

    vertical_lines1.sort(key=lambda x: x[4], reverse=True)
    vertical_lines2.sort(key=lambda x: x[4], reverse=True)

    top4_line1 = [(line[0], line[1], line[2], line[3]) for line in vertical_lines1[:4]]
    top4_line2 = [(line[0], line[1], line[2], line[3]) for line in vertical_lines2[:4]]

    return top4_line1, top4_line2


# =============================
# 4. 找出最远的两条竖线（修改版）
# =============================
def top2_vertical_farthest(top4_line1, top4_line2, h, w):
    """
    使用线段中点坐标来判断最远的两条竖线
    """
    top2 = []
    if len(top4_line1) == 0 and len(top4_line2) == 0:
        return [(0,0,0,h), (w,0,w,h)]
    elif len(top4_line1) == 0:
        top2.append((0,0,0,h))
        # 使用中点x坐标排序，选择最右边的线
        top4_line2.sort(key=lambda line: (line[0] + line[2]) / 2, reverse=True)
        top2.append(top4_line2[0])
        return top2
    elif len(top4_line2) == 0:
        # 使用中点x坐标排序，选择最左边的线
        top4_line1.sort(key=lambda line: (line[0] + line[2]) / 2)
        top2.append(top4_line1[0])
        top2.append((w,0,w,h))
        return top2
    else:
        # 使用中点x坐标排序
        # 从top4_line1选择最左边的线（中点x坐标最小）
        top4_line1.sort(key=lambda line: (line[0] + line[2]) / 2)
        # 从top4_line2选择最右边的线（中点x坐标最大）
        top4_line2.sort(key=lambda line: (line[0] + line[2]) / 2, reverse=True)
        
        top2.append(top4_line1[0])
        top2.append(top4_line2[0])
        return top2
    

# =============================
# 4.5. 检查并替换边缘线（新增函数）
# =============================
def adjust_edge_lines_if_needed(final_lines, image_width, threshold_ratio=1/6):
    """
    检查最左边和最右边的线是否距离图像边缘过远，如果是则替换为边缘线
    
    参数:
    final_lines: 包含两条线的列表 [(x1,y1,x2,y2), (x3,y3,x4,y4)]
    image_width: 图像宽度
    threshold_ratio: 距离阈值比例，默认为1/6
    
    返回:
    调整后的线列表
    """
    adjusted_lines = final_lines.copy()
    threshold_distance = image_width * threshold_ratio
    
    if len(final_lines) >= 2:
        # 获取最左边的线（索引0）和最右边的线（索引1）
        left_line = final_lines[0]
        right_line = final_lines[1]
        
        # 计算左边线的中点x坐标
        left_mid_x = (left_line[0] + left_line[2]) / 2
        # 计算右边线的中点x坐标
        right_mid_x = (right_line[0] + right_line[2]) / 2
        
        # 检查左边线是否距离左边缘过远
        if left_mid_x > threshold_distance:
            # 替换为左边缘线
            adjusted_lines[0] = (0, 0, 0, 100)  # 使用固定高度，可根据需要调整
            
        # 检查右边线是否距离右边缘过远
        if (image_width - right_mid_x) > threshold_distance:
            # 替换为右边缘线
            adjusted_lines[1] = (image_width, 0, image_width, 100)  # 使用固定高度，可根据需要调整
            
    return adjusted_lines

def func_line(side):
    return [((x[0]-x[2])/(x[1]-x[3]),-(x[0]*x[3]-x[1]*x[2])/(x[1]-x[3])) for x in side]

def transform_to_rectangle(original_img, func_line, H=100, W=300):
    # 提取原始4个角点
    x1_top = func_line[0][1]
    y1_top = 0
    x2_top = func_line[1][1]
    y2_top = 0
    y1_bottom = original_img.shape[0]
    x1_bottom = func_line[0][0]*y1_bottom + x1_top
    y2_bottom = original_img.shape[0]
    x2_bottom = func_line[1][0]*y2_bottom + x2_top

    src_points = np.array([
        [x1_top, y1_top],      # 左上
        [x2_top, y2_top],      # 右上
        [x2_bottom, y2_bottom],# 右下
        [x1_bottom, y1_bottom] # 左下
    ], dtype=np.float32)

    # 定义目标4个角点
    dst_points = np.array([
        [0, 0],    # 左上
        [W, 0],    # 右上
        [W, H],    # 右下
        [0, H]     # 左下
    ], dtype=np.float32)

    # 计算透视变换矩阵
    M = cv2.getPerspectiveTransform(src_points, dst_points)

    # 执行变换
    transformed_img = cv2.warpPerspective(original_img, M, (W, H))

    return transformed_img

def vertical_transform(image_path):
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("请确保 '1.jpg' 存在于当前目录")

    # 预处理
    processed = preprocess_plate_image(img)

    # 检测直线（关键参数调整）
    hough_params = {
        'rho': 1,
        'theta': np.pi / 180,
        'threshold': 20,
        'minLineLength': 30,
        'maxLineGap': 15
    }

    result_img, lines = find_lines(processed, sobel_thresh=40, hough_params=hough_params, morph_ops=True)


    # 获取图像尺寸
    h, w = processed.shape

    # 提取竖线（左右分组）
    top4_line1_v, top4_line2_v = find_top4_longest_vertical_lines(lines, angle_threshold=50, sep=w//2)
    side_v = top2_vertical_farthest(top4_line1_v, top4_line2_v, h, w)
    
    # 新增：检查并调整边缘线
    side_v = adjust_edge_lines_if_needed(side_v, w, threshold_ratio=1/6)

    func_side_v = func_line(side_v)
    transformed_img = transform_to_rectangle(img, func_side_v, H=100, W=300)


    save_folder = "vertical_transformed_output"  # 单独的保存文件夹名
    base_name = "transform"  # 文件名前缀（比如"transform"）
    file_ext = "jpg"  # 文件格式

    # 1. 自动创建保存文件夹（不存在则创建）
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # 2. 检测已有文件，获取下一个序号
    existing_files = os.listdir(save_folder)
    max_num = 0
    for file in existing_files:
        # 匹配 "transformX.jpg" 格式的文件
        if file.startswith(base_name) and file.endswith(f".{file_ext}"):
            try:
                # 提取序号（比如"transform1.jpg" → 1）
                num = int(file[len(base_name):-len(f".{file_ext}")])
                if num > max_num:
                    max_num = num
            except ValueError:
                continue  # 非数字序号的文件跳过

    # 3. 生成下一个文件名（比如max_num=2 → "transform3.jpg"）
    next_num = max_num + 1
    save_filename = f"{base_name}{next_num}.{file_ext}"
    save_path = os.path.join(save_folder, save_filename)


    # 2. 自动创建保存文件夹（不存在则创建）
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
        print(f"已创建保存文件夹: {save_folder}")

    # 3. 拼接相对路径（当前目录/保存文件夹/文件名）
    save_path = os.path.join(save_folder, save_filename)

    # 4. 保存图像
    cv2.imwrite(save_path, transformed_img)

    cv2.waitKey(0)  # 按任意键关闭窗口
    cv2.destroyAllWindows() 
    return save_path

    