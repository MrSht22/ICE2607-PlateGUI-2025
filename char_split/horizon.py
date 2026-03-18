import cv2
import numpy as np
import matplotlib.pyplot as plt3
import os

def find_lines(gray_image, 
               sobel_thresh=60,
               hough_params={'rho':1, 'theta':np.pi/180, 'threshold':50, 
                            'minLineLength':50, 'maxLineGap':10},
               morph_ops=True,
               visualize=False):
    """
    优化版直线检测函数
    
    参数:
        gray_image: 输入灰度图像 (单通道)
        sobel_thresh: Sobel二值化阈值 (0-255)
        hough_params: 霍夫变换参数字典
        morph_ops: 是否进行形态学操作
        visualize: 是否显示处理过程
        
    返回:
        line_image: 绘制直线的二值图像
        lines: 直线端点坐标列表 [(x1,y1,x2,y2), ...]
    """
    
    # 输入验证
    if len(gray_image.shape) != 2:
        raise ValueError("输入必须是单通道灰度图像")
    
    # 1. Sobel边缘检测 (改用Scharr算子提高精度)
    sobel_x = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
    sobel_y = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mag = np.uint8(sobel_mag * 255 / np.max(sobel_mag))

    # 2. 自适应二值化 (改用大津法自动确定阈值)
    _, binary = cv2.threshold(sobel_mag, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    binary = cv2.threshold(binary, sobel_thresh, 255, cv2.THRESH_BINARY)[1]

    # 3. 形态学处理 (改进内核形状)
    if morph_ops:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # 4. 霍夫直线检测 (增加参数校验)
    required_params = ['rho', 'theta', 'threshold', 'minLineLength', 'maxLineGap']
    if not all(p in hough_params for p in required_params):
        raise ValueError(f"霍夫参数必须包含: {required_params}")
    
    lines = cv2.HoughLinesP(
        binary,
        hough_params['rho'],
        hough_params['theta'],
        hough_params['threshold'],
        minLineLength=hough_params['minLineLength'],
        maxLineGap=hough_params['maxLineGap']
    )

    # 5. 绘制结果 (增加线宽自适应)
    line_image = np.zeros_like(gray_image)
    line_list = []
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            line_length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            line_list.append((x1, y1, x2, y2))
            
            # 线宽根据线段长度自适应
            thickness = max(1, int(line_length / 100))
            cv2.line(line_image, (x1,y1), (x2,y2), 255, thickness)


    return line_image, line_list

def find_top4_longest_horizontal_lines(lines, angle_threshold=50, sep = 30):
    """
    找出最长的四条接近水平的线
    
    参数:
        lines: 直线列表 [(x1,y1,x2,y2), ...]
        angle_threshold: 允许的水平角度偏差(度)
        
    返回:
        top4_lines: 长度最长的4条水平线 [ (x1,y1,x2,y2,length), ... ]
                   按长度降序排列，不足4条时返回实际数量
    """
    if not lines or len(lines) < 2:
        return [], []
    
    # 1. 过滤接近水平的线并计算长度
    horizontal_lines1 = []
    horizontal_lines2 = []
    for line in lines:
        x1, y1, x2, y2 = line
        angle = np.arctan2(y2-y1, x2-x1) * 180 / np.pi
        angle = angle if angle >= 0 else angle + 180  # 转换到0-180度范围
        
        # 检查是否接近水平
        if abs(angle - 0) <= angle_threshold or abs(angle - 180) <= angle_threshold:
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            # 标准化线段方向(统一从左到右)
            if x1 > x2:
                x1, y1, x2, y2 = x2, y2, x1, y1
            # 根据y1坐标分组
            if y1 < sep:  # 上半部分
                horizontal_lines1.append((x1, y1, x2, y2, length, angle))
            else:         # 下半部分
                horizontal_lines2.append((x1, y1, x2, y2, length, angle))
    
    top4_up = []
    top4_down = []
     # 2. 按长度降序排序
     # 3. 返回前4条（或更少）
    if len(horizontal_lines1) == 0 & len(horizontal_lines2) == 0:
        return top4_up, top4_down
    elif len(horizontal_lines1) == 0:
        horizontal_lines2.sort(key=lambda x: x[4], reverse=True)
        top4_line2 = horizontal_lines2[:4]
        top4_down = [ (line[0], line[1], line[2], line[3]) for line in top4_line2 ]
    elif len(horizontal_lines2) == 0:
        horizontal_lines1.sort(key=lambda x: x[4], reverse=True)
        top4_line1 = horizontal_lines1[:4]
        top4_up = [ (line[0], line[1], line[2], line[3]) for line in top4_line1 ]
    else:
        horizontal_lines1.sort(key=lambda x: x[4], reverse=True)
        horizontal_lines2.sort(key=lambda x: x[4], reverse=True)
        top4_line1 = horizontal_lines1[:4]
        top4_line2 = horizontal_lines2[:4]
        top4_up, top4_down = [ (line[0], line[1], line[2], line[3]) for line in top4_line1 ], [ (line[0], line[1], line[2], line[3]) for line in top4_line2 ]

    return  top4_up, top4_down # 去掉长度和角度信息

def top2_farthest(top4_line1, top4_line2, h, w):
    top2 = []
    if len(top4_line1) == 0 and len(top4_line2) == 0:
        return [(0,0,w,0),(0,h,w,h)]
    elif len(top4_line1) == 0:
        top2.append((0,0,w,0))
        top4_line2.sort(key=lambda x: (x[0]*x[3]-x[1]*x[2])/(x[0]-x[2]))
        top2.append(top4_line2[-1])
        return top2
    elif len(top4_line2) == 0:
        top4_line1.sort(key=lambda x: (x[0]*x[3]-x[1]*x[2])/(x[0]-x[2]))
        top2.append(top4_line1[0])
        top2.append((0,h,w,h))
        return top2
    else:
        top4_line1.sort(key=lambda x: (x[0]*x[3]-x[1]*x[2])/(x[0]-x[2]))
        top4_line2.sort(key=lambda x: (x[0]*x[3]-x[1]*x[2])/(x[0]-x[2]))
        top2.append(top4_line1[0])
        top2.append(top4_line2[-1])
        return top2

def func_line(side):
    return [((x[1]-x[3])/(x[0]-x[2]),(x[0]*x[3]-x[1]*x[2])/(x[0]-x[2])) for x in side]

def transform_to_rectangle(original_img, func_line, H=100, W=300):
    # 提取原始4个角点
    x1_top = 0
    y1_top = func_line[0][1]
    x2_top = original_img.shape[1]
    y2_top = func_line[0][0]*x2_top + y1_top
    x1_bottom = 0
    y1_bottom = func_line[1][1]
    x2_bottom = original_img.shape[1]
    y2_bottom = func_line[1][0]*x2_bottom + y1_bottom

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


def horizon_transform(image_path):
    # 读取图像
    img0 = cv2.imread(image_path)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # 使用示例
    params = {
        'rho': 1,
        'theta': np.pi/180,
        'threshold': 60,
        'minLineLength': 80,
        'maxLineGap': 5
    }

    # 检测直线
    result_img, lines = find_lines(img, 
                                sobel_thresh=50,
                                hough_params=params,
                                morph_ops=True,
                                visualize=False)


    # 提取上半部分和下半部分四条最长的横线
    h,w = img.shape
    top4_line1, top4_line2 = find_top4_longest_horizontal_lines(
        lines, 
        angle_threshold=50,
        sep = h/2
    )

    # 提取距离最大的两条横线
    side = top2_farthest(top4_line1, top4_line2, h, w)
    func = func_line(side)
    transformed_img = transform_to_rectangle(img0, func, H=100, W=300)

    for i in range(1):
        transformed_img_gray = cv2.cvtColor(transformed_img, cv2.COLOR_BGR2GRAY)
        result_img2, lines2 = find_lines(transformed_img_gray, 
                                    sobel_thresh=50,
                                    hough_params=params,
                                    morph_ops=True,
                                    visualize=False)
        top4_line21, top4_line22 = find_top4_longest_horizontal_lines(
            lines2, 
            angle_threshold=50,
            sep = 50
        )
        side2 = top2_farthest(top4_line21, top4_line22, 100, 300)
        #side2[0] = (0,0,300,0)
        func2 = func_line(side2)
        transformed_img2 = transform_to_rectangle(transformed_img, func2, H=100, W=300)
        transformed_img = transformed_img2

    save_folder = "horizon_transformed_output"  # 单独的保存文件夹名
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