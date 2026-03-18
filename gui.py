import os
import sys
import atexit
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
from PIL import Image, ImageTk

# 将脚本目录加入路径，确保本地模块可导入
BASE_DIR = os.path.dirname(__file__)
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from main import pipeline, abs_path  # 复用现有管线

COLOR_MAP_EN_ZH = {
    'blue': '蓝色',
    'yellow': '黄色',
    'green': '绿色',
    'white': '白色',
    'black': '黑色',
    'unknown': '未知'
}

DEFAULTS = {
    'detect_model': abs_path('best.pt'),
    'chinese_w': abs_path('model/chinese_char_classifier.pth'),
    'english_w': abs_path('model/english_char_classifier.pth'),
    'alnum_w': abs_path('model/char_classifier.pth'),
    'device': 'cpu'
}

def _apply_top_conference_theme(root: tk.Tk):
    """浅色科研配色（参考 Seaborn/ColorBrewer），现代 ttk 风格。"""
    # 浅色：米白背景、浅灰面板、青绿/橙强调、深灰文字
    palette = {
        'bg': '#f8fafc',        # 极浅背景 (slate-50)
        'panel': '#e5e7eb',     # 面板浅灰 (gray-200)
        'accent': '#0ea5e9',    # 天蓝 (sky-500)
        'accent2': '#f59e0b',   # 橙 (amber-500)
        'text': '#0f172a',      # 深文本 (slate-900)
        'muted': '#334155'      # 次要文本 (slate-700)
    }

    root.configure(bg=palette['bg'])

    style = ttk.Style()
    try:
        style.theme_use('clam')
    except tk.TclError:
        pass

    # 全局字体
    root.option_add('*Font', ('Segoe UI', 10))

    # 基本部件样式
    style.configure('TFrame', background=palette['bg'])
    style.configure('Card.TLabelframe', background=palette['panel'], foreground=palette['text'])
    style.configure('Card.TLabelframe.Label', background=palette['panel'], foreground=palette['text'])
    style.configure('TLabel', background=palette['bg'], foreground=palette['text'])
    style.configure('Muted.TLabel', background=palette['bg'], foreground=palette['muted'])
    style.configure('Accent.TButton', foreground='white', background=palette['accent'])
    style.map('Accent.TButton', background=[('active', '#0284c7')])
    style.configure('Secondary.TButton', foreground='white', background=palette['accent2'])
    style.map('Secondary.TButton', background=[('active', '#d97706')])
    style.configure('TEntry', fieldbackground='white', foreground=palette['text'])

    # 大号标签样式（用于颜色与车牌号）
    style.configure('Big.TLabel', background=palette['panel'], foreground=palette['text'], font=('Segoe UI', 14, 'bold'))
    style.configure('Medium.TLabel', background=palette['panel'], foreground=palette['muted'], font=('Segoe UI', 12))

    return palette


class LicensePlateGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title('车牌识别 GUI')
        self.root.geometry('1000x640')
        self.root.resizable(True, True)

        # 应用主题
        self.palette = _apply_top_conference_theme(root)

        # 路径与结果状态
        self.image_path = None
        self.result = None
        self.tk_img_original = None
        self.tk_img_rectified = None
        self.last_rectified_path = None

        # 顶部：选择图片与识别按钮
        top_frame = ttk.Frame(root, padding=10)
        top_frame.pack(fill=tk.X)

        self.path_var = tk.StringVar()
        ttk.Label(top_frame, text='图片路径:').pack(side=tk.LEFT)
        self.path_entry = ttk.Entry(top_frame, textvariable=self.path_var, width=70)
        self.path_entry.pack(side=tk.LEFT, padx=8)
        ttk.Button(top_frame, text='浏览…', style='Secondary.TButton', command=self.browse_image).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text='识别', style='Accent.TButton', command=self.run_recognition).pack(side=tk.LEFT, padx=4)

        # 中部：原图与矫正后的车牌图
        middle_frame = ttk.Frame(root, padding=10)
        middle_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.LabelFrame(middle_frame, text='原始图片', style='Card.TLabelframe')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6)
        right_frame = ttk.LabelFrame(middle_frame, text='识别结果展示', style='Card.TLabelframe')
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6)

        self.canvas_original = tk.Canvas(left_frame, background=self.palette['panel'], highlightthickness=0)
        self.canvas_original.pack(fill=tk.BOTH, expand=True)
        # 右侧分三部分：上-裁剪车牌图，中-颜色，大字体；下-车牌号，大字体
        right_top = ttk.LabelFrame(right_frame, text='矫正后的车牌', style='Card.TLabelframe')
        right_top.pack(fill=tk.BOTH, expand=True, padx=6, pady=(6, 3))
        # 右中、右下增加可调“边框色”外框，以实现动态强调色
        self.right_mid_border = tk.Frame(right_frame, background=self.palette['accent'], highlightthickness=0)
        self.right_mid_border.pack(fill=tk.X, padx=6, pady=3)
        right_mid = ttk.LabelFrame(self.right_mid_border, text='颜色种类', style='Card.TLabelframe')
        right_mid.pack(fill=tk.X, padx=2, pady=2)

        self.right_bot_border = tk.Frame(right_frame, background=self.palette['accent'], highlightthickness=0)
        self.right_bot_border.pack(fill=tk.X, padx=6, pady=(3, 6))
        right_bot = ttk.LabelFrame(self.right_bot_border, text='车牌号码', style='Card.TLabelframe')
        right_bot.pack(fill=tk.X, padx=2, pady=2)

        self.canvas_rectified = tk.Canvas(right_top, background=self.palette['panel'], highlightthickness=0, height=220)
        self.canvas_rectified.pack(fill=tk.BOTH, expand=True)
        self.color_big_label = ttk.Label(right_mid, text='颜色: -', style='Big.TLabel')
        self.color_big_label.pack(fill=tk.X, padx=8, pady=8)
        self.plate_big_label = ttk.Label(right_bot, text='车牌号码: -', style='Big.TLabel')
        self.plate_big_label.pack(fill=tk.X, padx=8, pady=8)

        # 底部：识别结果文本
        bottom_frame = ttk.LabelFrame(root, text='调试信息', style='Card.TLabelframe', padding=10)
        bottom_frame.pack(fill=tk.X, padx=10, pady=10)

        self.color_var = tk.StringVar(value='颜色(英文): -')
        self.text_var = tk.StringVar(value='车牌号码(原始): -')
        self.rectified_var = tk.StringVar(value='矫正图片路径: -')

        ttk.Label(bottom_frame, textvariable=self.color_var, anchor='w', style='Medium.TLabel').pack(fill=tk.X)
        ttk.Label(bottom_frame, textvariable=self.text_var, anchor='w', style='Medium.TLabel').pack(fill=tk.X)
        ttk.Label(bottom_frame, textvariable=self.rectified_var, anchor='w', style='Medium.TLabel').pack(fill=tk.X)

        # 关闭时清理生成文件
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)
        atexit.register(self._cleanup_rectified_on_exit)

    def browse_image(self):
        filetypes = [
            ('Image files', '*.jpg *.jpeg *.png *.bmp *.webp'),
            ('All files', '*.*')
        ]
        filename = filedialog.askopenfilename(title='选择含车牌的图片', filetypes=filetypes)
        if filename:
            self.image_path = filename
            self.path_var.set(filename)
            self.show_original_image(filename)

    def show_original_image(self, img_path: str):
        try:
            img = Image.open(img_path)
            self.tk_img_original = self._fit_image_to_canvas(img, self.canvas_original)
            self.canvas_original.delete('all')
            self.canvas_original.create_image(10, 10, anchor=tk.NW, image=self.tk_img_original)
        except Exception as e:
            messagebox.showerror('错误', f'加载原图失败: {e}')

    def show_rectified_image(self, img_path: str):
        try:
            img = Image.open(img_path)
            self.tk_img_rectified = self._fit_image_to_canvas(img, self.canvas_rectified)
            self.canvas_rectified.delete('all')
            self.canvas_rectified.create_image(10, 10, anchor=tk.NW, image=self.tk_img_rectified)
        except Exception as e:
            messagebox.showerror('错误', f'加载矫正图失败: {e}')

    def run_recognition(self):
        img_path = self.path_var.get().strip()
        if not img_path:
            messagebox.showwarning('提示', '请先选择图片')
            return
        if not os.path.exists(img_path):
            messagebox.showerror('错误', '图片路径不存在')
            return

        try:
            # 运行管线
            res = pipeline(
                image_path=img_path,
                detect_model=DEFAULTS['detect_model'],
                chinese_w=DEFAULTS['chinese_w'],
                english_w=DEFAULTS['english_w'],
                alnum_w=DEFAULTS['alnum_w'],
                device=DEFAULTS['device'],
                trace=False
            )
        except Exception as e:
            messagebox.showerror('错误', f'识别过程中出现异常: {e}')
            return

        if not res.get('success'):
            messagebox.showwarning('识别失败', res.get('message', '未知错误'))
            return

        # 提取结果
        rectified_path = res.get('rectified')
        color_en = res.get('plate_color', 'unknown')
        color_zh = COLOR_MAP_EN_ZH.get(str(color_en).lower(), '未知')
        plate_text = res.get('plate_text') if 'plate_text' in res else res.get('result')

        # 更新 UI
        if rectified_path and os.path.exists(rectified_path):
            self.show_rectified_image(rectified_path)
        else:
            messagebox.showwarning('提示', '矫正图片未生成或路径不存在')

        # 大字体展示
        self.color_big_label.config(text=f'颜色: {color_zh}')
        self.plate_big_label.config(text=f'车牌号码: {plate_text if plate_text else "-"}')

        # 根据颜色强化右中、右下边框强调色
        self._apply_emphasis_by_color(color_en)

        # 调试信息
        self.color_var.set(f'颜色(英文): {color_en}')
        self.text_var.set(f'车牌号码(原始): {plate_text if plate_text else "-"}')
        self.rectified_var.set(f'矫正图片路径: {rectified_path if rectified_path else "-"}')

        self.result = res
        self.last_rectified_path = rectified_path

    def _fit_image_to_canvas(self, img: Image.Image, canvas: tk.Canvas) -> ImageTk.PhotoImage:
        # 根据 canvas 大小等比缩放图片
        canvas.update_idletasks()
        cw = max(canvas.winfo_width(), 200)
        ch = max(canvas.winfo_height(), 200)
        iw, ih = img.size
        scale = min(cw / iw, ch / ih)
        new_size = (max(1, int(iw * scale)), max(1, int(ih * scale)))
        img_resized = img.resize(new_size, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(img_resized)

    def _cleanup_rectified_on_exit(self):
        """在程序结束时删除 pipeline 生成的矫正图片文件。"""
        path = self.last_rectified_path
        if path and os.path.isfile(path):
            try:
                os.remove(path)
            except Exception:
                # 尽量不影响退出流程
                pass

    def on_close(self):
        self._cleanup_rectified_on_exit()
        self.root.destroy()

    def _apply_emphasis_by_color(self, color_en: str):
        """识别为蓝/绿时提升对应强调色的饱和度，更新右中/右下边框背景。"""
        c = (color_en or '').lower()
        # 更亮的蓝与绿（增强强调）
        blue_strong = '#2563eb'   # 蓝 (indigo-500/blue-600)
        green_strong = '#22c55e'  # 绿 (green-500)
        default_accent = self.palette['accent']

        if c == 'blue':
            mid_bg = blue_strong
            bot_bg = blue_strong
        elif c == 'green':
            mid_bg = green_strong
            bot_bg = green_strong
        else:
            mid_bg = default_accent
            bot_bg = default_accent

        try:
            self.right_mid_border.configure(background=mid_bg)
            self.right_bot_border.configure(background=bot_bg)
        except Exception:
            pass


def main():
    root = tk.Tk()
    app = LicensePlateGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()
