# 车牌识别 GUI

本项目提供一个可直接使用的车牌识别 GUI 应用，支持车牌检测、几何矫正、颜色识别与字符识别。已提供可执行文件（Windows），也支持源码方式运行与再次打包。

## 目录结构

- `gui.py`：图形界面入口（Tkinter）。
- `main.py`：识别管线入口与路径工具。
- `detection.py` / `segmentation.py` / `recognition.py` / `split.py`：管线各阶段实现。
- `geometry.py`：车牌几何矫正，运行时自动加载 `char_split/horizon.py` 与 `char_split/vertical.py`。
- `best.pt`：检测模型权重（YOLO/Ultralytics）。
- `model/`：字符识别权重（中文、英文、数字/字母）。
- `char_split/`：几何变换脚本与调试输出目录。
- `output_debug/`、`rectified/`：运行输出（调试信息与矫正结果）。
- `requirements.txt`：Python 依赖清单。
- `LicensePlateGUI.spec`：PyInstaller 打包配置。

## 运行方式

### 1) 直接运行源码

在项目目录执行：

```bash
pip install -r requirements.txt
python gui.py
```

首次运行会下载/初始化依赖，可能略慢。

### 2) 运行打包后的可执行文件（推荐）

路径：`\dist\LicensePlateGUI.exe`

- 直接双击 `LicensePlateGUI.exe` 即可启动。
- 首次启动可能会进行模块与资源加载，取决于分发形态（onefile/onedir）。
- exe文件的生成将所有的环境都囊括其中，因此应用程序的初始化可能需要花费1-2分钟的时间，请耐心等候~

## 使用说明

1. 启动后，点击“浏览…”选择含车牌的图片（支持 `jpg/jpeg/png/bmp/webp`）。
2. 点击“识别”，界面将显示：
   - 左侧：原始图片缩放预览。
   - 右上：几何矫正后的车牌图（100×300）。
   - 右中：车牌颜色（中文显示 + 边框强调色）。
   - 右下：识别出的车牌号码（大字体）。
3. 底部面板显示调试信息（英文颜色、原始识别文本、矫正图路径）。
4. 退出时，程序会自动清理临时生成的矫正图片。

## 模型与设备

- 默认使用 CPU 推理：
  - 检测模型：`best.pt`
  - 中文权重：`model/chinese_char_classifier.pth`
  - 英文权重：`model/english_char_classifier.pth`
  - 数字/字母权重：`model/char_classifier.pth`
- 如需更换模型，可在 `gui.py` 中调整 `DEFAULTS`，或在 `main.py` 中提供新的路径参数。

## 几何矫正说明

- `geometry.py` 会根据运行环境自动选择资源根路径：
  - 源码运行：使用当前文件所在目录。
  - 打包运行：使用 PyInstaller 的临时目录 `_MEIPASS`。
- 动态加载 `char_split/horizon.py` 与 `char_split/vertical.py`，并使用其原始逻辑进行水平与垂直矫正两阶段处理。

## 打包说明（PyInstaller）

- 已提供 `LicensePlateGUI.spec`，包含：
  - `datas`：模型权重（含多版本文件名）、`char_split` 脚本与目录。
  - `hiddenimports`：`cv2/numpy/PIL/yaml/matplotlib/torch/torchvision/ultralytics/importlib_resources` 等。
  - RapidOCR（`rapidocr_onnxruntime`）的全量收集：通过 `collect_all('rapidocr_onnxruntime')` 打包其模块、数据与二进制文件（例如 `config.yaml`）。
  - `console=False`：纯 GUI，无控制台窗口。

### 重新打包步骤

在项目目录执行：

```bash
# 关闭正在运行的 exe（否则可能“拒绝访问”）
Remove-Item -Recurse -Force .\build
Remove-Item -Recurse -Force .\dist
pip install -r requirements.txt
pyinstaller LicensePlateGUI.spec
```

打包成功后，生成 `dist\LicensePlateGUI.exe`。

## 常见问题与排查

- 无法导入 `cv2/torch`：
  - 请确保 `pip install -r requirements.txt` 已成功，且环境能安装这些依赖。
- 首次启动缓慢：
  - 若以 `onefile` 单文件分发，启动时需要解压 `_MEIPASS`；可改为 `onedir` 分发以提升启动速度。
- RapidOCR 提示找不到 `config.yaml`：
  - 已在 spec 中通过 `collect_all` 全量打包；如仍出现，请确认当前环境 RapidOCR 包结构是否变更，反馈具体缺失文件名以扩展收集。
- 权限错误（WinError 5）：
  - 打包时关闭正在运行的 exe，并清理 `build/`、`dist/` 后重试。


