# -*- mode: python ; coding: utf-8 -*-


a_datas = []
rapidocr_hidden = []
try:
    from PyInstaller.utils.hooks import collect_all
    # 一次性收集 rapidocr_onnxruntime 的所有模块、数据和二进制
    rort_datas, rort_binaries, rort_hiddenimports = collect_all('rapidocr_onnxruntime')
    a_datas += rort_datas
    rapidocr_hidden += rort_hiddenimports
    # 如有二进制依赖（DLL/SO），并入 binaries
    extra_binaries = rort_binaries
except Exception:
    extra_binaries = []

a = Analysis(
    ['gui.py'],
    pathex=['D:/course/Fall26/ICE2607/Framework/full_pipeline'],
    binaries=extra_binaries,
    # 包含所有模型与权重文件，以及主管线脚本
    datas=[
        ('best.pt', '.'),
        ('main.py', '.'),
        ('model/char_classifier.pth', 'model'),
        ('model/chinese_char_classifier.pth', 'model'),
        ('model/english_char_classifier.pth', 'model'),
        # 可选：如果代码使用带后缀的权重文件名，亦一并打包
        ('model/char_classifier_0.9904.pth', 'model'),
        ('model/chinese_char_classifier_0.9879.pth', 'model'),
        ('model/english_char_classifier_0.9942.pth', 'model'),
        # 需要的分割与几何辅助模块（动态加载的 python 脚本）
        ('char_split/horizon.py', 'char_split'),
        ('char_split/vertical.py', 'char_split'),
        ('char_split/segmented_chars', 'char_split/segmented_chars'),
        ('char_split/horizon_transformed_output', 'char_split/horizon_transformed_output'),
        ('char_split/vertical_transformed_output', 'char_split/vertical_transformed_output'),
    ] + a_datas,
    # 常见依赖的隐藏导入，避免 PyInstaller 漏收集
    hiddenimports=['cv2', 'numpy', 'PIL', 'yaml', 'matplotlib', 'torch', 'torchvision', 'ultralytics', 'importlib_resources'] + rapidocr_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='LicensePlateGUI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
