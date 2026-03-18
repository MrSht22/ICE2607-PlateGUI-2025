import os
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18

"""Character recognition module.
Loads three classifiers: Chinese province, English letter, Alphanumeric (remaining chars).
NOTE: Class index ordering MUST match training. Adjust lists below if mismatch.
"""

# Default weight paths (user can override)
DEFAULT_WEIGHTS = {
    'chinese': os.path.join('full_pipeline', 'model', 'chinese_char_classifier_0.9879.pth'),
    'english': os.path.join('full_pipeline', 'model', 'english_char_classifier_0.9942.pth'),
    'alnum': os.path.join('full_pipeline', 'model', 'char_classifier_0.9904.pth')
}

# Placeholder class name lists (adjust to match actual training ordering!)
CHINESE_CLASSES = [
    'zh_cuan','zh_e','zh_gan','zh_gan1','zh_gui','zh_gui1','zh_hei','zh_hu','zh_ji','zh_jin','zh_jing','zh_jl',
    'zh_liao','zh_lu','zh_meng','zh_min','zh_ning','zh_qing','zh_qiong','zh_shan','zh_su','zh_sx','zh_wan','zh_xiang',
    'zh_xin','zh_yu','zh_yu1','zh_yue','zh_yun','zh_zang','zh_zhe'
]
ENGLISH_CLASSES = ['A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z']
ALNUM_CLASSES = ['0','1','2','3','4','5','6','7','8','9'] + ENGLISH_CLASSES

# Preprocessing transform matching training (32x32, grayscale -> repeat 3 channels, normalize 0.5)
_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((32, 32)),
    T.Grayscale(),
    T.ToTensor(),
    T.Lambda(lambda x: x.repeat(3, 1, 1)),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


class CharClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.model = resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def _safe_load_model(weight_path: str):
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"未找到分类模型权重: {weight_path}")
    obj = torch.load(weight_path, map_location='cpu')
    # Expect state_dict saved from training scripts
    state_dict = obj['state_dict'] if isinstance(obj, dict) and 'state_dict' in obj else obj
    # Determine out_dim from fc weight (training used key 'model.fc.weight')
    if 'model.fc.weight' in state_dict:
        out_dim = int(state_dict['model.fc.weight'].shape[0])
    elif 'fc.weight' in state_dict:
        out_dim = int(state_dict['fc.weight'].shape[0])
    else:
        # Fallback: try to infer by running default
        out_dim = 1000
    model = CharClassifier(out_dim)
    model.load_state_dict(state_dict, strict=False)
    return model.eval()


def _get_out_dim(model) -> int:
    try:
        dummy = torch.zeros(1, 3, 48, 32)
        with torch.no_grad():
            logits = model(dummy)
        return int(logits.shape[1])
    except Exception:
        # Fallback: try to read fc layer
        if hasattr(model, 'fc') and hasattr(model.fc, 'out_features'):
            return int(model.fc.out_features)
        return 0


def _adjust_classes(orig_list, out_dim: int, prefix: str):
    if out_dim <= 0:
        return orig_list
    if orig_list is None:
        orig_list = []
    if len(orig_list) == out_dim:
        return orig_list
    if len(orig_list) > out_dim:
        # truncate
        return orig_list[:out_dim]
    # pad with generic labels
    padded = list(orig_list)
    for i in range(len(orig_list), out_dim):
        padded.append(f"{prefix}{i}")
    return padded


class CharacterRecognizer:
    def __init__(self, chinese_w=None, english_w=None, alnum_w=None, device: str = 'cpu'):
        self.device = device
        paths = {
            'chinese': chinese_w or DEFAULT_WEIGHTS['chinese'],
            'english': english_w or DEFAULT_WEIGHTS['english'],
            'alnum': alnum_w or DEFAULT_WEIGHTS['alnum']
        }
        self.paths = paths
        self.models = {k: _safe_load_model(p).to(device) for k,p in paths.items()}
        dims = {k: _get_out_dim(m) for k, m in self.models.items()}
        self.dims = dims
        # 自动适配类别列表长度，避免索引越界
        self.class_maps = {
            'chinese': _adjust_classes(CHINESE_CLASSES, dims.get('chinese', 0), 'CN'),
            'english': _adjust_classes(ENGLISH_CLASSES, dims.get('english', 0), 'EN'),
            'alnum': _adjust_classes(ALNUM_CLASSES, dims.get('alnum', 0), 'AN')
        }

    def _predict_single(self, model, tensor, classes):
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)
            idx = int(torch.argmax(probs, dim=1))
            if idx >= len(classes):
                # 安全保护：索引越界时返回索引占位符
                return f"IDX{idx}", float(probs[0, idx]) if probs.shape[1] > idx else 0.0
            return classes[idx], float(probs[0, idx])

    def recognize(self, char_images, trace: bool = False):
        """char_images: list of grayscale numpy arrays (48x32 or any)."""
        if not char_images:
            return '', []
        plate_text = []
        details = []
        for i, img in enumerate(char_images):
            tensor = _transform(img).unsqueeze(0).to(self.device)
            if i == 0:
                key = 'chinese'
            elif i == 1:
                key = 'english'
            else:
                key = 'alnum'
            c, prob = self._predict_single(self.models[key], tensor, self.class_maps[key])
            if trace:
                print(f"[recognition] char[{i}] model={key} out_dim={self.dims.get(key)} classes={len(self.class_maps[key])} \n  weight={self.paths.get(key)} -> pred={c} prob={prob:.4f}")
            plate_text.append(c)
            details.append({'index': i, 'char': c, 'prob': prob})
        return ''.join(plate_text), details
