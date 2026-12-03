# code by xyanua - github.com/imxyanua
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(ROOT_DIR, "raw_data")
TAR_PATH = os.path.join(RAW_DIR, "images.tar.gz")
ANNOTATIONS_TAR_PATH = os.path.join(RAW_DIR, "annotations.tar.gz")
TRIMAP_DIR = os.path.join(RAW_DIR, "annotations", "trimaps")
CACHE_PATH = os.path.join(ROOT_DIR, "features_cache.npz")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
EVAL_JSON_PATH = os.path.join(DOCS_DIR, "evaluation_summary.json")
EXAMPLES_DIR = os.path.join(ROOT_DIR, "assets", "examples")
EXAMPLE_FILES = {
    "pug": "pug.jpg",
    "samoyed": "samoyed.jpg",
    "Bombay": "bombay.jpg",
    "Egyptian_Mau": "egyptian_mau.jpg",
    "Sphynx": "sphynx.jpg",
}
EXAMPLE_PLACEHOLDER = "Chọn giống…"


def example_path(breed):
    return os.path.join(EXAMPLES_DIR, EXAMPLE_FILES[breed])

SELECTED_BREEDS = [
    "pug",
    "samoyed",
    "Bombay",
    "Egyptian_Mau",
    "Sphynx",
]

DISPLAY_NAMES = {
    "pug": "Pug",
    "samoyed": "Samoyed",
    "Bombay": "Bombay",
    "Egyptian_Mau": "Egyptian Mau",
    "Sphynx": "Sphynx",
}

K_CHOICES = [1, 3, 5, 7, 9, 11, 13, 15, 19, 25]

# Hu moments vẫn được trích và cache, nhưng không dùng: riêng chúng gần mức đoán bừa.
# LBP (texture) mặc định bật: +8 điểm so với chỉ màu+hình; tắt trên GUI / --features color,geometry.
DEFAULT_FEATURE_GROUPS = ["color", "geometry", "texture"]


def active_feature_groups(use_texture=None):
    """Màu + hình học, cộng LBP khi use_texture. None = theo DEFAULT_FEATURE_GROUPS."""
    base = [g for g in DEFAULT_FEATURE_GROUPS if g != "texture"] or ["color", "geometry"]
    if use_texture is None:
        use_texture = "texture" in DEFAULT_FEATURE_GROUPS
    if use_texture:
        return base + ["texture"]
    return list(base)
METRIC_LABELS = {
    "Euclidean": "euclidean",
    "Manhattan": "manhattan",
    "Cosine": "cosine",
    "Chi-square": "chi_square",
}
VOTE_LABELS = {"Đều": "uniform", "Theo khoảng cách": "distance"}

# Cấu hình CV seed=42 với mặc định màu+hình+LBP; đổi JSON thì cập nhật cho khớp.
DEFAULT_METRIC = "manhattan"
DEFAULT_VOTE = "distance"
DEFAULT_K = 15


def display_name(mapping, value):
    for label, key in mapping.items():
        if key == value:
            return label
    raise KeyError(value)


def snap_k(value, choices=None):
    """Làm tròn k về giá trị gần nhất trong lưới khảo sát (hòa thì lấy k nhỏ hơn)."""
    choices = list(K_CHOICES if choices is None else choices)
    target = int(round(float(value)))
    return min(choices, key=lambda k: (abs(k - target), k))
