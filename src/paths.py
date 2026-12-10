# مسیرها و ثابت‌های مشترک پیاده‌سازی
from __future__ import annotations

import os

ROOT = os.path.abspath(os.environ.get(
    "BTS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
BRATS_ROOT = os.environ.get("BTS_BRATS_ROOT", os.path.join(ROOT, "data", "brats2021"))
RUNS = os.path.join(ROOT, "runs")
MANIFEST_DIR = os.path.join(RUNS, "manifest")
CANDIDATES = os.path.join(RUNS, "candidates")
PREDICTIONS = os.path.join(RUNS, "predictions")
METRICS = os.path.join(RUNS, "metrics")
CHECKPOINTS = os.path.join(RUNS, "checkpoints")
LOGS = os.path.join(RUNS, "logs")

SAM21_CKPT = os.environ.get(
    "SAM21_CKPT", os.path.join(ROOT, "checkpoints", "sam2.1_hiera_base_plus.pt"))
SAM21_CFG = os.environ.get("SAM21_CFG", "configs/sam2.1/sam2.1_hiera_b+.yaml")

MODALITIES = ["t1", "t1ce", "t2", "flair"]
VIEWS = ["axial", "coronal", "sagittal"]
SEED = 42

# تقسیم پروتکل §۲
N_TRAIN, N_VAL, N_TEST = 876, 125, 250
# زیرمجموعه‌های قفل‌شده
N_EARLYSTOP_VAL = 40      # توقف زودهنگام LoRA
N_MULTIPROMPT_TEST = 50   # تحلیل ۱۰نقطه‌ای

# آستانه‌ی دودویی و برچسب‌ها (پروتکل §۱۰)
THRESHOLD = 0.5
WT_LABELS = (1, 2, 4)     # NCR/NET, ED, ET -> WT

# کلیپ آموزشی (پروتکل §۹)
CLIP_SLICES = 64

for d in (MANIFEST_DIR, CANDIDATES, PREDICTIONS, METRICS, CHECKPOINTS, LOGS):
    os.makedirs(d, exist_ok=True)
