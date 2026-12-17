import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "CXR_png"          # Shenzhen (train/val/test)
EXTERNAL_DIR = ROOT / "external"     # Montgomery (vera hospital, test mattum)
FEEDBACK_DIR = ROOT / "feedback"     # doctor confirm panna images (train mattum)
MANIFEST = ROOT / "data" / "manifest.csv"
MODELS_DIR = ROOT / "models"
ENSEMBLE = MODELS_DIR / "ensemble.json"
OOD_FILE = MODELS_DIR / "ood.npz"
DB_PATH = ROOT / "data" / "history.db"
SCANS_DIR = ROOT / "data" / "scans"

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

TARGET_SENSITIVITY = 0.90
TARGET_SPECIFICITY = 0.90
UNCERTAINTY_STD = 0.12   # models/views idhuku mela disagree panna doctor review

API_KEY = os.environ.get("TB_API_KEY", "")   # device /upload endpoint-ku