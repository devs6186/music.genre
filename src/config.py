# src/config.py
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_RAW = BASE_DIR / "data" / "raw" / "genres_original"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

# Audio/feature config
SAMPLE_RATE = 22050
N_MFCC = 20
HOP_LENGTH = 512
N_FFT = 2048
DURATION_SEC = None  # None means use full clip; or set e.g. 29 for standardization
SEED = 42

# Train config
TEST_SIZE = 0.2
VAL_SIZE = 0.1  # of the train split
N_JOBS = -1

# Allowed genres (GTZAN)
GENRES = [
    "blues","classical","country","disco","hiphop",
    "jazz","metal","pop","reggae","rock"
]
