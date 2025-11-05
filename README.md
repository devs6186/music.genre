# Music Genre Classifier (GTZAN)

## Quick start
1. Create venv and install:
   - python -m venv .venv
   - source .venv/bin/activate  (Windows: .venv\Scripts\activate)
   - pip install -r requirements.txt

2. Put GTZAN wav files in:
   - data/raw/genres_original/<genre>/*.wav

3. Extract features and train:
   - python -m src.train

4. Run API:
   - uvicorn api.main:app --reload

5. Predict with curl:
   - curl -X POST -F "file=@/path/song.wav" http://127.0.0.1:8000/predict
