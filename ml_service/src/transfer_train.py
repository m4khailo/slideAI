from tensorflow import keras
from pathlib import Path
import os

# ENSURE THE CORRECT MODEL NAME EXISTS IN shared_artifacts/models
base_path = os.getenv('MODEL_OUTPUT_PATH', '')
MODEL_PATH = Path(base_path) / "gesture_model_20251212_083346.keras"


def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = keras.models.load_model(path)
    print(f"Model loaded successfully from {path}")
    print("Input shape:", model.input_shape)
    return model

model = load_model(MODEL_PATH)

model.summary()