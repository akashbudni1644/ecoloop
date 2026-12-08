"""Device identification.

Real design: fine-tune a CNN (e.g. MobileNet) on labelled photos of e-waste.
This demo keeps it runnable everywhere:
  1. If TensorFlow is installed and model/ecoloop_model.keras exists, use it.
  2. Otherwise fall back to a keyword guess from the file name, else 'other'.
"""
import os

CLASSES = ["phone", "laptop", "charger", "battery", "tv", "printer"]
MODEL_PATH = os.path.join(os.path.dirname(__file__), "ecoloop_model.keras")


def _load_model():
    try:
        import tensorflow as tf
        if os.path.exists(MODEL_PATH):
            return tf.keras.models.load_model(MODEL_PATH)
    except Exception:
        pass
    return None


_MODEL = _load_model()


def classify(image_file, filename=""):
    """Return (device_label, confidence)."""
    if _MODEL is not None:
        import numpy as np
        from PIL import Image
        img = Image.open(image_file).convert("RGB").resize((224, 224))
        x = np.expand_dims(np.asarray(img, dtype="float32") / 255.0, 0)
        probs = _MODEL.predict(x, verbose=0)[0]
        i = int(probs.argmax())
        return CLASSES[i], float(probs[i])
    name = filename.lower()
    for c in CLASSES:
        if c in name:
            return c, 0.5  # demo fallback, not a real prediction
    return "other", 0.0
