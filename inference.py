import os
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
import tf_keras as keras

from src.paths import MODELS_DIR

# Global variable to cache the loaded model (compat)
_model = None
# Global dictionary to cache multiple loaded models
_models = {}
# Cached OpenCV Haar cascade for face-centered framing
_face_cascade = None

DEFAULT_MODEL_NAME = os.environ.get("DEEPFAKE_DEFAULT_MODEL", "efficientnetb0").lower()


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(cascade_path):
            _face_cascade = cv2.CascadeClassifier(cascade_path)
    return _face_cascade


def get_loaded_models():
    """Returns the list of model names currently cached in memory."""
    return sorted(_models.keys())


def get_available_models():
    """Scans MODELS_DIR for saved *_final.h5, *_final.keras, or *_deepfake.keras weights."""
    available = set()
    if not os.path.exists(MODELS_DIR):
        return []
    for fname in sorted(os.listdir(MODELS_DIR)):
        if fname.endswith("_final.h5"):
            available.add(fname[:-len("_final.h5")])
        elif fname.endswith("_final.keras"):
            available.add(fname[:-len("_final.keras")])
        elif fname == "efficientnetb4_deepfake.keras":
            available.add("efficientnetb4")
    return sorted(available)


def load_model_once(model_name=None):
    """
    Loads specified model (preferring portable *_final.h5 when available, else *_final.keras).
    Caches it in a global dictionary so it only loads once.
    """
    global _model, _models
    model_name = str(model_name or DEFAULT_MODEL_NAME).lower()

    if model_name not in _models:
        model_path = ""
        try:
            candidates = [
                os.path.join(MODELS_DIR, f"{model_name}_final.h5"),
                os.path.join(MODELS_DIR, f"{model_name}_final.keras"),
            ]
            if model_name == "efficientnetb4":
                candidates.append(os.path.join(MODELS_DIR, "efficientnetb4_deepfake.keras"))

            for cand in candidates:
                if os.path.exists(cand):
                    model_path = cand
                    break

            if not model_path:
                for fb_name in (
                    "efficientnetb0_final.h5",
                    "efficientnetb0_final.keras",
                    "efficientnetb4_final.h5",
                    "efficientnetb4_final.keras",
                ):
                    fb_path = os.path.join(MODELS_DIR, fb_name)
                    if os.path.exists(fb_path):
                        model_path = fb_path
                        break
                else:
                    raise FileNotFoundError(
                        f"Model file not found for '{model_name}' and fallback not available."
                    )

            loaded = keras.models.load_model(model_path, compile=False)
            dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
            _ = loaded(dummy, training=False)
            _models[model_name] = loaded
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model '{model_name}' from '{model_path}': {str(e)}"
            )

    _model = _models[model_name]
    return _model


def detect_model_type(model):
    """Detects the model architecture type from its name and layers."""
    m_name = str(model.name).lower()
    if "efficientnet" in m_name:
        return "efficientnet"
    if "mobilenetv3" in m_name or "mobilenet_v3" in m_name:
        return "mobilenetv3"
    if "resnet" in m_name:
        return "resnet"
    if "vgg16" in m_name:
        return "vgg16"
    if "vgg19" in m_name:
        return "vgg19"
    if "densenet" in m_name:
        return "densenet"

    for layer in model.layers:
        l_name = layer.name.lower()
        if "efficientnet" in l_name:
            return "efficientnet"
        if "mobilenetv3" in l_name or "mobilenet_v3" in l_name:
            return "mobilenetv3"
        if "resnet" in l_name:
            return "resnet"
        if "vgg16" in l_name:
            return "vgg16"
        if "vgg19" in l_name:
            return "vgg19"
        if "densenet" in l_name:
            return "densenet"

    return "custom"


def face_or_center_crop(img, target_size=(224, 224)):
    """
    Aligns uploaded photos with the 256x256 centered-face training distribution.
    - If image is already roughly square (0.9 <= w/h <= 1.1), resizes directly (no black bars).
    - Otherwise tries Haar-cascade face detection with a 40% margin, falling back to a center square crop.
    """
    w, h = img.size
    ratio = w / max(h, 1)

    if ratio < 0.9 or ratio > 1.1:
        cascade = _get_face_cascade()
        cropped = None
        if cascade is not None:
            rgb = np.array(img)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                side = int(max(fw, fh) * 1.65)
                cx, cy = fx + fw // 2, fy + fh // 2
                half = side // 2
                left = max(0, cx - half)
                top = max(0, cy - half)
                right = min(w, left + side)
                bottom = min(h, top + side)
                # Keep square if clipped at edge
                crop_w = right - left
                crop_h = bottom - top
                sq = min(crop_w, crop_h)
                if sq >= 48:
                    cropped = img.crop((left, top, left + sq, top + sq))

        if cropped is None:
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            cropped = img.crop((left, top, left + side, top + side))
        img = cropped

    return img.resize(target_size, Image.Resampling.LANCZOS)


def resize_with_pad(img, target_size=(224, 224)):
    """Backward-compatible alias delegating to artifact-free face/center framing."""
    return face_or_center_crop(img, target_size=target_size)


def preprocess_image(image_path, model=None):
    """
    Read image, apply face/center framing to (224, 224) without black borders,
    and apply model-specific preprocessing.
    """
    try:
        if model is None:
            model = load_model_once()

        img = Image.open(image_path)
        if img.mode != "RGB":
            img = img.convert("RGB")

        img = face_or_center_crop(img, (224, 224))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)

        m_type = detect_model_type(model)
        import tf_keras.applications as apps

        if m_type == "efficientnet":
            processed_img = apps.efficientnet.preprocess_input(img_array)
        elif m_type == "mobilenetv3":
            processed_img = apps.mobilenet_v3.preprocess_input(img_array)
        elif m_type == "resnet":
            processed_img = apps.resnet50.preprocess_input(img_array)
        elif m_type == "vgg16":
            processed_img = apps.vgg16.preprocess_input(img_array)
        elif m_type == "vgg19":
            processed_img = apps.vgg19.preprocess_input(img_array)
        elif m_type == "densenet":
            processed_img = apps.densenet.preprocess_input(img_array)
        else:
            processed_img = img_array / 255.0

        return processed_img
    except Exception as e:
        raise ValueError(f"Failed to preprocess image: {str(e)}")


def _format_prediction(prob):
    if prob >= 0.5:
        label = "REAL"
        confidence = prob * 100.0
    else:
        label = "DEEPFAKE"
        confidence = (1.0 - prob) * 100.0
    return {
        "label": label,
        "confidence": round(confidence, 2),
        "raw_score": round(prob, 5),
    }


def predict(image_path, model_name=None):
    """Fast direct-call inference (avoids tf.data per-request overhead)."""
    model = load_model_once(model_name)
    processed_img = preprocess_image(image_path, model)
    preds = model(processed_img, training=False).numpy()
    prob = float(preds[0][0]) if preds.ndim > 1 else float(preds[0])
    return _format_prediction(prob)


def predict_with_gradcam(image_path, model_name=None):
    """
    Runs preprocessing once and computes BOTH prediction and Grad-CAM heatmap
    in a single forward+gradient pass.
    """
    from src.gradcam import generate_gradcam

    resolved_name = str(model_name or DEFAULT_MODEL_NAME).lower()
    model = load_model_once(resolved_name)
    processed_img = preprocess_image(image_path, model)

    gradcam_res = generate_gradcam(model, processed_img, resolved_name)
    if "prob" in gradcam_res and gradcam_res["prob"] is not None:
        prob = float(gradcam_res["prob"])
    else:
        preds = model(processed_img, training=False).numpy()
        prob = float(preds[0][0]) if preds.ndim > 1 else float(preds[0])

    result = _format_prediction(prob)
    result["original_b64"] = gradcam_res.get("original_b64", "")
    result["gradcam_b64"] = gradcam_res.get("gradcam_b64", "")
    result["gradcam_error"] = gradcam_res.get("error")
    return result
