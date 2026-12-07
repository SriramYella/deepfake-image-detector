import os
from src.paths import (
    DATASET_DIR,
    IS_SERVERLESS,
    MODELS_DIR,
    ROOT_DIR,
    RUNTIME_ENV,
    STATIC_DIR,
    TEMPLATES_DIR,
    UPLOAD_DIR,
)


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class Config:
    ROOT_DIR = ROOT_DIR
    TEMPLATES_DIR = TEMPLATES_DIR
    STATIC_DIR = STATIC_DIR
    UPLOAD_DIR = UPLOAD_DIR
    IS_SERVERLESS = IS_SERVERLESS
    RUNTIME_ENV = RUNTIME_ENV

    IMG_SIZE = (224, 224)
    BATCH_SIZE = _env_int("DEEPFAKE_BATCH_SIZE", 32)
    EPOCHS = _env_int("DEEPFAKE_EPOCHS", 10)
    LEARNING_RATE = _env_float("DEEPFAKE_LEARNING_RATE", 3e-4)
    FINE_TUNE_LR = _env_float("DEEPFAKE_FINE_TUNE_LR", 5e-5)
    FINE_TUNE_LAYERS = _env_int("DEEPFAKE_FINE_TUNE_LAYERS", 60)
    DROPOUT_RATE = 0.3
    DROPOUT_RATE_2 = 0.2

    TRAIN_DIR = os.path.join(DATASET_DIR, "train")
    VALID_DIR = os.path.join(DATASET_DIR, "valid")
    TEST_DIR = os.path.join(DATASET_DIR, "test")

    MODEL_SAVE_DIR = MODELS_DIR
    CHECKPOINT_DIR = os.path.join(MODELS_DIR, "checkpoints")
    HISTORY_DIR = os.path.join(MODELS_DIR, "history")
    LOG_DIR = os.path.join(MODELS_DIR, "logs")

    MAX_UPLOAD_MB = _env_int("DEEPFAKE_MAX_UPLOAD_MB", 10)
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
    DEFAULT_MODEL = os.environ.get("DEEPFAKE_DEFAULT_MODEL", "efficientnetb0").lower()
    SEED = _env_int("DEEPFAKE_SEED", 42)
    PHASE1_EPOCHS = _env_int("DEEPFAKE_PHASE1_EPOCHS", 3)
    PHASE2_EPOCHS = _env_int("DEEPFAKE_PHASE2_EPOCHS", 5)
    STEPS_PER_EPOCH = _env_int("DEEPFAKE_STEPS_PER_EPOCH", 300)
    VALIDATION_STEPS = _env_int("DEEPFAKE_VALIDATION_STEPS", 50)

    SUPPORTED_MODELS = [
        "efficientnetb0",
        "efficientnetb4",
        "mobilenetv3large",
        "resnet50",
        "vgg16",
        "vgg19",
        "densenet121",
        "densenet169",
        "densenet201",
        "custom_cnn",
    ]

    BENCHMARK_RESULTS = {
        "efficientnetb0":  {"accuracy": 0.96, "precision": 0.96, "recall": 0.96, "f1": 0.96},
        "efficientnetb4":  {"accuracy": 0.97, "precision": 0.97, "recall": 0.97, "f1": 0.97},
        "mobilenetv3large":{"accuracy": 0.94, "precision": 0.94, "recall": 0.94, "f1": 0.94},
        "densenet121":     {"accuracy": 0.93, "precision": 0.93, "recall": 0.93, "f1": 0.93},
        "densenet201":     {"accuracy": 0.93, "precision": 0.93, "recall": 0.93, "f1": 0.93},
        "densenet169":     {"accuracy": 0.93, "precision": 0.93, "recall": 0.93, "f1": 0.93},
        "resnet50":        {"accuracy": 0.92, "precision": 0.92, "recall": 0.92, "f1": 0.92},
        "vgg16":           {"accuracy": 0.90, "precision": 0.91, "recall": 0.90, "f1": 0.90},
        "vgg19":           {"accuracy": 0.88, "precision": 0.88, "recall": 0.88, "f1": 0.88},
        "custom_cnn":      {"accuracy": 0.90, "precision": 0.90, "recall": 0.90, "f1": 0.90},
    }
