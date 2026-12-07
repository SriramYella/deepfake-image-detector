"""
Centralized project paths and environment loading.

Resolves all directories relative to the repository root so the app works
regardless of the current working directory, and adapts temporary storage
automatically for serverless/read-only environments (e.g., Vercel).
"""
import os
import tempfile

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)


def load_local_env():
    """Load key=value pairs from .env and .env.local if present (without overriding existing env vars)."""
    for filename in (".env", ".env.local"):
        env_path = os.path.join(ROOT_DIR, filename)
        if not os.path.isfile(env_path):
            continue
        try:
            with open(env_path, "r", encoding="utf-8") as handle:
                for raw_line in handle:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key:
                        os.environ.setdefault(key, val)
        except OSError:
            pass


load_local_env()

IS_SERVERLESS = bool(
    os.environ.get("VERCEL")
    or os.environ.get("VERCEL_ENV")
    or os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
)
RUNTIME_ENV = "vercel-serverless" if IS_SERVERLESS else os.environ.get("APP_ENV", "local")

if IS_SERVERLESS:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

TEMPLATES_DIR = os.path.join(ROOT_DIR, "templates")
STATIC_DIR = os.path.join(ROOT_DIR, "static")

MODELS_DIR = os.path.abspath(
    os.environ.get("DEEPFAKE_MODELS_DIR") or os.path.join(ROOT_DIR, "models")
)
DATASET_DIR = os.path.abspath(
    os.environ.get("DEEPFAKE_DATASET_DIR") or os.path.join(ROOT_DIR, "dataset")
)


def resolve_upload_dir():
    """Return a writable directory for short-lived uploaded images."""
    custom_dir = os.environ.get("DEEPFAKE_UPLOAD_DIR")
    if custom_dir:
        return os.path.abspath(custom_dir)
    if IS_SERVERLESS:
        return os.path.join(tempfile.gettempdir(), "deepfake_uploads")
    local_dir = os.path.join(STATIC_DIR, "uploads")
    try:
        os.makedirs(local_dir, exist_ok=True)
        probe = os.path.join(local_dir, ".write_probe")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        return local_dir
    except OSError:
        return os.path.join(tempfile.gettempdir(), "deepfake_uploads")


UPLOAD_DIR = resolve_upload_dir()
