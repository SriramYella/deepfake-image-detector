import os
import threading
import time
import uuid

from flask import Flask, jsonify, render_template, request, send_from_directory, session

from src.paths import IS_SERVERLESS, RUNTIME_ENV, STATIC_DIR, TEMPLATES_DIR, UPLOAD_DIR
import inference
from src.config import Config

app = Flask(
    __name__,
    template_folder=TEMPLATES_DIR,
    static_folder=STATIC_DIR,
)

app.config["SECRET_KEY"] = (
    os.environ.get("SECRET_KEY")
    or os.environ.get("DEEPFAKE_SECRET_KEY")
    or "deepfake-detector-dev-key"
)
app.config["MAX_CONTENT_LENGTH"] = Config.MAX_UPLOAD_MB * 1024 * 1024
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

ALLOWED_EXTENSIONS = Config.ALLOWED_EXTENSIONS


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _page_context(active_page):
    """Shared template context so header chips and engine status populate on first paint."""
    trained_models = inference.get_available_models()
    return {
        "active_page": active_page,
        "runtime_env": RUNTIME_ENV,
        "is_serverless": IS_SERVERLESS,
        "default_model": Config.DEFAULT_MODEL,
        "trained_count": len(trained_models),
        "trained_models": trained_models,
        "max_upload_mb": Config.MAX_UPLOAD_MB,
    }


@app.route("/", methods=["GET"])
def index():
    """Renders templates/index.html"""
    return render_template("index.html", **_page_context("detector"))


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Accepts a single image file via multipart form field named "image".
    Validates extension and size, saves temporarily with a UUID filename,
    runs prediction + Grad-CAM, updates session history, removes the temp file,
    and returns JSON.
    """
    start_time = time.time()

    if "image" not in request.files:
        return jsonify({"error": "No 'image' field in multipart form metadata"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify(
            {
                "error": f"Unsupported file extension. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            }
        ), 400

    ext = file.filename.rsplit(".", 1)[1].lower()
    temp_filename = f"{uuid.uuid4()}.{ext}"
    temp_filepath = os.path.join(app.config["UPLOAD_FOLDER"], temp_filename)

    try:
        file.save(temp_filepath)
        model_name = request.form.get("model_name", Config.DEFAULT_MODEL)

        # Single-pass preprocessing + inference + Grad-CAM
        result = inference.predict_with_gradcam(temp_filepath, model_name)
        response_time_ms = int((time.time() - start_time) * 1000)

        session.setdefault("history", [])
        history_entry = {
            "label": result["label"],
            "confidence": result["confidence"],
            "raw_score": result["raw_score"],
            "model_name": model_name,
            "timestamp": time.time(),
            "filename": file.filename,
        }
        session["history"].insert(0, history_entry)
        session["history"] = session["history"][:10]
        session.modified = True

        return jsonify(
            {
                "label": result["label"],
                "confidence": result["confidence"],
                "raw_score": result["raw_score"],
                "model_name": model_name,
                "gradcam_b64": result.get("gradcam_b64", ""),
                "original_b64": result.get("original_b64", ""),
                "response_time_ms": response_time_ms,
                "filename": file.filename,
                "runtime": RUNTIME_ENV,
                "error": None,
            }
        )
    except Exception as e:
        app.logger.error(f"Inference error: {str(e)}")
        return jsonify({"error": f"Error running inference: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath):
            try:
                os.remove(temp_filepath)
            except Exception as delete_error:
                app.logger.error(
                    f"Failed to delete temp file {temp_filepath}: {str(delete_error)}"
                )


@app.route("/health", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health():
    """Returns application health, runtime environment, and model cache status."""
    return jsonify(
        {
            "status": "ok",
            "service": "deepfake-image-detector",
            "runtime": RUNTIME_ENV,
            "serverless": IS_SERVERLESS,
            "model_loaded": inference._model is not None,
            "loaded_models": inference.get_loaded_models(),
            "available_models": inference.get_available_models(),
            "default_model": Config.DEFAULT_MODEL,
        }
    )


@app.errorhandler(413)
def request_entity_too_large(error):
    return (
        jsonify({"error": f"File exceeds the maximum limit of {Config.MAX_UPLOAD_MB}MB"}),
        413,
    )


# =====================================================================
# TRAINING & EVALUATION SUBSYSTEM ROUTES
# =====================================================================

training_state = {
    "is_training": False,
    "current_model": None,
    "progress": "Idle",
    "epoch_str": "Epoch: --/--",
}


def run_background_training(model_name):
    """Target function for training model in a background thread."""
    global training_state
    try:
        training_state["is_training"] = True
        training_state["current_model"] = model_name
        training_state["progress"] = "Phase 1: Feature Extraction running..."
        training_state["epoch_str"] = "Phase 1/2"

        from src.train import Trainer

        trainer = Trainer(model_name, Config)
        trainer.train()

        training_state["progress"] = "Completed"
        training_state["epoch_str"] = "Finished"
    except Exception as e:
        training_state["progress"] = f"Error: {str(e)}"
        training_state["epoch_str"] = "Failed"
    finally:
        training_state["is_training"] = False


def get_log_content(model_name):
    """Helper to merge CSV logs into a terminal log display."""
    p1_path = os.path.join(Config.LOG_DIR, f"{model_name}_phase1_log.csv")
    p2_path = os.path.join(Config.LOG_DIR, f"{model_name}_phase2_log.csv")

    log_lines = []
    if os.path.exists(p1_path):
        try:
            with open(p1_path, "r", encoding="utf-8") as f:
                log_lines.append("--- PHASE 1: FEATURE EXTRACTION LOGS ---")
                log_lines.extend([line.strip() for line in f.readlines()])
        except Exception:
            pass
    if os.path.exists(p2_path):
        try:
            with open(p2_path, "r", encoding="utf-8") as f:
                log_lines.append("--- PHASE 2: FINE-TUNING LOGS ---")
                log_lines.extend([line.strip() for line in f.readlines()])
        except Exception:
            pass

    if log_lines:
        return "\n".join(log_lines)
    return "Initializing training logs..."


def get_epoch_string(model_name):
    """Helper to parse epoch progress dynamically from CSV logs."""
    p1_path = os.path.join(Config.LOG_DIR, f"{model_name}_phase1_log.csv")
    p2_path = os.path.join(Config.LOG_DIR, f"{model_name}_phase2_log.csv")

    if os.path.exists(p2_path):
        try:
            with open(p2_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                if len(lines) > 1:
                    return f"Phase 2 - Epoch {int(lines[-1].split(',')[0]) + 1}/{Config.PHASE2_EPOCHS}"
        except Exception:
            pass
        return "Phase 2 - Initializing"
    elif os.path.exists(p1_path):
        try:
            with open(p1_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                if len(lines) > 1:
                    return f"Phase 1 - Epoch {int(lines[-1].split(',')[0]) + 1}/{Config.PHASE1_EPOCHS}"
        except Exception:
            pass
        return "Phase 1 - Initializing"
    return "Epoch: --/--"


@app.route("/train-page", methods=["GET"])
def train_page():
    """Renders templates/train.html"""
    return render_template("train.html", **_page_context("train"))


@app.route("/train", methods=["POST"])
@app.route("/api/train", methods=["POST"])
def train():
    """Accepts JSON body and starts training model in background."""
    global training_state
    if IS_SERVERLESS:
        return (
            jsonify(
                {
                    "error": "Model training is disabled in serverless environments. Run locally with a dataset directory to train."
                }
            ),
            400,
        )

    try:
        data = request.get_json() or {}
        model_name = data.get("model_name", "").lower()

        if model_name not in Config.SUPPORTED_MODELS:
            return (
                jsonify(
                    {
                        "error": f"Unsupported model architecture. Choose from: {Config.SUPPORTED_MODELS}"
                    }
                ),
                400,
            )

        train_real = os.path.join(Config.TRAIN_DIR, "real")
        train_fake = os.path.join(Config.TRAIN_DIR, "fake")
        if not (os.path.exists(train_real) and os.path.exists(train_fake)):
            return (
                jsonify(
                    {
                        "error": "Dataset not found. Please download and place dataset in dataset/ folder."
                    }
                ),
                400,
            )

        if training_state["is_training"]:
            return (
                jsonify(
                    {
                        "error": f"Another model ({training_state['current_model']}) is already training."
                    }
                ),
                400,
            )

        thread = threading.Thread(target=run_background_training, args=(model_name,))
        thread.daemon = True
        thread.start()

        return jsonify(
            {
                "status": "started",
                "model_name": model_name,
                "message": "Training started in background. Check /train-status for updates.",
            }
        )
    except Exception as e:
        return jsonify({"error": f"Failed to launch training thread: {str(e)}"}), 500


@app.route("/train-status", methods=["GET"])
@app.route("/api/train-status", methods=["GET"])
def train_status():
    """Returns training progress status and parses logs."""
    model_name = training_state["current_model"]

    train_real = os.path.join(Config.TRAIN_DIR, "real")
    train_fake = os.path.join(Config.TRAIN_DIR, "fake")
    dataset_exists = os.path.exists(train_real) and os.path.exists(train_fake)

    if not model_name:
        return jsonify(
            {
                "is_training": False,
                "current_model": None,
                "progress": "Idle",
                "epoch_str": "Epoch: --/--",
                "last_log": "No active training logs.",
                "dataset_exists": dataset_exists,
            }
        )

    epoch_str = get_epoch_string(model_name)
    last_log = get_log_content(model_name)

    progress = training_state["progress"]
    if (
        not training_state["is_training"]
        and progress not in ["Completed", "Failed"]
        and not progress.startswith("Error")
    ):
        progress = "Completed"
        epoch_str = "Finished"

    return jsonify(
        {
            "is_training": training_state["is_training"],
            "current_model": model_name,
            "progress": progress,
            "epoch_str": epoch_str,
            "last_log": last_log,
            "dataset_exists": dataset_exists,
        }
    )


@app.route("/evaluate-page", methods=["GET"])
def evaluate_page():
    """Renders templates/evaluate.html"""
    return render_template("evaluate.html", **_page_context("evaluate"))


@app.route("/evaluate", methods=["POST"])
@app.route("/api/evaluate", methods=["POST"])
def evaluate():
    """Accepts JSON body and runs model evaluation on test dataset."""
    try:
        data = request.get_json() or {}
        model_name = data.get("model_name", "").lower()

        if model_name not in Config.SUPPORTED_MODELS:
            return jsonify({"error": "Unsupported model architecture selected."}), 400

        model_file = f"{model_name}_final.keras"
        model_filepath = os.path.join(Config.MODEL_SAVE_DIR, model_file)

        if not os.path.exists(model_filepath):
            return (
                jsonify(
                    {
                        "error": f"Trained weights file models/{model_file} not found. Please train the model first."
                    }
                ),
                404,
            )

        from src.evaluate import Evaluator
        evaluator = Evaluator(model_filepath, Config)
        metrics = evaluator.evaluate()
        return jsonify(metrics)
    except Exception as e:
        return jsonify({"error": f"Evaluation failed: {str(e)}"}), 500


@app.route("/model-comparison", methods=["GET"])
@app.route("/api/model-comparison", methods=["GET"])
def model_comparison():
    """Returns classification metrics comparing trained models and benchmarks."""
    try:
        from src.evaluate import Evaluator
        evaluator = Evaluator(None, Config)
        results = evaluator.compare_all_models()
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": f"Failed to retrieve model comparison data: {str(e)}"}), 500


@app.route("/models/<path:filename>", methods=["GET"])
def serve_models(filename):
    """Route to serve saved training diagnostic curve charts and evaluations from models/"""
    return send_from_directory(Config.MODEL_SAVE_DIR, filename)


@app.route("/history", methods=["GET"])
def get_history():
    """Returns the session history of predictions as JSON."""
    return jsonify(session.get("history", []))


@app.route("/clear-history", methods=["POST"])
def clear_history():
    """Clears the session history of predictions."""
    session["history"] = []
    session.modified = True
    return jsonify({"status": "cleared"})


@app.route("/dataset-status", methods=["GET"])
@app.route("/api/dataset-status", methods=["GET"])
def dataset_status():
    """Checks the dataset directories and counts files inside train/real and train/fake."""
    train_real_dir = os.path.join(Config.TRAIN_DIR, "real")
    train_fake_dir = os.path.join(Config.TRAIN_DIR, "fake")

    found = os.path.exists(train_real_dir) and os.path.exists(train_fake_dir)
    train_real_count = 0
    train_fake_count = 0

    if found:
        try:
            train_real_count = len(
                [
                    f
                    for f in os.listdir(train_real_dir)
                    if os.path.isfile(os.path.join(train_real_dir, f))
                    and not f.startswith(".")
                ]
            )
            train_fake_count = len(
                [
                    f
                    for f in os.listdir(train_fake_dir)
                    if os.path.isfile(os.path.join(train_fake_dir, f))
                    and not f.startswith(".")
                ]
            )
        except Exception:
            pass

    return jsonify(
        {
            "found": found,
            "train_real": train_real_count,
            "train_fake": train_fake_count,
        }
    )


@app.route("/model-files", methods=["GET"])
@app.route("/api/model-files", methods=["GET"])
def model_files():
    """Scans models/ folder for all *_final.keras files and returns them."""
    return jsonify({"trained_models": inference.get_available_models()})


@app.route("/static-model/<model_name>/<file_type>", methods=["GET"])
def serve_static_model_file(model_name, file_type):
    """Serves the corresponding curves, confusion_matrix, or roc_curve PNG from models/"""
    if file_type not in ["curves", "confusion_matrix", "roc_curve"]:
        return jsonify({"error": "Invalid file type requested."}), 400

    filename = f"{model_name}_{file_type}.png"
    filepath = os.path.join(Config.MODEL_SAVE_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": f"Image file {filename} not found."}), 404

    return send_from_directory(Config.MODEL_SAVE_DIR, filename)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5001"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    if not debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        threading.Thread(
            target=lambda: inference.load_model_once(Config.DEFAULT_MODEL),
            daemon=True,
        ).start()
    app.run(host=host, port=port, debug=debug)
