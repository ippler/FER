import os
from pathlib import Path
from threading import Lock
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
import numpy as np
from fer_model import FERModel

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = Path(os.getenv("FER_CHECKPOINT_DIR", str(ROOT / "ckpt")))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
_model = None
_model_lock = Lock()

def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = FERModel(CHECKPOINT_DIR)
    return _model

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/health")
def health():
    try:
        # Load and restore the actual graph so readiness means inference weights are usable.
        get_model()
        import tensorflow as tf
        checkpoint = tf.train.latest_checkpoint(str(CHECKPOINT_DIR))
        return jsonify({"ok": True, "model_ready": True, "checkpoint": Path(checkpoint).name if checkpoint else None}), 200
    except Exception:
        app.logger.exception("Model readiness check failed")
        return jsonify({"ok": False, "model_ready": False, "error": "Model is not ready"}), 503

@app.post("/api/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "请提供图像文件"}), 400
    try:
        with Image.open(request.files["image"].stream) as source:
            image = source.convert("RGB")
            if image.width * image.height > 20_000_000:
                return jsonify({"error": "图片分辨率过大，请缩小后重试"}), 413
            result = get_model().predict(np.asarray(image))
        if result is None:
            return jsonify({"error": "没有检测到人脸，请正对镜头并改善光线"}), 422
        return jsonify(result)
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "无法读取图片，请更换 JPG 或 PNG 图片"}), 400
    except FileNotFoundError:
        return jsonify({"error": "原项目模型权重尚未就绪"}), 503
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "识别失败，请稍后重试"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
