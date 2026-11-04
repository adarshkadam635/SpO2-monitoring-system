"""Local ECG research dashboard. Run with .venv/Scripts/python app.py."""
import json
import os
import threading
from functools import lru_cache
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from ecg import ROOT, FS, PACED, SYMBOLS, WINDOW, annotations, preprocess, records, signal, window
from ecg_image import image_samples
from inference import ECGModel

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024 + 64 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True
inference_lock = threading.Lock()


@app.after_request
def prevent_stale_dashboard(response):
    # This local workspace is edited while running. Keep its HTML and JS in sync.
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@lru_cache(maxsize=1)
def load_model():
    path = ROOT / "model" / "ecg_weights.npz"
    if not path.is_file() or not (ROOT / "model" / "metrics.json").is_file():
        raise FileNotFoundError("Model not trained. Run: python train.py")
    return ECGModel(path)


def predict(samples):
    x = preprocess(samples)
    with inference_lock:
        probability = load_model().predict(x)
    return {"abnormal_probability": probability,
            "prediction": "Abnormal" if probability >= .5 else "Normal",
            "threshold": .5}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    path = ROOT / "model" / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    return jsonify(model_ready=bool(report) and (ROOT / "model" / "ecg_weights.npz").is_file(),
                   records=records(), report=report, sample_rate=FS, spo2=None,
                   image_max_bytes=4 * 1024 * 1024 if os.environ.get("VERCEL") else 8 * 1024 * 1024)


@app.get("/api/record/<record>")
def record_info(record):
    anns = annotations(record)
    length = len(signal(record))
    eligible = [i for i, (pos, _) in enumerate(anns)
                if WINDOW // 2 <= pos <= length - WINDOW // 2]
    if not eligible:
        raise ValueError("Recording has no complete analysis windows")
    return jsonify(record=record, beats=len(anns), eligible_beats=len(eligible), first_beat=eligible[0], last_beat=eligible[-1],
                   paced=record in PACED)


@app.get("/api/record/<record>/beat/<int:beat>")
def analyze_beat(record, beat):
    if record in PACED:
        raise ValueError("Paced recordings are excluded from this model's supported scope")
    samples, center, symbol = window(record, beat)
    result = predict(samples)
    result.update(record=record, beat=beat, sample=center, time_seconds=center / FS,
                  samples=samples.tolist(), annotation=symbol,
                  actual="Normal" if SYMBOLS[symbol] == 0 else "Abnormal",
                  source="MIT-BIH recording replay", sample_rate=FS)
    return jsonify(result)


@app.post("/api/analyze")
def analyze():
    if request.content_length and request.content_length > 256 * 1024:
        raise ValueError("JSON upload must be at most 256 KB")
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("samples"), list):
        raise ValueError("Expected JSON with a samples array")
    if body.get("sample_rate") != FS:
        raise ValueError("sample_rate must be 360 Hz")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in body["samples"]):
        raise ValueError("Samples must be numeric values, not strings or booleans")
    try:
        result = predict(body["samples"])
    except (TypeError, OverflowError) as exc:
        raise ValueError("Samples must be finite numbers") from exc
    result.update(samples=body["samples"], source="Uploaded ECG window", sample_rate=FS,
                  record="Upload", annotation=None, actual=None)
    return jsonify(result)


@app.post("/api/analyze-image")
def analyze_image():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        raise ValueError("Choose an ECG image to upload")
    if request.form.get("duration_seconds") != "2":
        raise ValueError("Confirm that the cropped ECG trace spans exactly 2 seconds")
    limit = 4 * 1024 * 1024 if os.environ.get("VERCEL") else 8 * 1024 * 1024
    if upload.content_length > limit:
        raise ValueError(f"Image must be at most {limit // 1024 // 1024} MB")
    data = upload.stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Image must be at most {limit // 1024 // 1024} MB")
    from io import BytesIO
    samples = image_samples(BytesIO(data))
    result = predict(samples)
    result.update(samples=samples, source="Digitized ECG image", sample_rate=FS,
                  record="Upload", annotation=None, actual=None, input_type="image",
                  warning="Approximate trace digitization; this model was trained on digital ECG, "
                          "not images. Image accuracy has not been evaluated.")
    return jsonify(result)


@app.errorhandler(ValueError)
def bad_request(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(FileNotFoundError)
def unavailable(error):
    return jsonify(error=str(error)), 503


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
