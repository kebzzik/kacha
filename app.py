"""Сервер дашборда КАЧА-ПРОГНОЗ. Запуск: python app.py. Браузер: http://127.0.0.1:5000/"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from flask import Flask, send_file, send_from_directory, jsonify, request

STATIC_DIR = PROJECT_ROOT / "static"
if not STATIC_DIR.exists():
    STATIC_DIR = PROJECT_ROOT

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")


@app.route("/")
def index():
    return send_from_directory(str(PROJECT_ROOT), "dashboard.html")


def _send_static(filename, fallback_dir=None):
    for directory in (STATIC_DIR, PROJECT_ROOT, fallback_dir):
        if directory is None:
            continue
        path = Path(directory) / filename
        if path.is_file():
            return send_from_directory(str(directory), filename)
    from flask import abort
    abort(404)


@app.route("/water.png")
def serve_water():
    return _send_static("water.png")


@app.route("/background.jpg")
def serve_background():
    return _send_static("background.jpg")




@app.route("/api/predict")
def api_predict():
    try:
        horizon = request.args.get("horizon", "24", type=str)
        h = int(horizon)
        if h not in (6, 24, 72):
            return jsonify({"error": "horizon должен быть 6, 24 или 72"}), 400
    except (ValueError, TypeError):
        return jsonify({"error": "Неверный параметр horizon"}), 400

    chart_json = PROJECT_ROOT / "outputs" / "plots" / f"validation_chart_H{h}.json"
    if chart_json.exists():
        try:
            with open(chart_json, "r", encoding="utf-8") as f:
                payload = json.load(f)
            labels = payload.get("labels") or []
            actual_list = payload.get("actual") or []
            data_list = payload.get("data") or []
            if labels and (data_list or actual_list):
                n = min(h, len(labels))
                labels = labels[-n:]
                actual_list = (actual_list + [None] * n)[-n:]
                data_list = (data_list + [None] * n)[-n:]
                return jsonify({"labels": labels, "data": data_list, "actual": actual_list})
        except Exception:
            pass

    try:
        from train import get_validation_chart_data
        labels, actual, data = get_validation_chart_data(horizon_hours=h)
    except FileNotFoundError:
        return jsonify({"error": "Модель не найдена. Сначала запустите train.py."}), 503
    except KeyError:
        return jsonify({"error": f"Горизонт H={h} не обучен в модели."}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if not labels or not data:
        return jsonify({"error": "Нет данных для графика. Запустите train.py и перезапустите сервер."}), 500

    import math
    def to_json_num(x):
        if x is None:
            return None
        try:
            v = float(x)
            return None if math.isnan(v) else v
        except (TypeError, ValueError):
            return None
    actual_list = [to_json_num(x) for x in (actual or [])]
    data_list = [to_json_num(x) for x in (data or [])]
    if len(actual_list) != len(labels):
        actual_list = (actual_list + [None] * len(labels))[:len(labels)]
    if len(data_list) != len(labels):
        return jsonify({"error": "Несовпадение длины данных для графика."}), 500
    return jsonify({"labels": labels, "data": data_list, "actual": actual_list})


@app.route("/api/predict/csv")
def api_predict_csv():
    try:
        horizon = request.args.get("horizon", "24", type=str)
        h = int(horizon)
        if h not in (6, 24, 72):
            return jsonify({"error": "horizon должен быть 6, 24 или 72"}), 400
    except (ValueError, TypeError):
        return jsonify({"error": "Неверный параметр horizon"}), 400

    out_path = PROJECT_ROOT / "outputs" / f"prediction_H{h}.csv"
    if not out_path.exists():
        try:
            from predict import run_inference
            out_path = run_inference(horizon_hours=h)
        except Exception as e:
            return jsonify({"error": str(e)}), 503

    return send_file(
        out_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"prediction_H{h}.csv",
    )


if __name__ == "__main__":
    print("Откройте в браузере: http://127.0.0.1:5000/")
    app.run(host="127.0.0.1", port=5000, debug=False)
