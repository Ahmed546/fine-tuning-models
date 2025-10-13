from flask import Flask, request, jsonify
from .predictor import get_model


def create_app():
    app = Flask(__name__)

    model = get_model()  # load once on startup

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"}), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        # Accept JSON bodies with either: {"text": "..."} or {"texts": ["..", ".."]}
        data = request.get_json(force=True)
        text = data.get("text")
        texts = data.get("texts")

        if text is None and texts is None:
            return jsonify({"error": "Please provide 'text' (string) or 'texts' (list) in JSON body."}), 400

        input_data = text if text is not None else texts
        results = model.predict(input_data)
        return jsonify(results), 200

    return app


# Expose app for gunicorn: `gunicorn -w 4 -b 0.0.0.0:5000 app.app:app`
app = create_app()


# Local debug run: `python run.py` (run.py is at repo root)