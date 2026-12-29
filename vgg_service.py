import io
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models" / "vgg16"

DATASETS = ["flora", "cats_dogs", "down_syndrome", "batik"]

loaded_models = {}


def get_model(dataset):
    if dataset not in loaded_models:
        model_path = MODELS / dataset / "model.h5"

        print(f"Loading VGG16: {dataset}", flush=True)

        loaded_models[dataset] = tf.keras.models.load_model(
            str(model_path),
            compile=False
        )

    return loaded_models[dataset]


class VGGHandler(BaseHTTPRequestHandler):

    def send_json(self, data, status=200):
        response = json.dumps(data).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def do_GET(self):
        if self.path == "/health":
            self.send_json({
                "status": "ready",
                "tensorflow": tf.__version__
            })
        else:
            self.send_json({"error": "Not found"}, 404)

    def do_POST(self):
        dataset = self.path.removeprefix("/predict/")

        if not self.path.startswith("/predict/") or dataset not in DATASETS:
            self.send_json({"error": "Dataset tidak valid"}, 400)
            return

        try:
            length = int(self.headers.get("Content-Length", 0))

            if not 0 < length <= 3_000_000:
                self.send_json({"error": "Ukuran input tidak valid"}, 400)
                return

            body = self.rfile.read(length)

            x = np.load(
                io.BytesIO(body),
                allow_pickle=False
            )

            if (
                x.ndim != 4
                or x.shape[1:] != (224, 224, 3)
                or not 1 <= x.shape[0] <= 3
                or not np.isfinite(x).all()
            ):
                self.send_json({"error": "Input tidak valid"}, 400)
                return

            x = x.astype(np.float32)

            model = get_model(dataset)

            prediction = np.asarray(
                model(x, training=False)
            )

            self.send_json({
                "dataset": dataset,
                "parameters": model.count_params(),
                "predictions": prediction.tolist()
            })

        except Exception as e:
            self.send_json({"error": str(e)}, 500)


if __name__ == "__main__":
    print("=== VGG16 INFERENCE SERVICE ===")
    print("TensorFlow:", tf.__version__)
    print("Server: http://127.0.0.1:8765")
    print("Status: READY", flush=True)

    server = HTTPServer(
        ("127.0.0.1", 8765),
        VGGHandler
    )

    server.serve_forever()