import io
import json
import time
from functools import lru_cache
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from threading import RLock

import numpy as np

if __package__:
    from .model_registry import (
        ROOT, ARCHITECTURES, DATASETS, get_model_info
    )
    from .preprocessing import preprocess_input
else:
    from model_registry import (
        ROOT, ARCHITECTURES, DATASETS, get_model_info
    )
    from preprocessing import preprocess_input


VGG_SERVICE_URL = "http://127.0.0.1:8765"

prediction_lock = RLock()


# ====================================
# LOAD MODEL TENSORFLOW
# ====================================

@lru_cache(maxsize=12)
def load_local_model(architecture, dataset):

    import tensorflow as tf

    info = get_model_info(architecture, dataset)

    model_path = ROOT / info["model_path"]

    model = tf.keras.models.load_model(
        str(model_path),
        compile=False
    )

    return model


# ====================================
# VGG16 REMOTE INFERENCE
# ====================================

def predict_vgg(dataset, x):

    buffer = io.BytesIO()

    np.save(buffer, x, allow_pickle=False)

    request = Request(
        f"{VGG_SERVICE_URL}/predict/{dataset}",
        data=buffer.getvalue(),
        headers={
            "Content-Type": "application/octet-stream"
        },
        method="POST"
    )

    try:

        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read())

        return (
            np.asarray(result["predictions"], dtype=np.float32),
            result["parameters"]
        )

    except HTTPError as exc:
        message = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"VGG16 service error: {message}") from exc

    except URLError as exc:
        raise RuntimeError(
            "VGG16 service tidak aktif. Jalankan vgg_service.py."
        ) from exc


# ====================================
# PREDICTION OUTPUT PROCESSING
# ====================================

def process_output(output, info):

    output = np.asarray(output, dtype=np.float32)

    if not np.isfinite(output).all():
        raise ValueError("Output model tidak valid")

    if info["output_type"] == "sigmoid":

        if output.shape != (1, 1):
            raise ValueError("Dimensi output sigmoid tidak sesuai")

        probability = float(output[0, 0])

        if not 0 <= probability <= 1:
            raise ValueError("Probabilitas sigmoid tidak valid")

        probabilities = np.array([
            1 - probability,
            probability
        ])

        predicted_index = int(probability >= 0.5)

    else:

        if output.shape != (1, info["num_classes"]):
            raise ValueError("Dimensi output softmax tidak sesuai")

        probabilities = output[0]

        if np.any(probabilities < -1e-6) or np.any(probabilities > 1 + 1e-6):
            raise ValueError("Probabilitas softmax tidak valid")

        if not np.isclose(probabilities.sum(), 1, atol=1e-4):
            raise ValueError("Total probabilitas tidak sesuai")

        predicted_index = int(np.argmax(probabilities))

    labels = info["labels"]

    if len(probabilities) != len(labels):
        raise ValueError("Jumlah label dan probabilitas berbeda")

    all_predictions = [
        {
            "label": label,
            "probability": float(prob)
        }
        for label, prob in zip(labels, probabilities)
    ]

    all_predictions.sort(
        key=lambda item: item["probability"],
        reverse=True
    )

    return {
        "predicted_label": labels[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": all_predictions
    }


# ====================================
# MAIN PREDICTION FUNCTION
# ====================================

def predict(architecture, dataset, source):

    with prediction_lock:

        total_start = time.perf_counter()

        info = get_model_info(architecture, dataset)

        # 1. Preprocessing
        start = time.perf_counter()

        x = preprocess_input(
            architecture, dataset, source
        )

        preprocessing_ms = (
            time.perf_counter() - start
        ) * 1000

        # 2. Model inference
        start = time.perf_counter()

        if architecture == "vgg16":

            output, parameters = predict_vgg(dataset, x)

        else:

            model = load_local_model(
                architecture, dataset
            )

            output = np.asarray(
                model(x, training=False)
            )

            parameters = model.count_params()

        inference_path_ms = (
            time.perf_counter() - start
        ) * 1000

        # 3. Output processing
        result = process_output(output, info)

        result.update({
            "architecture": architecture,
            "architecture_name": info["architecture_name"],

            "dataset": dataset,
            "dataset_name": info["dataset_name"],

            "runtime": info["runtime"],
            "input_shape": list(x.shape),

            "parameters": int(parameters),
            "model_size_mb": info["model_size_mb"],

            "preprocessing_ms": round(preprocessing_ms, 3),
            "inference_path_ms": round(inference_path_ms, 3),

            "total_ms": round(
                (time.perf_counter() - total_start) * 1000, 3
            ),

            "academic_only": dataset == "down_syndrome"
        })

        return result


# ====================================
# COMPARE ALL ARCHITECTURES
# ====================================

def compare_models(dataset, source):

    results = []

    for architecture in ARCHITECTURES:

        try:

            result = predict(
                architecture, dataset, source
            )

            result["status"] = "success"

            results.append(result)

        except Exception as exc:

            results.append({
                "architecture": architecture,
                "dataset": dataset,
                "status": "error",
                "error": str(exc)
            })

    return results


# ====================================
# INFERENCE SELF TEST
# ====================================

def self_test():

    from PIL import Image
    from scipy.io import wavfile

    rng = np.random.default_rng(42)

    img = Image.fromarray(
        rng.integers(
            0, 256,
            size=(250, 220, 3),
            dtype=np.uint8
        )
    )

    img_buffer = io.BytesIO()

    img.save(img_buffer, format="PNG")

    sr = 16000

    t = np.arange(sr * 2) / sr

    audio = (
        0.35 * np.sin(2 * np.pi * 440 * t) * 32767
    ).astype(np.int16)

    audio_buffer = io.BytesIO()

    wavfile.write(audio_buffer, sr, audio)

    passed = 0

    for architecture in ARCHITECTURES:

        for dataset in DATASETS:

            print(f"\nTesting: {architecture}/{dataset}", flush=True)

            try:

                source = (
                    audio_buffer.getvalue()
                    if dataset == "flora"
                    else img_buffer.getvalue()
                )

                result = predict(
                    architecture, dataset, source
                )

                print("Status     : PASS")
                print("Runtime    :", result["runtime"])
                print("Input      :", result["input_shape"])
                print("Parameters :", result["parameters"])
                print("Output     :", len(result["probabilities"]))
                print("Total time :", result["total_ms"], "ms")

                passed += 1

            except Exception as exc:

                print("Status: FAIL")
                print("Error :", exc)

    print("\n" + "=" * 50)
    print(f"INFERENCE BERHASIL: {passed}/16")
    print("=" * 50)

    return passed == 16


if __name__ == "__main__":

    print("=== END-TO-END INFERENCE TEST ===", flush=True)

    if not self_test():
        raise SystemExit(1)