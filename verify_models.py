import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

ARCHITECTURES = ["mlp", "mobilenetv2", "vgg16", "cnn"]

DATASETS = {
    "flora": 10,
    "cats_dogs": 2,
    "down_syndrome": 2,
    "batik": 20
}

MLP_INPUTS = {
    "flora": 3666,
    "cats_dogs": 1764,
    "down_syndrome": 1764,
    "batik": 54
}


def expected_input(architecture, dataset):
    if architecture == "mlp":
        return (MLP_INPUTS[dataset],)

    if architecture == "cnn":
        return (160, 160, 3)

    return (224, 224, 3)


def expected_output(architecture, dataset):
    if architecture == "mobilenetv2":
        if dataset in ["cats_dogs", "down_syndrome"]:
            return 1

    return DATASETS[dataset]


results = []

print("=" * 65)
print("VERIFIKASI 16 MODEL JST")
print("=" * 65)
print("TensorFlow :", tf.__version__)
print("NumPy      :", np.__version__)

total_start = time.perf_counter()
counter = 0

for architecture in ARCHITECTURES:
    for dataset in DATASETS:

        counter += 1
        model = None
        start = time.perf_counter()

        extension = ".h5" if architecture == "vgg16" else ".keras"

        model_path = (
            MODELS / architecture / dataset / f"model{extension}"
        )

        result = {
            "architecture": architecture,
            "dataset": dataset,
            "status": "FAIL",
            "input_shape": "",
            "output_shape": "",
            "parameters": "",
            "model_size_mb": "",
            "verification_time": "",
            "error": ""
        }

        print(f"\n[{counter}/16] {architecture.upper()} - {dataset}")

        try:
            if not model_path.exists():
                raise FileNotFoundError(model_path)

            # Memuat model hasil training asli
            model = tf.keras.models.load_model(
                str(model_path),
                compile=False
            )

            input_shape = expected_input(architecture, dataset)
            output_dim = expected_output(architecture, dataset)

            result["input_shape"] = str(model.input_shape)
            result["output_shape"] = str(model.output_shape)
            result["parameters"] = model.count_params()

            result["model_size_mb"] = round(
                model_path.stat().st_size / (1024 ** 2), 4
            )

            # Memeriksa dimensi input
            if tuple(model.input_shape[1:]) != input_shape:
                raise ValueError(
                    f"Input tidak sesuai: {model.input_shape}"
                )

            # Input dummy untuk menguji inference
            dummy_input = np.zeros(
                (1, *input_shape),
                dtype=np.float32
            )

            prediction = np.asarray(
                model(dummy_input, training=False)
            )

            # Memeriksa dimensi output
            if prediction.shape != (1, output_dim):
                raise ValueError(
                    f"Output tidak sesuai: {prediction.shape}"
                )

            # Memeriksa apakah prediksi valid
            if not np.isfinite(prediction).all():
                raise ValueError("Prediksi mengandung NaN atau Inf")

            if np.any(prediction < -1e-6) or np.any(prediction > 1 + 1e-6):
                raise ValueError("Probabilitas tidak valid")

            if output_dim > 1:
                if not np.allclose(
                    prediction.sum(axis=1),
                    1.0,
                    atol=1e-4
                ):
                    raise ValueError("Total probabilitas bukan 1")

            result["status"] = "PASS"

            print("Status     : PASS")
            print("Input      :", model.input_shape)
            print("Output     :", model.output_shape)
            print("Parameters :", model.count_params())
            print("Size       :", result["model_size_mb"], "MB")

        except Exception as e:
            result["error"] = str(e)

            print("Status     : FAIL")
            print("Error      :", e)

        finally:
            result["verification_time"] = round(
                time.perf_counter() - start, 3
            )

            results.append(result)

            del model
            tf.keras.backend.clear_session()
            gc.collect()


# Menyimpan hasil verifikasi
df = pd.DataFrame(results)

output_path = ROOT / "model_compatibility_results.csv"

df.to_csv(output_path, index=False)

passed = (df["status"] == "PASS").sum()
failed = (df["status"] == "FAIL").sum()

print("\n" + "=" * 65)
print("HASIL AKHIR VERIFIKASI")
print("=" * 65)

print(df[["architecture", "dataset", "status"]].to_string(index=False))

print(f"\nBerhasil    : {passed}/16")
print(f"Gagal       : {failed}/16")
print(f"Total waktu : {time.perf_counter() - total_start:.2f} detik")
print(f"Hasil CSV   : {output_path}")