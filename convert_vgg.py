import gc
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
VGG_DIR = ROOT / "models" / "vgg16"

DATASETS = ["flora", "cats_dogs", "down_syndrome", "batik"]


def convert_models():
    print("TensorFlow:", tf.__version__)
    print("\n=== KONVERSI MODEL VGG16 ===")

    passed = 0

    for dataset in DATASETS:
        model = None

        folder = VGG_DIR / dataset
        original_path = folder / "model.h5"
        converted_path = folder / "model.keras"
        reference_path = folder / "conversion_reference.npz"

        print(f"\nMemproses: {dataset}")

        try:
            # Load model asli
            model = tf.keras.models.load_model(
                str(original_path),
                compile=False
            )

            print("Model asli berhasil dimuat")
            print("Input:", model.input_shape)
            print("Output:", model.output_shape)
            print("Parameters:", model.count_params())

            # Membuat input referensi dalam rentang 0-1
            rng = np.random.default_rng(42)

            x = rng.random(
                (3, 224, 224, 3)
            ).astype(np.float32)

            # Prediksi model asli
            y = np.asarray(model(x, training=False))

            # Simpan model dalam format Keras
            model.save(str(converted_path))

            # Simpan input dan output referensi
            np.savez_compressed(
                reference_path,
                inputs=x,
                predictions=y,
                parameters=model.count_params()
            )

            print("Disimpan:", converted_path)
            print("Status: PASS")
            passed += 1

        except Exception as e:
            print("Status: FAIL")
            print("Error:", e)

        finally:
            del model
            tf.keras.backend.clear_session()
            gc.collect()

    print(f"\nKonversi berhasil: {passed}/4")


def verify_converted_models():
    print("TensorFlow:", tf.__version__)
    print("\n=== VERIFIKASI HASIL KONVERSI ===")

    passed = 0

    for dataset in DATASETS:
        model = None

        folder = VGG_DIR / dataset

        print(f"\nMemeriksa: {dataset}")

        try:
            model = tf.keras.models.load_model(
                str(folder / "model.keras"),
                compile=False
            )

            with np.load(folder / "conversion_reference.npz") as reference:
                x = reference["inputs"]
                original_pred = reference["predictions"]
                original_params = int(reference["parameters"].item())

            converted_pred = np.asarray(
                model(x, training=False)
            )

            same_shape = (
                original_pred.shape == converted_pred.shape
            )

            if not same_shape:
                raise ValueError("Dimensi output berbeda")

            same_parameters = (
                original_params == model.count_params()
            )

            same_prediction = np.allclose(
                original_pred,
                converted_pred,
                rtol=1e-4,
                atol=1e-5
            )

            same_class = np.array_equal(
                np.argmax(original_pred, axis=1),
                np.argmax(converted_pred, axis=1)
            )

            max_difference = np.max(
                np.abs(original_pred - converted_pred)
            )

            print("Input:", model.input_shape)
            print("Output:", model.output_shape)
            print("Parameter sama:", same_parameters)
            print("Prediksi konsisten:", same_prediction)
            print("Kelas prediksi sama:", same_class)
            print("Selisih maksimum:", max_difference)

            if same_parameters and same_prediction and same_class:
                print("Status: PASS")
                passed += 1
            else:
                print("Status: FAIL")

        except Exception as e:
            print("Status: FAIL")
            print("Error:", e)

        finally:
            del model
            tf.keras.backend.clear_session()
            gc.collect()

    print(f"\nVerifikasi berhasil: {passed}/4")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Gunakan argumen: convert atau verify")

    elif sys.argv[1] == "convert":
        convert_models()

    elif sys.argv[1] == "verify":
        verify_converted_models()   