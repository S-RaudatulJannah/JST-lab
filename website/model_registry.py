import json
from pathlib import Path
from functools import lru_cache

import joblib


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

ARCHITECTURES = {
    "mlp": "MLP",
    "mobilenetv2": "MobileNetV2",
    "vgg16": "VGG16",
    "cnn": "CNN"
}

DATASETS = {
    "flora": {
        "name": "Flora Vokal",
        "type": "audio",
        "num_classes": 10
    },
    "cats_dogs": {
        "name": "Cats and Dogs",
        "type": "image",
        "num_classes": 2
    },
    "down_syndrome": {
        "name": "Down Syndrome",
        "type": "image",
        "num_classes": 2
    },
    "batik": {
        "name": "Motif Batik",
        "type": "image",
        "num_classes": 20
    }
}

MLP_INPUTS = {
    "flora": 3666,
    "cats_dogs": 1764,
    "down_syndrome": 1764,
    "batik": 54
}


def read_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def get_input_shape(architecture, dataset):
    if architecture == "mlp":
        return [MLP_INPUTS[dataset]]

    if architecture == "cnn":
        return [160, 160, 3]

    return [224, 224, 3]


def load_labels(architecture, folder):

    # MLP menggunakan LabelEncoder
    if architecture == "mlp":
        encoder = joblib.load(folder / "label_encoder.pkl")
        labels = list(encoder.classes_)

    # VGG16 menggunakan class_indices.json
    elif architecture == "vgg16":
        indices = read_json(folder / "class_indices.json")

        ordered = sorted(
            indices.items(),
            key=lambda item: int(item[1])
        )

        if [int(index) for _, index in ordered] != list(range(len(ordered))):
            raise ValueError("Indeks kelas VGG16 tidak berurutan")

        labels = [name for name, index in ordered]

    # MobileNetV2 dan CNN menggunakan class_names.json
    else:
        data = read_json(folder / "class_names.json")

        if isinstance(data, dict):
            labels = data["class_names"]
        else:
            labels = data

    if not isinstance(labels, list):
        raise ValueError("Format label tidak sesuai")

    return [str(label) for label in labels]


@lru_cache(maxsize=16)
def get_model_info(architecture, dataset):

    if architecture not in ARCHITECTURES:
        raise ValueError("Arsitektur tidak tersedia")

    if dataset not in DATASETS:
        raise ValueError("Dataset tidak tersedia")

    folder = MODELS_DIR / architecture / dataset

    # VGG16 tetap menggunakan model H5 asli
    extension = ".h5" if architecture == "vgg16" else ".keras"
    model_path = folder / f"model{extension}"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    labels = load_labels(architecture, folder)

    expected_classes = DATASETS[dataset]["num_classes"]

    if len(labels) != expected_classes:
        raise ValueError(
            f"Jumlah label tidak sesuai: {len(labels)}"
        )

    if len(set(labels)) != len(labels):
        raise ValueError("Label kelas duplikat")

    preprocessing = read_json(
        folder / "preprocessing_config.json"
    )

    scaler_path = folder / "scaler.pkl"

    requires_scaler = (
        architecture == "mlp"
        and dataset in ["flora", "batik"]
    )

    if requires_scaler:
        if not scaler_path.exists():
            raise FileNotFoundError(scaler_path)

        scaler = joblib.load(scaler_path)

        if scaler.n_features_in_ != MLP_INPUTS[dataset]:
            raise ValueError("Dimensi scaler tidak sesuai")

    output_type = "softmax"

    if (
        architecture == "mobilenetv2"
        and dataset in ["cats_dogs", "down_syndrome"]
    ):
        output_type = "sigmoid"

    return {
        "architecture": architecture,
        "architecture_name": ARCHITECTURES[architecture],

        "dataset": dataset,
        "dataset_name": DATASETS[dataset]["name"],

        "input_type": DATASETS[dataset]["type"],
        "input_shape": get_input_shape(architecture, dataset),

        "num_classes": expected_classes,
        "labels": labels,
        "output_type": output_type,

        "model_path": str(model_path.relative_to(ROOT)),

        "model_size_mb": round(
            model_path.stat().st_size / (1024 ** 2), 4
        ),

        "scaler_path": (
            str(scaler_path.relative_to(ROOT))
            if requires_scaler else None
        ),

        "runtime": (
            "vgg_service"
            if architecture == "vgg16"
            else "tensorflow"
        ),

        "preprocessing": preprocessing
    }


def list_models():
    return [
        get_model_info(architecture, dataset)
        for architecture in ARCHITECTURES
        for dataset in DATASETS
    ]


if __name__ == "__main__":

    print("=== VERIFIKASI MODEL REGISTRY ===")

    results = []
    errors = []

    for architecture in ARCHITECTURES:
        for dataset in DATASETS:

            try:
                info = get_model_info(architecture, dataset)

                # Mengumpulkan kode konversi audio asli
                # untuk pemeriksaan preprocessing
                folder = MODELS_DIR / architecture / dataset

                converter_sources = {}

                for filename in [
                    "convert_audio.py",
                    "convert_audio_dila.py"
                ]:
                    path = folder / filename

                    if path.exists():
                        converter_sources[filename] = path.read_text(
                            encoding="utf-8",
                            errors="replace"
                        )

                results.append({
                    **info,
                    "converter_sources": converter_sources
                })

                print(
                    f"[PASS] {architecture}/{dataset}"
                    f" | Classes: {info['num_classes']}"
                    f" | Runtime: {info['runtime']}"
                )

            except Exception as e:
                errors.append({
                    "architecture": architecture,
                    "dataset": dataset,
                    "error": str(e)
                })

                print(
                    f"[FAIL] {architecture}/{dataset}: {e}"
                )

    output_path = ROOT / "integration_metadata.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {"models": results, "errors": errors},
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nRegistry berhasil: {len(results)}/16")
    print("Metadata:", output_path)