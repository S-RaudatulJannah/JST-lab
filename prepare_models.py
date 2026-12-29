from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import shutil
import hashlib

ROOT = Path(__file__).resolve().parent
PACKAGES = ROOT / "model_packages"
MODELS = ROOT / "models"


def find_zip(prefix):
    matches = [
        p for p in PACKAGES.glob("*.zip")
        if p.name.lower().startswith(prefix.lower())
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"ZIP tidak ditemukan atau duplikat: {prefix}"
        )

    return matches[0]


def find_member(z, name, folder=None):
    matches = []

    for info in z.infolist():
        path = PurePosixPath(info.filename.replace("\\", "/"))

        if info.is_dir():
            continue

        if path.name == name:
            if folder is None or folder in path.parts[:-1]:
                matches.append(info)

    if len(matches) > 1:
        raise RuntimeError(f"File duplikat: {name}")

    return matches[0] if matches else None


def extract_file(z, name, destination, folder=None, required=True):
    member = find_member(z, name, folder)

    if member is None:
        if required:
            raise FileNotFoundError(name)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        with z.open(member) as source:
            source_hash = hashlib.file_digest(source, "sha256").hexdigest()

        with destination.open("rb") as existing:
            existing_hash = hashlib.file_digest(existing, "sha256").hexdigest()

        if source_hash != existing_hash:
            raise FileExistsError(f"File berbeda: {destination}")

        return

    temporary = destination.with_name(destination.name + ".part")

    with z.open(member) as source:
        with temporary.open("wb") as target:
            shutil.copyfileobj(source, target)

    temporary.rename(destination)


def extract_model(z, arch, dataset, model_name,
                  required, optional=(), folder=None):

    destination = MODELS / arch / dataset

    extract_file(
        z, model_name,
        destination / ("model" + Path(model_name).suffix),
        folder
    )

    for name in required:
        extract_file(z, name, destination / name, folder)

    for name in optional:
        extract_file(
            z, name, destination / name,
            folder, required=False
        )

    print(f"[OK] {arch}/{dataset}", flush=True)


def prepare():
    print("Memulai penyusunan 16 model...", flush=True)

    # =========================
    # 1. MLP - Dila
    # =========================

    mlp = [
        ("flora", "flora_mlp_export", "mlp_flora.keras", True),
        ("cats_dogs", "cats_dogs_mlp_export", "mlp_cats_dogs.keras", False),
        ("down_syndrome", "down_syndrome_mlp_export", "mlp_down_syndrome.keras", False),
        ("batik", "batik_mlp_export", "mlp_batik.keras", True)
    ]

    for dataset, prefix, model, scaler in mlp:
        required = ["label_encoder.pkl", "preprocessing_config.json"]

        if scaler:
            required.append("scaler.pkl")

        with ZipFile(find_zip(prefix)) as z:
            extract_model(z, "mlp", dataset, model, required)

    # =========================
    # 2. MobileNetV2 - Rafina
    # =========================

    mobile = [
        ("flora", "Dataset_Dila.zip", "best_model_mobilenetv2.keras",
         "classification_report_bunga.txt", "test_evaluation.json"),

        ("cats_dogs", "Dataset_Rafina.zip", "best_model.keras",
         "classification_report_cats_dogs.txt", "test_evaluation.json"),

        ("down_syndrome", "Dataset_Naura.zip", "best_model_downsyndrome.keras",
         "classification_report_downsyndrome.txt", "training_metrics.json"),

        ("batik", "Dataset_Resti.zip", "best_model.keras",
         "classification_report_batik.txt", "test_evaluation.json")
    ]

    with ZipFile(find_zip("Rafina-MobileNetV2")) as outer:
        for dataset, nested, model, report, metrics in mobile:
            member = find_member(outer, nested)

            if member is None:
                raise FileNotFoundError(nested)

            with TemporaryDirectory() as temp:
                nested_path = Path(temp) / nested

                with outer.open(member) as source:
                    with nested_path.open("wb") as target:
                        shutil.copyfileobj(source, target)

                with ZipFile(nested_path) as z:
                    extract_model(
                        z, "mobilenetv2", dataset, model,
                        ["class_names.json", "preprocessing_config.json"],
                        [report, metrics, "dataset_split.json", "convert_audio.py"]
                    )

    # =========================
    # 3. VGG16 - Naura
    # =========================

    vgg = [
        ("flora", "VGG16_BungaAudio_Dila", "best_vgg16_dila.h5"),
        ("cats_dogs", "VGG16_CatsDogs_Rafina", "best_vgg16_cats_dogs.h5"),
        ("down_syndrome", "VGG16_DownSyndrome_Naura", "best_model_vgg16.h5"),
        ("batik", "VGG16_MotifBatik_Resti", "best_vgg16_batik.h5")
    ]

    for dataset, prefix, model in vgg:
        with ZipFile(find_zip(prefix)) as z:
            extract_model(
                z, "vgg16", dataset, model,
                ["class_indices.json", "preprocessing_config.json"],
                [
                    "labels.txt",
                    "evaluation_metrics.json",
                    "classification_report.txt",
                    "dataset_split_manifest.csv",
                    "README_integrasi.txt",
                    "convert_audio_dila.py"
                ]
            )

    # =========================
    # 4. CNN - Resti
    # =========================

    cnn = [
        ("flora", "hasil_dila", "model_cnn_dila.keras"),
        ("cats_dogs", "hasil_rafina", "model_cnn_rafina.keras"),
        ("down_syndrome", "hasil_naura", "model_cnn_naura.keras"),
        ("batik", "hasil_batik", "model_cnn_batik.keras")
    ]

    with ZipFile(find_zip("Hasil CNN")) as z:
        for dataset, folder, model in cnn:
            extract_model(
                z, "cnn", dataset, model,
                ["class_names.json", "preprocessing_config.json"],
                [
                    "hasil_evaluasi.json",
                    "classification_report.txt",
                    "riwayat_training.csv"
                ],
                folder
            )

    print("\n========================================")
    print("BERHASIL MENYUSUN 16 MODEL")
    print(f"Lokasi: {MODELS}")
    print("========================================")


if __name__ == "__main__":
    prepare()