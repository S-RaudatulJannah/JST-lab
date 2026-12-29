from pathlib import Path
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from PIL import Image

from website.model_registry import (
    ARCHITECTURES,
    DATASETS,
    list_models
)

from website.inference import predict, compare_models


BASE_DIR = Path(__file__).resolve().parent

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = FastAPI(
    title="JST Classification System",
    description="Klasifikasi menggunakan MLP, MobileNetV2, VGG16, dan CNN.",
    version="1.0.0"
)
from website.experiment_reports import router as experiment_router

app.include_router(experiment_router)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)


# ====================================
# VALIDASI INPUT
# ====================================

def validate_dataset(dataset, academic_confirmed):

    if dataset not in DATASETS:
        raise HTTPException(
            status_code=400,
            detail="Dataset tidak tersedia"
        )

    if dataset == "down_syndrome" and not academic_confirmed:
        raise HTTPException(
            status_code=400,
            detail=(
                "Konfirmasi penggunaan sampel dataset akademik "
                "diperlukan. Sistem ini bukan alat diagnosis medis."
            )
        )


def read_upload(file, dataset):

    filename = file.filename or ""

    suffix = Path(filename).suffix.lower()

    data = file.file.read(MAX_UPLOAD_BYTES + 1)

    if not data:
        raise HTTPException(
            status_code=400,
            detail="File kosong"
        )

    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Ukuran file maksimal 20 MB"
        )

    # Validasi file audio
    if dataset == "flora":

        if suffix != ".wav":
            raise HTTPException(
                status_code=400,
                detail="Dataset Flora membutuhkan file WAV"
            )

        if data[:4] not in (b"RIFF", b"RIFX", b"RF64") or data[8:12] != b"WAVE":
            raise HTTPException(
                status_code=400,
                detail="Format audio WAV tidak valid"
            )

    # Validasi file gambar
    else:

        if suffix not in [".jpg", ".jpeg", ".png", ".bmp"]:
            raise HTTPException(
                status_code=400,
                detail="Gunakan file JPG, JPEG, PNG, atau BMP"
            )

        try:

            with Image.open(BytesIO(data)) as img:

                if img.format not in ["JPEG", "PNG", "BMP"]:
                    raise ValueError("Format gambar tidak didukung")

                if img.width * img.height > 25_000_000:
                    raise ValueError("Resolusi gambar terlalu besar")

                img.verify()

        except Exception:

            raise HTTPException(
                status_code=400,
                detail="File gambar tidak valid atau terlalu besar"
            )

    return data


# ====================================
# HOMEPAGE
# ====================================

@app.get("/")
def home():

    template = BASE_DIR / "templates" / "index.html"

    if template.exists():
        return FileResponse(template)

    return {
        "message": "JST Classification System",
        "status": "Backend ready",
        "architectures": len(ARCHITECTURES),
        "datasets": len(DATASETS),
        "total_models": len(ARCHITECTURES) * len(DATASETS)
    }


# ====================================
# HEALTH CHECK
# ====================================

@app.get("/api/health")
def health():

    return {
        "status": "ready",
        "architectures": len(ARCHITECTURES),
        "datasets": len(DATASETS),
        "total_models": 16
    }


# ====================================
# DATASET INFORMATION
# ====================================

@app.get("/api/datasets")
def get_datasets():

    return {
        "datasets": [
            {
                "id": dataset,
                **info
            }
            for dataset, info in DATASETS.items()
        ]
    }


# ====================================
# MODEL INFORMATION
# ====================================

@app.get("/api/models")
def get_models():

    models = []

    for info in list_models():

        models.append({
            "architecture": info["architecture"],
            "architecture_name": info["architecture_name"],

            "dataset": info["dataset"],
            "dataset_name": info["dataset_name"],

            "input_type": info["input_type"],
            "input_shape": info["input_shape"],

            "num_classes": info["num_classes"],
            "labels": info["labels"],

            "output_type": info["output_type"],
            "model_size_mb": info["model_size_mb"],

            "runtime": info["runtime"]
        })

    return {
        "total": len(models),
        "models": models
    }


# ====================================
# SINGLE MODEL PREDICTION
# ====================================

@app.post("/api/predict")
def predict_api(
    dataset: str = Form(...),
    architecture: str = Form(...),
    academic_confirmed: bool = Form(False),
    file: UploadFile = File(...)
):

    validate_dataset(dataset, academic_confirmed)

    if architecture not in ARCHITECTURES:

        raise HTTPException(
            status_code=400,
            detail="Arsitektur tidak tersedia"
        )

    source = read_upload(file, dataset)

    try:

        result = predict(
            architecture=architecture,
            dataset=dataset,
            source=source
        )

        return {
            "status": "success",
            "filename": file.filename,
            "result": result
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except RuntimeError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    except Exception as exc:

        print(f"Prediction error: {exc}", flush=True)

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat melakukan prediksi"
        ) from exc


# ====================================
# FOUR MODELS COMPARISON
# ====================================

@app.post("/api/compare")
def compare_api(
    dataset: str = Form(...),
    academic_confirmed: bool = Form(False),
    file: UploadFile = File(...)
):

    validate_dataset(dataset, academic_confirmed)

    source = read_upload(file, dataset)

    results = compare_models(
        dataset=dataset,
        source=source
    )

    successful = sum(
        item["status"] == "success"
        for item in results
    )

    return {
        "status": (
            "success" if successful == 4
            else "partial" if successful > 0
            else "error"
        ),
        "dataset": dataset,
        "filename": file.filename,
        "successful_models": successful,
        "total_models": 4,
        "results": results
    }
