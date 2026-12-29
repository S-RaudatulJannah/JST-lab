from io import BytesIO
from pathlib import Path
from functools import lru_cache

import numpy as np
import joblib
from PIL import Image, ImageOps

if __package__:
    from .model_registry import (
        ROOT, ARCHITECTURES, DATASETS, get_model_info
    )
else:
    from model_registry import (
        ROOT, ARCHITECTURES, DATASETS, get_model_info
    )


# ====================================
# INPUT FILE DAN SCALER
# ====================================

def read_input(source):
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        data = Path(source).read_bytes()

    if not data:
        raise ValueError("File kosong")

    return data


def pil_rgb(data, exif=False, white_alpha=False):
    with Image.open(BytesIO(data)) as img:
        img.seek(0)

        if exif:
            img = ImageOps.exif_transpose(img)

        if white_alpha and (
            "A" in img.getbands() or "transparency" in img.info
        ):
            rgba = img.convert("RGBA")

            bg = Image.new(
                "RGBA", rgba.size, (255, 255, 255, 255)
            )

            return Image.alpha_composite(bg, rgba).convert("RGB")

        return img.convert("RGB")


@lru_cache(maxsize=2)
def load_scaler(relative_path):
    return joblib.load(ROOT / relative_path)


# ====================================
# MLP IMAGE PREPROCESSING
# ====================================

def mlp_image(data, dataset, cfg):

    from skimage.color import rgb2gray
    from skimage.feature import hog, local_binary_pattern

    img = pil_rgb(
        data,
        exif=cfg["exif_transpose"],
        white_alpha=dataset in ("down_syndrome", "batik")
    )

    img = img.resize(
        (cfg["image_width"], cfg["image_height"]),
        Image.Resampling.BILINEAR
    )

    rgb = np.asarray(img, dtype=np.float32) / cfg["pixel_divisor"]

    gray = rgb2gray(rgb)

    # HOG untuk Cats and Dogs dan Down Syndrome
    if dataset != "batik":

        options = dict(cfg["hog"])

        options["pixels_per_cell"] = tuple(
            options["pixels_per_cell"]
        )

        options["cells_per_block"] = tuple(
            options["cells_per_block"]
        )

        return hog(gray, **options).astype(np.float32)

    # Multiscale LBP untuk Batik
    gray = np.clip(
        np.rint(gray * 255), 0, 255
    ).astype(np.uint8)

    histograms = []

    for scale in cfg["lbp"]["scales"]:

        lbp = local_binary_pattern(
            gray,
            P=scale["points"],
            R=scale["radius"],
            method=cfg["lbp"]["method"]
        )

        hist = np.bincount(
            lbp.ravel().astype(np.int32),
            minlength=scale["histogram_bins"]
        ).astype(np.float32)

        hist /= max(
            hist.sum(),
            cfg["lbp"]["histogram_epsilon"]
        )

        histograms.append(hist)

    return np.concatenate(histograms).astype(np.float32)


# ====================================
# AUDIO LOADING
# ====================================

def load_audio(data, sample_rate):

    import librosa

    y, sr = librosa.load(
        BytesIO(data),
        sr=sample_rate,
        mono=True
    )

    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Audio kosong atau tidak valid")

    return y, sr


# ====================================
# MLP AUDIO PREPROCESSING
# ====================================

def mlp_audio(data, cfg):

    import librosa

    y, sr = load_audio(data, cfg["sample_rate"])

    if np.max(np.abs(y)) < 1e-8:
        raise ValueError("Audio terlalu hening")

    y, _ = librosa.effects.trim(
        y,
        top_db=cfg["top_db"],
        frame_length=cfg["trim_frame_length"],
        hop_length=cfg["trim_hop_length"]
    )

    if not y.size or np.max(np.abs(y)) < 1e-8:
        raise ValueError("Audio kosong setelah trimming")

    y = (y / np.max(np.abs(y))).astype(np.float32)

    target = cfg["target_length"]

    y = np.pad(
        y,
        (0, max(0, target - len(y)))
    )[:target].astype(np.float32)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=cfg["n_mfcc"],
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        center=cfg["center"]
    )

    delta = librosa.feature.delta(mfcc, order=1)

    delta2 = librosa.feature.delta(mfcc, order=2)

    return np.vstack([
        mfcc, delta, delta2
    ]).flatten().astype(np.float32)


# ====================================
# MOBILENETV2 AUDIO PREPROCESSING
# ====================================

def mobile_audio(data, cfg):

    import librosa
    from matplotlib import colormaps

    y, sr = load_audio(
        data, cfg["audio"]["sample_rate"]
    )

    p = cfg["ekstraksi_fitur"]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=p["n_fft"],
        hop_length=p["hop_length"],
        n_mels=p["n_mels"],
        power=p["power"],
        center=p["center"],
        fmin=p["fmin"],
        fmax=p["fmax"]
    )

    db = librosa.power_to_db(
        mel,
        ref=np.max,
        top_db=p["top_db"]
    )

    normalized = (
        (db - db.min()) /
        (db.max() - db.min() + 1e-8)
    )

    rgb = (
        colormaps["magma"](normalized)[:, :, :3] * 255
    ).astype(np.uint8)

    img = Image.fromarray(rgb).resize(
        (224, 224),
        Image.Resampling.LANCZOS
    )

    return np.asarray(img, dtype=np.float32)


# ====================================
# VGG16 AUDIO PREPROCESSING
# ====================================

def vgg_audio(data, cfg):

    import librosa

    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    p = cfg["audio_to_image"]

    y, sr = load_audio(data, p["sr"])

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=p["n_mels"]
    )

    db = librosa.power_to_db(mel, ref=np.max)

    fig = Figure(figsize=tuple(p["figsize"]))

    FigureCanvasAgg(fig)

    ax = fig.subplots()

    ax.imshow(
        db,
        aspect="auto",
        origin=p["origin"],
        cmap=p["colormap"]
    )

    ax.axis("off")

    fig.subplots_adjust(**p["subplots_adjust"])

    buf = BytesIO()

    fig.savefig(
        buf,
        format="png",
        dpi=p["dpi"],
        bbox_inches="tight",
        pad_inches=0
    )

    fig.clear()

    img = pil_rgb(buf.getvalue()).resize(
        (224, 224),
        Image.Resampling.NEAREST
    )

    return np.asarray(img, dtype=np.float32) / 255.0


# ====================================
# CNN AUDIO PREPROCESSING
# ====================================

def cnn_audio(data):

    from scipy.io import wavfile
    from scipy import signal

    sr, audio = wavfile.read(BytesIO(data))

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if len(audio) < 32 or not np.isfinite(audio).all():
        raise ValueError("Audio terlalu pendek atau tidak valid")

    if np.issubdtype(audio.dtype, np.integer):

        info = np.iinfo(audio.dtype)

        audio = audio.astype(np.float32) / max(
            abs(int(info.min)), int(info.max)
        )

    else:
        audio = audio.astype(np.float32)

    audio = audio - np.mean(audio)

    peak = np.max(np.abs(audio))

    if peak > 0:
        audio = audio / peak

    nperseg = min(1024, len(audio))

    noverlap = min(nperseg // 2, nperseg - 1)

    _, _, spectrum = signal.spectrogram(
        audio,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap,
        mode="magnitude"
    )

    spectrum = np.log1p(spectrum * 1000)

    low = spectrum.min()
    high = spectrum.max()

    if high > low:

        spectrum = (
            (spectrum - low) /
            (high - low) * 255
        )

    else:
        spectrum = np.zeros_like(spectrum)

    img = Image.fromarray(
        np.uint8(spectrum * 1.0)
    )

    img = img.resize(
        (160, 160),
        Image.Resampling.BILINEAR
    ).convert("RGB")

    return np.asarray(img, dtype=np.float32)


# ====================================
# DEEP LEARNING IMAGE PREPROCESSING
# ====================================

def deep_image(data, architecture, dataset):

    # VGG16 menggunakan normalisasi eksternal
    if architecture == "vgg16":

        img = pil_rgb(data).resize(
            (224, 224),
            Image.Resampling.NEAREST
        )

        return np.asarray(img, dtype=np.float32) / 255.0

    import tensorflow as tf

    # Pembersihan gambar khusus MobileNetV2 Batik
    if architecture == "mobilenetv2" and dataset == "batik":

        img = pil_rgb(data, exif=True)

        buf = BytesIO()

        img.save(buf, format="JPEG", quality=95)

        data = buf.getvalue()

    image = tf.io.decode_image(
        data,
        channels=3,
        expand_animations=False
    )

    size = (160, 160) if architecture == "cnn" else (224, 224)

    image = tf.image.resize(
        image,
        size,
        method="bilinear",
        antialias=False
    )

    # Normalisasi MobileNetV2 dan CNN
    # sudah berada di dalam model
    return image.numpy().astype(np.float32)


# ====================================
# MAIN PREPROCESSING FUNCTION
# ====================================

def preprocess_input(architecture, dataset, source):

    info = get_model_info(architecture, dataset)

    cfg = info["preprocessing"]

    data = read_input(source)

    # Audio
    if dataset == "flora":

        if architecture == "mlp":
            x = mlp_audio(data, cfg)

        elif architecture == "mobilenetv2":
            x = mobile_audio(data, cfg)

        elif architecture == "vgg16":
            x = vgg_audio(data, cfg)

        else:
            x = cnn_audio(data)

    # Image MLP
    elif architecture == "mlp":

        x = mlp_image(data, dataset, cfg)

    # Image MobileNetV2, VGG16, CNN
    else:

        x = deep_image(data, architecture, dataset)

    x = np.asarray(x, dtype=np.float32)

    if x.shape != tuple(info["input_shape"]):

        raise ValueError(
            f"Dimensi input salah: {x.shape}"
        )

    # Tambahkan dimensi batch
    x = x[np.newaxis, ...]

    # StandardScaler untuk MLP Flora dan Batik
    if info["scaler_path"]:

        scaler = load_scaler(info["scaler_path"])

        x = scaler.transform(x).astype(np.float32)

    if (
        x.shape != (1, *info["input_shape"])
        or not np.isfinite(x).all()
    ):
        raise ValueError("Input akhir tidak valid")

    return x


# ====================================
# PREPROCESSING SELF TEST
# ====================================

def self_test():

    from scipy.io import wavfile

    rng = np.random.default_rng(42)

    # Gambar sintetis untuk pengujian
    image = Image.fromarray(
        rng.integers(
            0, 256,
            size=(251, 217, 3),
            dtype=np.uint8
        )
    )

    img_buf = BytesIO()

    image.save(img_buf, format="PNG")

    # Audio sintetis untuk pengujian
    sr = 16000

    t = np.arange(sr * 2) / sr

    wave = (
        0.35 * np.sin(2 * np.pi * 440 * t) * 32767
    ).astype(np.int16)

    wav_buf = BytesIO()

    wavfile.write(wav_buf, sr, wave)

    passed = 0

    for arch in ARCHITECTURES:

        for dataset in DATASETS:

            try:

                data = (
                    wav_buf.getvalue()
                    if dataset == "flora"
                    else img_buf.getvalue()
                )

                x = preprocess_input(
                    arch, dataset, data
                )

                print(
                    f"[PASS] {arch}/{dataset}"
                    f" | {x.shape}"
                    f" | {x.dtype}"
                    f" | min={x.min():.4f}"
                    f", max={x.max():.4f}",
                    flush=True
                )

                passed += 1

            except Exception as exc:

                print(
                    f"[FAIL] {arch}/{dataset}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True
                )

    print(f"\nPreprocessing berhasil: {passed}/16")

    return passed == 16


if __name__ == "__main__":

    print("=== VERIFIKASI PREPROCESSING ===", flush=True)

    if not self_test():
        raise SystemExit(1)