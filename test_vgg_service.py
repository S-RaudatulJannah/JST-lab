import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


ROOT = Path(__file__).resolve().parent

DATASETS = [
    "flora",
    "cats_dogs",
    "down_syndrome",
    "batik"
]

passed = 0

for dataset in DATASETS:

    print(f"\nTesting VGG16: {dataset}")

    try:
        reference_path = (
            ROOT / "models" / "vgg16" /
            dataset / "conversion_reference.npz"
        )

        with np.load(reference_path) as reference:
            x = reference["inputs"]
            expected = reference["predictions"]
            expected_params = int(reference["parameters"].item())

        buffer = io.BytesIO()
        np.save(buffer, x, allow_pickle=False)

        request = Request(
            f"http://127.0.0.1:8765/predict/{dataset}",
            data=buffer.getvalue(),
            headers={
                "Content-Type": "application/octet-stream"
            },
            method="POST"
        )

        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read())

        prediction = np.asarray(result["predictions"])

        consistent = (
            prediction.shape == expected.shape
            and np.allclose(
                expected,
                prediction,
                rtol=1e-4,
                atol=1e-5
            )
        )

        same_class = np.array_equal(
            expected.argmax(axis=1),
            prediction.argmax(axis=1)
        )

        same_params = (
            result["parameters"] == expected_params
        )

        print("Prediksi konsisten:", consistent)
        print("Kelas sama:", same_class)
        print("Parameter sama:", same_params)

        if consistent and same_class and same_params:
            print("Status: PASS")
            passed += 1
        else:
            print("Status: FAIL")

    except Exception as e:
        print("Status: FAIL")
        print("Error:", e)

print(f"\nVerifikasi layanan VGG16: {passed}/4")