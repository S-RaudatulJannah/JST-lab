"""Read-only access to the experiment reports bundled for JST Lab."""
import json
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

BASE = Path(__file__).resolve().parent
REPORTS = BASE.parent / "experiments"
router = APIRouter(prefix="/api/experiment-reports", tags=["Experiment reports"])
MEDIA = {".png": "image/png", ".csv": "text/csv", ".json": "application/json", ".txt": "text/plain"}


def read_manifest():
    try:
        data = json.loads((REPORTS / "manifest.json").read_text(encoding="utf-8"))
        models = data["models"]
        if data["schema_version"] != 1 or not isinstance(models, list) or len(models) != 16:
            raise ValueError("Invalid manifest")
        return data
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, "Manifest eksperimen belum tersedia atau tidak valid.") from exc


@router.get("/manifest")
def get_manifest():
    return read_manifest()


@router.get("/file/{relative_path:path}")
def get_report(relative_path: str, download: bool = False):
    # Only serve files listed in the manifest, never models or datasets.
    if "\\" in relative_path or any(x == ".." for x in PurePosixPath(relative_path).parts):
        raise HTTPException(404, "Berkas tidak ditemukan.")
    allowed = {f["path"] for model in read_manifest()["models"] for f in model["files"]}
    allowed.add("summary_metrics.csv")
    if relative_path not in allowed:
        raise HTTPException(404, "Berkas tidak ditemukan.")
    root = REPORTS.resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in MEDIA or not path.is_file():
        raise HTTPException(404, "Berkas tidak ditemukan.")
    headers = {"X-Content-Type-Options": "nosniff"}
    return FileResponse(path, media_type=MEDIA[path.suffix.lower()],
                        filename=path.name if download else None, headers=headers)


@router.get("/ui.js", include_in_schema=False)
def ui_js():
    return FileResponse(BASE / "static" / "js" / "experiment_reports.js",
                        media_type="application/javascript",
                        headers={"Cache-Control": "no-cache"})


@router.get("/ui.css", include_in_schema=False)
def ui_css():
    return FileResponse(BASE / "static" / "css" / "experiment_reports.css",
                        media_type="text/css", headers={"Cache-Control": "no-cache"})
