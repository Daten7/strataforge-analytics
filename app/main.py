"""FastAPI application serving the Data Science Platform REST API and static web interface."""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.brand import BRAND
from app.engine import _df_preview, run_model
from app.exports import (
    export_csv_bytes,
    export_html_report,
    export_json_bytes,
    export_model_card_markdown,
)
from app.governance import GOVERNANCE_CONTENT
from app.models_catalog import get_catalog_payload
from app.samples import SAMPLE_CATALOG, generate_sample_bytes
from app.session_store import SESSION_COOKIE, SessionStore, is_valid_session_id, new_session_id
from app.validator import (
    BLOCKED_UNSAFE_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    parse_uploaded_file,
    profile_and_audit_dataframe,
    scan_global_eligibility,
    validate_model_compatibility,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title=BRAND["name"], version=BRAND["version"])

# The bundled UI is served from this same origin and needs no CORS. Cross-origin
# access is off unless explicitly allowed (comma-separated origins).
_cors_origins = [o.strip() for o in os.environ.get("STRATAFORGE_CORS_ORIGINS", "").split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

# Ephemeral in-memory storage, isolated per browser session (never persisted externally)
STORE = SessionStore()


@app.middleware("http")
async def assign_session(request: Request, call_next):
    """Give every browser its own session id via an HttpOnly cookie.

    Datasets and runs are stored under that id, so one visitor cannot read, download
    or purge another visitor's data. SameSite=Lax keeps other websites' requests
    from carrying the cookie.
    """
    sid = request.cookies.get(SESSION_COOKIE)
    is_new = not is_valid_session_id(sid)
    if is_new:
        sid = new_session_id()
    request.state.session_id = sid
    response = await call_next(request)
    if is_new:
        response.set_cookie(
            SESSION_COOKIE,
            sid,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
            path="/",
        )
    return response


def _sid(request: Request) -> str:
    return request.state.session_id


class ValidateModelRequest(BaseModel):
    dataset_id: str
    model_id: str
    config: Dict[str, Any] = {}


class RunModelRequest(BaseModel):
    dataset_id: str
    model_id: str
    config: Dict[str, Any] = {}
    params: Dict[str, Any] = {}


def _ingest_bytes(
    session_id: str,
    filename: str,
    raw: bytes,
    sheet_name: Optional[str] = None,
    docx_mode: str = "auto",
) -> Dict[str, Any]:
    parsed = parse_uploaded_file(filename, raw, sheet_name=sheet_name, docx_mode=docx_mode)
    if not parsed["valid"]:
        return {
            "valid": False,
            "filename": filename,
            "extension": parsed["extension"],
            "size_bytes": parsed["size_bytes"],
            "format_label": parsed["format_label"],
            "layer_checks": parsed["layer_checks"],
            "errors": parsed["errors"],
            "warnings": parsed["warnings"],
            "language_info": parsed["language_info"],
            "eligibility": {
                "can_apply_to_any_model": False,
                "compatible_count": 0,
                "total_models": get_catalog_payload()["total_models"],
                "verdict": "File failed format/content validation and cannot be applied to any data model.",
                "category_summary": [],
                "models": {},
            },
        }

    df: pd.DataFrame = parsed["dataframe"]
    profile = profile_and_audit_dataframe(df, base_modality=parsed["modality"])
    eligibility = scan_global_eligibility(df, profile)

    dataset_id = str(uuid.uuid4())[:12]
    STORE.add_dataset(session_id, dataset_id, {
        "dataset_id": dataset_id,
        "filename": filename,
        "raw": raw,
        "df": df,
        "extension": parsed["extension"],
        "format_label": parsed["format_label"],
        "encoding": parsed["encoding"],
        "read_options": parsed["read_options"],
        "modality": parsed["modality"],
        "available_sheets": parsed["available_sheets"],
        "selected_sheet": parsed["selected_sheet"],
        "docx_has_tables": parsed["docx_has_tables"],
        "docx_mode_used": parsed["docx_mode_used"],
        "language_info": parsed["language_info"],
        "layer_checks": parsed["layer_checks"],
        "warnings": parsed["warnings"],
        "profile": profile,
        "eligibility": eligibility,
    })

    return {
        "valid": True,
        "dataset_id": dataset_id,
        "filename": filename,
        "extension": parsed["extension"],
        "size_bytes": parsed["size_bytes"],
        "format_label": parsed["format_label"],
        "encoding": parsed["encoding"],
        "modality": parsed["modality"],
        "available_sheets": parsed["available_sheets"],
        "selected_sheet": parsed["selected_sheet"],
        "docx_has_tables": parsed["docx_has_tables"],
        "docx_mode_used": parsed["docx_mode_used"],
        "language_info": parsed["language_info"],
        "layer_checks": parsed["layer_checks"],
        "warnings": parsed["warnings"],
        "profile": profile,
        "preview": _df_preview(df, max_rows=30),
        "eligibility": eligibility,
    }


MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": BRAND["name"],
        "version": BRAND["version"],
    }


@app.get("/api/meta")
def api_meta() -> Dict[str, Any]:
    return {
        "brand": BRAND,
        "supported_extensions": SUPPORTED_EXTENSIONS,
        "blocked_extensions": BLOCKED_UNSAFE_EXTENSIONS,
        "samples": SAMPLE_CATALOG,
    }


@app.get("/api/catalog")
def api_catalog() -> Dict[str, Any]:
    return get_catalog_payload()


@app.get("/api/governance")
def api_governance() -> Dict[str, Any]:
    return GOVERNANCE_CONTENT


@app.post("/api/upload")
async def api_upload(
    request: Request,
    file: UploadFile = File(...),
    sheet_name: Optional[str] = Form(None),
    docx_mode: str = Form("auto"),
) -> JSONResponse:
    # Read at most MAX_UPLOAD_BYTES + 1 byte so oversized files are rejected cleanly without unbounded RAM use
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    filename = file.filename or "uploaded_file"
    payload = _ingest_bytes(_sid(request), filename, raw, sheet_name=sheet_name, docx_mode=docx_mode)
    return JSONResponse(content=payload, status_code=200)


@app.post("/api/datasets/{dataset_id}/reparse")
def api_reparse(request: Request, dataset_id: str, sheet_name: Optional[str] = None, docx_mode: str = "auto") -> JSONResponse:
    ds = STORE.get_dataset(_sid(request), dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found.")
    payload = _ingest_bytes(_sid(request), ds["filename"], ds["raw"], sheet_name=sheet_name, docx_mode=docx_mode)
    return JSONResponse(content=payload)


@app.post("/api/samples/{sample_id}")
def api_load_sample(request: Request, sample_id: str) -> JSONResponse:
    try:
        filename, raw = generate_sample_bytes(sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    payload = _ingest_bytes(_sid(request), filename, raw)
    return JSONResponse(content=payload)


@app.post("/api/validate-model")
def api_validate_model(request: Request, req: ValidateModelRequest) -> Dict[str, Any]:
    ds = STORE.get_dataset(_sid(request), req.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found. Please upload your file again.")
    return validate_model_compatibility(ds["df"], ds["profile"], req.model_id, req.config)


@app.post("/api/run")
def api_run_model(request: Request, req: RunModelRequest) -> Dict[str, Any]:
    ds = STORE.get_dataset(_sid(request), req.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found. Please upload your file again.")
    try:
        result, out_df = run_model(
            df=ds["df"],
            filename=ds["filename"],
            profile=ds["profile"],
            model_id=req.model_id,
            config=req.config,
            params=req.params,
            source={
                "extension": ds["extension"],
                "selected_sheet": ds["selected_sheet"],
                "read_options": ds.get("read_options", {}),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model execution encountered an error: {exc}")

    run_id = str(uuid.uuid4())[:12]
    result["run_id"] = run_id
    STORE.add_run(_sid(request), run_id, {
        "run_id": run_id,
        "dataset_id": req.dataset_id,
        # Keep the small dataset metadata the exports need, so a run stays downloadable
        # even if its dataset is later evicted from memory
        "dataset_meta": {"filename": ds["filename"], "profile": ds["profile"]},
        "result": result,
        "out_df": out_df,
    })
    return result


@app.get("/api/runs/{run_id}/download/{fmt}")
def api_download_run(request: Request, run_id: str, fmt: str) -> Response:
    run_entry = STORE.get_run(_sid(request), run_id)
    if not run_entry:
        raise HTTPException(status_code=404, detail="Run not found or session was purged.")
    ds = run_entry["dataset_meta"]
    res = run_entry["result"]
    base_name = f"{res['model_id']}_{run_id}"

    if fmt == "csv":
        data = export_csv_bytes(run_entry["out_df"])
        return Response(
            content=data,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{base_name}_output.csv"'},
        )
    if fmt == "json":
        data = export_json_bytes(res, ds)
        return Response(
            content=data,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{base_name}_results.json"'},
        )
    if fmt == "html":
        data = export_html_report(res, ds)
        return Response(
            content=data,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{base_name}_report.html"'},
        )
    if fmt == "modelcard":
        data = export_model_card_markdown(res)
        return Response(
            content=data,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{base_name}_model_card.md"'},
        )
    if fmt == "python":
        data = res["python_code"].encode("utf-8")
        return Response(
            content=data,
            media_type="text/x-python; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{base_name}_pipeline.py"'},
        )
    raise HTTPException(status_code=400, detail=f"Unsupported export format '{fmt}'.")


@app.delete("/api/session/purge")
def api_purge_session(request: Request) -> Dict[str, Any]:
    """Honor User Right to Immediate Erasure by wiping this session's datasets and model runs.

    Only the caller's own session is erased; other visitors' sessions are untouched.
    """
    removed = STORE.purge(_sid(request))
    return {
        "purged": True,
        "datasets_removed": removed["datasets"],
        "runs_removed": removed["runs"],
        "message": "All of your uploaded datasets and model outputs have been permanently erased from server memory.",
    }


# Serve static frontend assets
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
