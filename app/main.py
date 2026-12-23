"""FastAPI application serving the Data Science Platform REST API and static web interface."""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional
from urllib.parse import urlsplit

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.brand import BRAND
from app.engine import TUNE_MAX_TRIALS, _df_preview, run_model, tunable_params
from app.exports import (
    export_csv_bytes,
    export_html_report,
    export_json_bytes,
    export_model_card_markdown,
    export_notebook,
    export_reproducibility_bundle,
    export_trained_model,
    serialize_model,
)
from app.codegen import DOCUMENT_EXTENSIONS, bundle_data_filename, table_schema
from app.governance import GOVERNANCE_CONTENT
from app.models_catalog import get_catalog_payload
from app.samples import SAMPLE_CATALOG, generate_sample_bytes
from app.auth import (
    AUTH_COOKIE,
    CODE_TTL_SECONDS,
    GENERIC_CODE_ERROR,
    GENERIC_LOGIN_ERROR,
    AuthError,
    AuthManager,
    check_email,
    generate_password,
    signup_enabled,
)
from app.mailer import email_enabled, send_email
from app.projects import ProjectError, ProjectNotFound, ProjectStore
from app.session_store import SessionStore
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

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # First start: create the initial administrator (no default password is shipped)
    AUTH.ensure_initial_admin()
    yield


app = FastAPI(title=BRAND["name"], version=BRAND["version"], lifespan=lifespan)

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

# Ephemeral in-memory storage, isolated per signed-in session (never persisted externally)
STORE = SessionStore()
# Accounts, sign-in sessions, throttling and audit log (SQLite, see app/auth.py)
AUTH = AuthManager()
# Runs people chose to keep (on disk, see app/projects.py)
PROJECTS = ProjectStore()

# Reachable without signing in. Everything else under /api/ needs a session.
PUBLIC_API_PATHS = {
    "/api/health",
    "/api/auth/login",
    "/api/auth/register",
    "/api/auth/forgot-password",
    "/api/auth/reset-password",
}
# While an account must change its password, only these are allowed
PASSWORD_CHANGE_PATHS = {"/api/auth/me", "/api/auth/logout", "/api/auth/change-password"}
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
# Only this site's own scripts may run (blocks injected scripts even if escaping were
# ever missed); fonts come from Google Fonts; no framing, plugins or foreign forms.
CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com",
    "img-src 'self' data: blob:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])
SECURE_COOKIES = os.environ.get("STRATAFORGE_SECURE_COOKIES", "").strip().lower() in ("1", "true", "yes")


def _client_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _origin_allowed(request: Request) -> bool:
    """Reject state-changing requests sent by other websites (CSRF defence in depth).

    Browsers attach an Origin header to cross-site POST/DELETE requests. Requests
    without one (curl, scripts) are not browser-forged and are allowed.
    """
    origin = request.headers.get("origin")
    if not origin:
        return True
    if origin in _cors_origins:
        return True
    # Behind a reverse proxy the public host may arrive as X-Forwarded-Host. A forged
    # cross-site request cannot set that header (browsers would require a CORS preflight).
    origin_host = urlsplit(origin).netloc.lower()
    hosts = {request.headers.get("host") or ""}
    hosts.update(h.strip() for h in (request.headers.get("x-forwarded-host") or "").split(","))
    return origin_host in {h.lower() for h in hosts if h}


def _set_auth_cookie(response: Response, request: Request, token: str) -> None:
    response.set_cookie(
        AUTH_COOKIE,
        token,
        httponly=True,
        samesite="strict",
        secure=SECURE_COOKIES or request.url.scheme == "https",
        path="/",
    )


@app.middleware("http")
async def authenticate_requests(request: Request, call_next):
    """Require a signed-in session for the API, and add standard security headers.

    Datasets and runs are stored under the session's private workspace id, so one
    person cannot read, download or purge another person's data.
    """
    path = request.url.path
    request.state.user = None
    request.state.session_id = None
    response: Optional[Response] = None

    if path.startswith("/api/"):
        if request.method in UNSAFE_METHODS and not _origin_allowed(request):
            response = JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        elif path not in PUBLIC_API_PATHS:
            user, workspace_id, expired = AUTH.resolve(request.cookies.get(AUTH_COOKIE))
            for ws in expired:
                STORE.purge(ws)
            if user is None and path == "/api/auth/me":
                # Lets the page ask "am I signed in?" without logging an error
                response = JSONResponse(
                    {"authenticated": False, "signup_enabled": signup_enabled(), "email_enabled": email_enabled()}
                )
            elif user is None:
                response = JSONResponse({"detail": "Sign in required.", "code": "auth_required"}, status_code=401)
            elif user["must_change_password"] and path not in PASSWORD_CHANGE_PATHS:
                response = JSONResponse(
                    {"detail": "Choose a new password before continuing.", "code": "password_change_required"},
                    status_code=403,
                )
            else:
                request.state.user = user
                request.state.session_id = workspace_id

    if response is None:
        response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    if path in ("/docs", "/redoc"):
        # FastAPI's interactive API docs load their scripts from a CDN
        response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'none'")
    else:
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
    if SECURE_COOKIES or request.url.scheme == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    if path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


MAX_UPLOAD_BYTES = 50 * 1024 * 1024
# Request bodies are capped before they are read: uploads get the file limit plus room
# for the multipart envelope; every other endpoint takes small JSON only.
UPLOAD_PATHS = {"/api/upload"}
MAX_UPLOAD_BODY = MAX_UPLOAD_BYTES + 1024 * 1024
MAX_JSON_BODY = 1024 * 1024


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Refuse oversized request bodies instead of buffering them to memory or disk."""

    def __init__(self, asgi_app) -> None:
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = MAX_UPLOAD_BODY if scope["path"] in UPLOAD_PATHS else MAX_JSON_BODY
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            response = JSONResponse(
                {"detail": f"Request too large (limit {limit // (1024 * 1024)} MB)."}, status_code=413
            )
            return await response(scope, receive, send)

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # Body sent without a length (chunked): stop reading; the endpoint
                    # then fails to parse the body and answers 400
                    raise _BodyTooLarge()
            return message

        return await self.app(scope, limited_receive, send)


app.add_middleware(BodySizeLimitMiddleware)


@contextmanager
def _rate_limited(request: Request, limiter, action: str) -> Iterator[None]:
    """Per-account limit on expensive actions (open sign-up makes abuse cheap)."""
    username = _user(request)["username"]
    wait = limiter.acquire(username)
    if wait:
        _audit(request, "rate_limited", action)
        raise HTTPException(
            status_code=429,
            detail=f"Too many {action} requests from your account. Try again in {wait} seconds.",
            headers={"Retry-After": str(wait)},
        )
    try:
        yield
    finally:
        limiter.release(username)


def _sid(request: Request) -> str:
    return request.state.session_id


def _user(request: Request) -> Dict[str, Any]:
    return request.state.user


def _audit(request: Request, event: str, detail: str = "") -> None:
    user = getattr(request.state, "user", None)
    AUTH.audit(event, username=user["username"] if user else None, address=_client_address(request), detail=detail)


def _require_admin(request: Request) -> Dict[str, Any]:
    user = _user(request)
    if not user or user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return user


class LoginRequest(BaseModel):
    username: str = ""
    password: str = ""


class RegisterRequest(BaseModel):
    username: str = ""
    password: str = ""
    email: str = ""


class ForgotPasswordRequest(BaseModel):
    identifier: str = ""


class ResetPasswordRequest(BaseModel):
    identifier: str = ""
    code: str = ""
    new_password: str = ""


class ChangeUsernameRequest(BaseModel):
    new_username: str = ""
    current_password: str = ""


class ChangeEmailRequest(BaseModel):
    email: str = ""
    current_password: str = ""


class ConfirmEmailRequest(BaseModel):
    code: str = ""


class DeleteAccountRequest(BaseModel):
    current_password: str = ""


class ChangePasswordRequest(BaseModel):
    current_password: str = ""
    new_password: str = ""


class CreateUserRequest(BaseModel):
    username: str
    role: str = "user"
    password: Optional[str] = None


class UserStatusRequest(BaseModel):
    active: bool


class UserRoleRequest(BaseModel):
    role: str


class ValidateModelRequest(BaseModel):
    dataset_id: str
    model_id: str
    config: Dict[str, Any] = {}


class RunModelRequest(BaseModel):
    dataset_id: str
    model_id: str
    config: Dict[str, Any] = {}
    params: Dict[str, Any] = {}
    # Settings to try before the final fit (0: use the given parameters as they are)
    tune_trials: int = Field(0, ge=0, le=TUNE_MAX_TRIALS)


class ProjectRequest(BaseModel):
    name: str = ""


class SaveRunRequest(BaseModel):
    run_id: str
    note: str = ""
    encrypt: bool = True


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
        # Same key, same table: two runs can only be compared fairly on the same data
        "data_key": hashlib.sha256(raw).hexdigest() + f"|{parsed['selected_sheet'] or ''}|{parsed['docx_mode_used'] or ''}",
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
    payload = get_catalog_payload()
    for category in payload["categories"]:
        category["models"] = [{**m, "tunable": bool(tunable_params(m))} for m in category["models"]]
    return payload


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
    with _rate_limited(request, AUTH.upload_limiter, "upload"):
        # Parsing is CPU-bound: run it in the thread pool so other users are not blocked
        payload = await run_in_threadpool(
            _ingest_bytes, _sid(request), filename, raw, sheet_name=sheet_name, docx_mode=docx_mode
        )
    _audit(
        request,
        "upload",
        f"file={filename!r} bytes={len(raw)} valid={payload['valid']}"
        + (f" dataset={payload['dataset_id']}" if payload["valid"] else ""),
    )
    return JSONResponse(content=payload, status_code=200)


@app.post("/api/datasets/{dataset_id}/reparse")
def api_reparse(request: Request, dataset_id: str, sheet_name: Optional[str] = None, docx_mode: str = "auto") -> JSONResponse:
    ds = STORE.get_dataset(_sid(request), dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found.")
    with _rate_limited(request, AUTH.upload_limiter, "upload"):
        payload = _ingest_bytes(_sid(request), ds["filename"], ds["raw"], sheet_name=sheet_name, docx_mode=docx_mode)
    return JSONResponse(content=payload)


@app.get("/api/datasets/{dataset_id}/table.csv")
def api_download_table(request: Request, dataset_id: str) -> Response:
    """The parsed (or, for documents, extracted) table exactly as the models see it."""
    ds = STORE.get_dataset(_sid(request), dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found.")
    stem = os.path.splitext(bundle_data_filename(ds["filename"]))[0] or "dataset"
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:80] or "dataset"
    return Response(
        content=export_csv_bytes(ds["df"]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_stem}_table.csv"'},
    )


@app.post("/api/samples/{sample_id}")
def api_load_sample(request: Request, sample_id: str) -> JSONResponse:
    try:
        filename, raw = generate_sample_bytes(sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    with _rate_limited(request, AUTH.upload_limiter, "upload"):
        payload = _ingest_bytes(_sid(request), filename, raw)
    _audit(request, "sample_loaded", f"sample={sample_id}")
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
    artifacts: Dict[str, Any] = {}
    try:
        with _rate_limited(request, AUTH.run_limiter, "model run"):
            result, out_df = run_model(
                df=ds["df"],
                filename=ds["filename"],
                profile=ds["profile"],
                model_id=req.model_id,
                config=req.config,
                params=req.params,
                tune_trials=req.tune_trials,
                artifacts=artifacts,
                source={
                    "extension": ds["extension"],
                    "selected_sheet": ds["selected_sheet"],
                    "read_options": ds.get("read_options", {}),
                    # Document sources are re-read from a CSV copy of the extracted table;
                    # record its column types so the copy reads back identically
                    "table_schema": table_schema(ds["df"]) if ds["extension"] in DOCUMENT_EXTENSIONS else None,
                },
            )
            model = serialize_model(artifacts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model execution encountered an error: {exc}")

    run_id = str(uuid.uuid4())[:12]
    result["run_id"] = run_id
    result["has_model"] = model is not None
    result["completed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    _audit(
        request,
        "model_run",
        f"model={req.model_id} dataset={req.dataset_id} run={run_id}" + (f" tuning={req.tune_trials}" if req.tune_trials else ""),
    )
    STORE.add_run(_sid(request), run_id, {
        "run_id": run_id,
        "dataset_id": req.dataset_id,
        # Keep the small dataset metadata the exports need, so a run stays downloadable
        # even if its dataset is later evicted from memory
        "dataset_meta": {"filename": ds["filename"], "profile": ds["profile"], "data_key": ds["data_key"]},
        "result": result,
        "out_df": out_df,
        "model": model,
    })
    return result


def _run_summary(result: Dict[str, Any], dataset_meta: Dict[str, Any]) -> Dict[str, Any]:
    """The part of a run that history lists and comparisons show."""
    config = result["config_used"]
    return {
        "run_id": result["run_id"],
        "completed_at": result["completed_at"],
        "model_id": result["model_id"],
        "model_name": result["model_name"],
        "category": result["category"],
        "category_name": result["category_name"],
        "dataset": dataset_meta["filename"],
        "data_key": dataset_meta["data_key"],
        "target": config.get("target_col"),
        "features": config.get("feature_cols"),
        "params": result["params_used"],
        "tuned": bool(result.get("tuning")),
        "metrics": result["metrics"],
        "has_model": result["has_model"],
    }


@app.get("/api/runs")
def api_session_runs(request: Request) -> Dict[str, Any]:
    """The runs of this sign-in that are still in memory, newest first."""
    return {"runs": [{**_run_summary(e["result"], e["dataset_meta"]), "id": e["run_id"]} for e in STORE.list_runs(_sid(request))]}


@app.get("/api/runs/{run_id}")
def api_session_run(request: Request, run_id: str) -> Dict[str, Any]:
    entry = STORE.get_run(_sid(request), run_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Run not found or session was purged.")
    return entry["result"]


def _file(data: bytes, media_type: str, filename: str) -> Response:
    return Response(
        content=data, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


def _export_run(
    fmt: str,
    res: Dict[str, Any],
    dataset_meta: Dict[str, Any],
    output_csv: Callable[[], bytes],
    model: Callable[[], Optional[Dict[str, Any]]],
    dataset: Callable[[], Dict[str, Any]],
) -> Response:
    """Build one download. The callables fetch the larger parts only when a format needs them."""
    base = f"{res['model_id']}_{res['run_id']}"
    if fmt == "csv":
        return _file(output_csv(), "text/csv; charset=utf-8", f"{base}_output.csv")
    if fmt == "json":
        return _file(export_json_bytes(res, dataset_meta), "application/json; charset=utf-8", f"{base}_results.json")
    if fmt == "html":
        return _file(export_html_report(res, dataset_meta), "text/html; charset=utf-8", f"{base}_report.html")
    if fmt == "modelcard":
        return _file(export_model_card_markdown(res), "text/markdown; charset=utf-8", f"{base}_model_card.md")
    if fmt == "python":
        return _file(res["python_code"].encode("utf-8"), "text/x-python; charset=utf-8", f"{base}_pipeline.py")
    if fmt == "notebook":
        return _file(export_notebook(res), "application/x-ipynb+json", f"{base}_notebook.ipynb")
    if fmt == "bundle":
        return _file(export_reproducibility_bundle(res, dataset()), "application/zip", f"{base}_bundle.zip")
    if fmt == "model":
        packed = model()
        if packed is None:
            raise HTTPException(
                status_code=404,
                detail="No trained model to download: only regression, classification and AutoML runs have one, up to 100 MB.",
            )
        return _file(export_trained_model(res, packed), "application/zip", f"{base}_model.zip")
    raise HTTPException(status_code=400, detail=f"Unsupported export format '{fmt}'.")


@app.get("/api/runs/{run_id}/download/{fmt}")
def api_download_run(request: Request, run_id: str, fmt: str) -> Response:
    entry = STORE.get_run(_sid(request), run_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Run not found or session was purged.")

    def dataset() -> Dict[str, Any]:
        found = STORE.get_dataset(_sid(request), entry["dataset_id"])
        if not found:
            raise HTTPException(
                status_code=410,
                detail="The dataset behind this run is no longer in memory, so its data cannot be bundled. "
                "Upload the file again and re-run the model.",
            )
        return found

    return _export_run(
        fmt,
        entry["result"],
        entry["dataset_meta"],
        output_csv=lambda: export_csv_bytes(entry["out_df"]),
        model=lambda: entry["model"],
        dataset=dataset,
    )


# ---------------------------------------------------------------------------
# Saved projects (kept on disk until their owner deletes them)
# ---------------------------------------------------------------------------

@app.exception_handler(ProjectError)
def _project_error(_request: Request, exc: ProjectError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=404 if isinstance(exc, ProjectNotFound) else 400)


def _owner(request: Request) -> str:
    return _user(request)["uid"]


@app.get("/api/projects")
def api_list_projects(request: Request) -> Dict[str, Any]:
    return PROJECTS.list_projects(_owner(request))


@app.post("/api/projects")
def api_create_project(request: Request, req: ProjectRequest) -> Dict[str, Any]:
    project = PROJECTS.create_project(_owner(request), req.name)
    _audit(request, "project_created", f"project={project['id']}")
    return project


@app.get("/api/projects/{project_id}")
def api_get_project(request: Request, project_id: str) -> Dict[str, Any]:
    return PROJECTS.get_project(_owner(request), project_id)


@app.post("/api/projects/{project_id}")
def api_rename_project(request: Request, project_id: str, req: ProjectRequest) -> Dict[str, Any]:
    return {"id": project_id, "name": PROJECTS.rename_project(_owner(request), project_id, req.name)}


@app.delete("/api/projects/{project_id}")
def api_delete_project(request: Request, project_id: str) -> Dict[str, Any]:
    PROJECTS.delete_project(_owner(request), project_id)
    _audit(request, "project_deleted", f"project={project_id}")
    return {"deleted": True}


@app.post("/api/projects/{project_id}/runs")
def api_save_run(request: Request, project_id: str, req: SaveRunRequest) -> Dict[str, Any]:
    """Keep a run of this session, with the file it used, its outputs and its trained model."""
    entry = STORE.get_run(_sid(request), req.run_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Run not found or session was purged.")
    ds = STORE.get_dataset(_sid(request), entry["dataset_id"])
    if not ds:
        raise HTTPException(status_code=410, detail="The dataset behind this run is no longer in memory. Run the model again to save it.")
    model = entry["model"]
    saved_id = PROJECTS.save_run(
        _owner(request),
        project_id,
        summary=_run_summary(entry["result"], entry["dataset_meta"]),
        payload={
            "result": jsonable_encoder(entry["result"]),
            "dataset_meta": jsonable_encoder(entry["dataset_meta"]),
            "model_info": model["info"] if model else None,
        },
        output_csv=export_csv_bytes(entry["out_df"]),
        model=model["model"] if model else None,
        dataset={
            "data_key": ds["data_key"],
            "filename": ds["filename"],
            "raw": ds["raw"],
            "sheet_name": ds["selected_sheet"],
            "docx_mode": ds["docx_mode_used"],
        },
        note=req.note,
        encrypt=req.encrypt,
    )
    _audit(request, "run_saved", f"run={req.run_id} project={project_id} encrypted={'yes' if req.encrypt else 'no'}")
    return {"id": saved_id, "project_id": project_id, "encrypted": req.encrypt}


@app.get("/api/projects/{project_id}/runs/{run_id}")
def api_get_saved_run(request: Request, project_id: str, run_id: str) -> Dict[str, Any]:
    return PROJECTS.load_run(_owner(request), project_id, run_id)["result"]


@app.delete("/api/projects/{project_id}/runs/{run_id}")
def api_delete_saved_run(request: Request, project_id: str, run_id: str) -> Dict[str, Any]:
    PROJECTS.delete_run(_owner(request), project_id, run_id)
    _audit(request, "saved_run_deleted", f"run={run_id} project={project_id}")
    return {"deleted": True}


@app.get("/api/projects/{project_id}/runs/{run_id}/download/{fmt}")
def api_download_saved_run(request: Request, project_id: str, run_id: str, fmt: str) -> Response:
    owner = _owner(request)
    saved = PROJECTS.load_run(owner, project_id, run_id)

    def dataset() -> Dict[str, Any]:
        ds = PROJECTS.load_dataset(owner, project_id, saved["saved_dataset_id"])
        with _rate_limited(request, AUTH.upload_limiter, "upload"):
            parsed = parse_uploaded_file(
                ds["filename"], ds["raw"], sheet_name=ds["sheet_name"], docx_mode=ds["docx_mode"] or "auto"
            )
        if not parsed["valid"]:
            raise HTTPException(status_code=409, detail="The saved file could not be read again.")
        return {"filename": ds["filename"], "raw": ds["raw"], "extension": parsed["extension"], "df": parsed["dataframe"]}

    def model() -> Optional[Dict[str, Any]]:
        data = PROJECTS.load_model(owner, project_id, run_id)
        return {"model": data, "info": saved["model_info"]} if data is not None else None

    return _export_run(
        fmt,
        saved["result"],
        saved["dataset_meta"],
        output_csv=lambda: PROJECTS.load_output_csv(owner, project_id, run_id),
        model=model,
        dataset=dataset,
    )


@app.post("/api/projects/{project_id}/datasets/{dataset_id}/open")
def api_open_saved_dataset(request: Request, project_id: str, dataset_id: str) -> Dict[str, Any]:
    """Load a saved file into the workbench again."""
    ds = PROJECTS.load_dataset(_owner(request), project_id, dataset_id)
    with _rate_limited(request, AUTH.upload_limiter, "upload"):
        payload = _ingest_bytes(
            _sid(request), ds["filename"], ds["raw"], sheet_name=ds["sheet_name"], docx_mode=ds["docx_mode"] or "auto"
        )
    _audit(request, "saved_dataset_opened", f"dataset={dataset_id} project={project_id}")
    return payload


@app.delete("/api/session/purge")
def api_purge_session(request: Request) -> Dict[str, Any]:
    """Honor User Right to Immediate Erasure by wiping this session's datasets and model runs.

    Runs saved in projects are kept; those are deleted from the project itself.

    Only the caller's own session is erased; other visitors' sessions are untouched.
    """
    removed = STORE.purge(_sid(request))
    _audit(request, "data_purged", f"datasets={removed['datasets']} runs={removed['runs']}")
    return {
        "purged": True,
        "datasets_removed": removed["datasets"],
        "runs_removed": removed["runs"],
        "message": "Your uploaded datasets and unsaved results were erased from server memory. Saved projects are kept.",
    }


# ---------------------------------------------------------------------------
# Sign-in, sign-out and password change
# ---------------------------------------------------------------------------

def _me_payload(user: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "authenticated": True,
        "username": user["username"],
        "role": user["role"],
        "must_change_password": user["must_change_password"],
    }


@app.post("/api/auth/login")
def api_login(request: Request, req: LoginRequest) -> Response:
    address = _client_address(request)
    user, retry_after = AUTH.authenticate(req.username, req.password, address)
    if retry_after:
        AUTH.audit("login_throttled", username=req.username[:64], address=address)
        return JSONResponse(
            {"detail": f"Too many failed sign-in attempts. Try again in {retry_after} seconds."},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
    if user is None:
        AUTH.audit("login_failed", username=req.username[:64], address=address)
        return JSONResponse({"detail": GENERIC_LOGIN_ERROR}, status_code=401)

    # A fresh token on every sign-in; any session this browser had before is ended
    old_workspace = AUTH.end_session(request.cookies.get(AUTH_COOKIE))
    if old_workspace:
        STORE.purge(old_workspace)
    token = AUTH.start_session(user["username"])
    for ws in AUTH.take_ended_workspaces():
        STORE.purge(ws)
    AUTH.audit("login", username=user["username"], address=address)
    response = JSONResponse(_me_payload(user))
    _set_auth_cookie(response, request, token)
    return response


@app.post("/api/auth/register")
def api_register(request: Request, req: RegisterRequest, background: BackgroundTasks) -> Response:
    """Create your own account and sign in straight away (no approval step).

    New accounts are ordinary users; only an administrator can grant admin rights.
    """
    if not signup_enabled():
        raise HTTPException(status_code=403, detail="Self sign-up is turned off. Ask an administrator for an account.")
    address = _client_address(request)
    retry_after = AUTH.signups.retry_after(address)
    if retry_after:
        AUTH.audit("signup_throttled", username=req.username[:64], address=address)
        return JSONResponse(
            {"detail": f"Too many accounts were created from your network recently. Try again in {retry_after} seconds."},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
    try:
        email = check_email(req.email) if req.email.strip() else None
        user = AUTH.create_user(req.username, req.password, role="user", created_by="self sign-up")
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    AUTH.signups.record(address)
    if email:
        AUTH.set_unverified_email(user["username"], email)
        if email_enabled():
            background.add_task(_mail_confirmation_code, user["username"], email)

    old_workspace = AUTH.end_session(request.cookies.get(AUTH_COOKIE))
    if old_workspace:
        STORE.purge(old_workspace)
    token = AUTH.start_session(user["username"])
    for ws in AUTH.take_ended_workspaces():
        STORE.purge(ws)
    AUTH.audit("account_registered", username=user["username"], address=address)
    response = JSONResponse(
        {**_me_payload(user), "email_confirmation_sent": bool(email and email_enabled())}, background=background
    )
    _set_auth_cookie(response, request, token)
    return response


@app.post("/api/auth/logout")
def api_logout(request: Request) -> Response:
    workspace = AUTH.end_session(request.cookies.get(AUTH_COOKIE))
    removed = STORE.purge(workspace) if workspace else {"datasets": 0, "runs": 0}
    _audit(request, "logout")
    response = JSONResponse({"signed_out": True, "datasets_removed": removed["datasets"], "runs_removed": removed["runs"]})
    response.delete_cookie(AUTH_COOKIE, path="/")
    return response


@app.get("/api/auth/me")
def api_me(request: Request) -> Dict[str, Any]:
    return _me_payload(_user(request))


@app.post("/api/auth/change-password")
def api_change_password(request: Request, req: ChangePasswordRequest, background: BackgroundTasks) -> Response:
    user = _user(request)
    _confirm_password(request, req.current_password)
    if req.new_password == req.current_password:
        raise HTTPException(status_code=400, detail="Choose a password different from the current one.")
    token = request.cookies.get(AUTH_COOKIE)
    try:
        ended = AUTH.set_password(user["username"], req.new_password, keep_token=token)
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    # Other sessions of this account are signed out and their data erased; this
    # browser stays signed in, with its data, under a new token
    for ws in ended:
        STORE.purge(ws)
    new_token = AUTH.rotate_session(token) or AUTH.start_session(user["username"])
    _audit(request, "password_changed")
    _notify(background, user, "your password was changed", "The password of your account was just changed.")
    response = JSONResponse(
        {"changed": True, **_me_payload(AUTH.get_user(user["username"]))}, background=background
    )
    _set_auth_cookie(response, request, new_token)
    return response


# ---------------------------------------------------------------------------
# Forgotten password (needs email to be configured, see app/mailer.py)
# ---------------------------------------------------------------------------

CODE_MINUTES = CODE_TTL_SECONDS // 60


def _notify(background: BackgroundTasks, user: Dict[str, Any], subject: str, what: str) -> None:
    """Tell the owner about a security change, if they have a confirmed address."""
    if user.get("email") and user.get("email_verified") and email_enabled():
        background.add_task(
            send_email,
            user["email"],
            subject,
            f"Hello {user['username']},\n\n{what}\n\n"
            "If this was not you, reset your password and tell an administrator straight away.\n",
        )


def _mail_reset_code(identifier: str, address: str) -> None:
    user = AUTH.find_account(identifier)
    if user is None or not user["active"] or not user["email_verified"]:
        AUTH.audit("password_reset_requested", username=identifier, address=address, detail="no code sent")
        return
    if AUTH.mailed_codes.retry_after(user["email"]):
        AUTH.audit("password_reset_requested", username=user["username"], address=address, detail="too many codes")
        return
    AUTH.mailed_codes.record(user["email"])
    code = AUTH.create_code(user["username"], "reset", user["email"])
    sent = send_email(
        user["email"],
        "your password reset code",
        f"Hello {user['username']},\n\nYour one-time password reset code is:\n\n    {code}\n\n"
        f"Enter it on the sign-in page within {CODE_MINUTES} minutes to choose a new password.\n"
        "If you did not ask for this, ignore this message; your password has not changed.\n",
    )
    AUTH.audit(
        "password_reset_requested", username=user["username"], address=address, detail="code sent" if sent else "sending failed"
    )


@app.post("/api/auth/forgot-password")
def api_forgot_password(request: Request, req: ForgotPasswordRequest, background: BackgroundTasks) -> Response:
    """Mail a one-time code. The answer is the same whether or not the account exists."""
    if not email_enabled():
        raise HTTPException(
            status_code=503, detail="This server cannot send email. Ask an administrator to reset your password."
        )
    address = _client_address(request)
    retry_after = AUTH.reset_requests.retry_after(address)
    if retry_after:
        return JSONResponse(
            {"detail": f"Too many reset requests from your network. Try again in {retry_after} seconds."},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
    AUTH.reset_requests.record(address)
    # Everything that depends on the account happens after the response, so neither
    # its content nor its timing shows whether the account exists
    background.add_task(_mail_reset_code, req.identifier.strip()[:254], address)
    return JSONResponse(
        {
            "message": "If that account exists and has a confirmed email address, a one-time code is on its way. "
            f"It works for {CODE_MINUTES} minutes."
        },
        background=background,
    )


@app.post("/api/auth/reset-password")
def api_reset_password(request: Request, req: ResetPasswordRequest, background: BackgroundTasks) -> Response:
    address = _client_address(request)
    # Wrong codes count as failed sign-ins from this address
    retry_after = AUTH.throttle.address_retry_after(address)
    if retry_after:
        return JSONResponse(
            {"detail": f"Too many failed attempts. Try again in {retry_after} seconds."},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
    try:
        user, ended = AUTH.reset_password_with_code(req.identifier, req.code, req.new_password)
    except AuthError as exc:
        if str(exc) == GENERIC_CODE_ERROR:
            AUTH.throttle.record_address_failure(address)
            AUTH.audit("password_reset_failed", username=req.identifier[:64], address=address)
        raise HTTPException(status_code=400, detail=str(exc))
    for ws in ended:
        STORE.purge(ws)
    AUTH.audit("password_reset_by_email", username=user["username"], address=address)
    _notify(background, user, "your password was reset", "The password of your account was just reset with an emailed code.")
    return JSONResponse({"reset": True, "username": user["username"]}, background=background)


# ---------------------------------------------------------------------------
# Your own profile
# ---------------------------------------------------------------------------

def _confirm_password(request: Request, password: str) -> None:
    """Re-check the current password before an account change (throttled like a sign-in)."""
    checked, retry_after = AUTH.authenticate(_user(request)["username"], password, _client_address(request))
    if retry_after:
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed attempts. Try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )
    if checked is None:
        _audit(request, "password_check_failed", request.url.path)
        raise HTTPException(status_code=400, detail="The current password is not correct.")


def _mail_confirmation_code(username: str, email: str) -> bool:
    AUTH.mailed_codes.record(email)
    code = AUTH.create_code(username, "verify", email)
    owner = AUTH.find_account(email)
    if owner is not None and owner["username"] != username:
        # Do not tell the requester that the address is in use: everything looks the same
        # to them, but the code is never mailed. Tell the owner instead.
        return send_email(
            email,
            "someone tried to use your email address",
            f"Hello {owner['username']},\n\nSomeone tried to add this address to another account. "
            "It is already confirmed for yours, so nothing was changed.\n",
        )
    return send_email(
        email,
        "confirm your email address",
        f"Hello {username},\n\nYour confirmation code is:\n\n    {code}\n\n"
        f"Enter it on your profile page within {CODE_MINUTES} minutes. If you did not ask for this, ignore this message.\n",
    )


def _profile_payload(username: str) -> Dict[str, Any]:
    user = AUTH.get_user(username)
    return {
        **_me_payload(user),
        "email": user["email"],
        "email_verified": user["email_verified"],
        "pending_email": AUTH.pending_email(username) if email_enabled() else None,
        "email_enabled": email_enabled(),
        "created_at": user["created_at"],
        "last_login_at": user["last_login_at"],
        "active_sessions": AUTH.active_session_count(username),
    }


@app.get("/api/account")
def api_account(request: Request) -> Dict[str, Any]:
    return _profile_payload(_user(request)["username"])


@app.post("/api/account/username")
def api_change_username(request: Request, req: ChangeUsernameRequest, background: BackgroundTasks) -> Dict[str, Any]:
    user = _user(request)
    _confirm_password(request, req.current_password)
    try:
        new = AUTH.rename_user(user["username"], req.new_username)
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    AUTH.audit(
        "username_changed", username=new, address=_client_address(request), detail=f"from={user['username']} to={new}"
    )
    _notify(background, user, "your username was changed", f"Your username was changed to '{new}'.")
    return _profile_payload(new)


@app.post("/api/account/email")
def api_change_email(request: Request, req: ChangeEmailRequest, background: BackgroundTasks) -> Dict[str, Any]:
    """Set, change or (with an empty address) remove the account's email.

    When the server can send email, a new address takes effect once its code is confirmed;
    the current one keeps working until then.
    """
    user = _user(request)
    name = user["username"]
    _confirm_password(request, req.current_password)
    try:
        email = check_email(req.email) if req.email.strip() else None
        if email is None or not email_enabled():
            AUTH.set_unverified_email(name, email)
            _audit(request, "email_changed" if email else "email_removed")
            if email != user["email"]:
                _notify(background, user, "your email address was removed", "This address was removed from your account.")
            return _profile_payload(name)
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if email == user["email"] and user["email_verified"]:
        raise HTTPException(status_code=400, detail="That address is already confirmed for your account.")
    wait = max(AUTH.mailed_codes.retry_after(email), AUTH.code_requests.retry_after(name))
    if wait:
        raise HTTPException(
            status_code=429,
            detail=f"Too many codes were requested. Try again in {wait // 60 + 1} minutes.",
            headers={"Retry-After": str(wait)},
        )
    AUTH.code_requests.record(name)
    if not user["email_verified"]:
        AUTH.set_unverified_email(name, email)
    if not _mail_confirmation_code(name, email):
        raise HTTPException(status_code=502, detail="The confirmation email could not be sent. Try again later.")
    _audit(request, "email_code_sent")
    return _profile_payload(name)


@app.post("/api/account/email/confirm")
def api_confirm_email(request: Request, req: ConfirmEmailRequest, background: BackgroundTasks) -> Dict[str, Any]:
    user = _user(request)
    try:
        email = AUTH.confirm_email(user["username"], req.code)
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _audit(request, "email_confirmed")
    if email != user["email"]:
        _notify(
            background, user, "your email address was changed", "The email address of your account was changed to another one."
        )
    return _profile_payload(user["username"])


@app.post("/api/account/delete")
def api_delete_own_account(request: Request, req: DeleteAccountRequest, background: BackgroundTasks) -> Response:
    """Delete your own account for good and erase everything it holds in memory."""
    user = _user(request)
    _confirm_password(request, req.current_password)
    try:
        ended = AUTH.delete_user(user["username"])
    except AuthError:
        raise HTTPException(
            status_code=400,
            detail="You are the only active administrator. Make someone else an administrator first, then delete your account.",
        )
    for ws in ended:
        STORE.purge(ws)
    PROJECTS.delete_owner(user["uid"])
    _audit(request, "account_deleted", "by its owner")
    if user["email"] and user["email_verified"] and email_enabled():
        background.add_task(
            send_email, user["email"], "your account was deleted", f"Hello {user['username']},\n\nYour account was deleted as requested.\n"
        )
    response = JSONResponse({"deleted": True}, background=background)
    response.delete_cookie(AUTH_COOKIE, path="/")
    return response


# ---------------------------------------------------------------------------
# Account administration (administrators only)
# ---------------------------------------------------------------------------

def _admin_user_payload(u: Dict[str, Any]) -> Dict[str, Any]:
    public = {k: v for k, v in u.items() if k not in ("auth_epoch", "uid")}
    return {**public, "active_sessions": AUTH.active_session_count(u["username"])}


@app.get("/api/admin/users")
def api_admin_list_users(request: Request) -> Dict[str, Any]:
    _require_admin(request)
    return {"users": [_admin_user_payload(u) for u in AUTH.list_users()]}


@app.post("/api/admin/users")
def api_admin_create_user(request: Request, req: CreateUserRequest) -> Dict[str, Any]:
    admin = _require_admin(request)
    temporary = None
    password = req.password
    if not password:
        password = temporary = generate_password()
    try:
        # An administrator-chosen or generated password is temporary: the person
        # picks their own at first sign-in, so the administrator never knows it
        user = AUTH.create_user(req.username, password, role=req.role, must_change_password=True, created_by=admin["username"])
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _audit(request, "account_created", f"account={user['username']} role={user['role']}")
    return {"user": _admin_user_payload(user), "temporary_password": temporary}


def _end_workspaces(workspaces: List[str]) -> None:
    for ws in workspaces:
        STORE.purge(ws)


@app.post("/api/admin/users/{username}/reset-password")
def api_admin_reset_password(request: Request, username: str) -> Dict[str, Any]:
    _require_admin(request)
    temporary = generate_password()
    try:
        _end_workspaces(AUTH.set_password(username, temporary, must_change_password=True))
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _audit(request, "password_reset", f"account={username}")
    return {"user": _admin_user_payload(AUTH.get_user(username)), "temporary_password": temporary}


@app.post("/api/admin/users/{username}/status")
def api_admin_set_status(request: Request, username: str, req: UserStatusRequest) -> Dict[str, Any]:
    _require_admin(request)
    try:
        _end_workspaces(AUTH.set_active(username, req.active))
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _audit(request, "account_enabled" if req.active else "account_disabled", f"account={username}")
    return {"user": _admin_user_payload(AUTH.get_user(username))}


@app.post("/api/admin/users/{username}/role")
def api_admin_set_role(request: Request, username: str, req: UserRoleRequest) -> Dict[str, Any]:
    _require_admin(request)
    try:
        AUTH.set_role(username, req.role)
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _audit(request, "role_changed", f"account={username} role={req.role}")
    return {"user": _admin_user_payload(AUTH.get_user(username))}


@app.delete("/api/admin/users/{username}")
def api_admin_delete_user(request: Request, username: str) -> Dict[str, Any]:
    admin = _require_admin(request)
    if username.strip().lower() == admin["username"]:
        raise HTTPException(status_code=400, detail="Delete your own account from your profile page.")
    account = AUTH.get_user(username)
    try:
        _end_workspaces(AUTH.delete_user(username))
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    PROJECTS.delete_owner(account["uid"])
    _audit(request, "account_deleted", f"account={username}")
    return {"deleted": True}


@app.get("/api/admin/audit")
def api_admin_audit(request: Request, limit: int = 200, username: Optional[str] = None) -> Dict[str, Any]:
    _require_admin(request)
    return {"events": AUTH.audit_events(limit=limit, username=username)}


# Serve static frontend assets
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
