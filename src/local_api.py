"""Local-only HTTP adapter; the sealed inference implementation remains unchanged."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Event, Lock
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from src.serving import FrozenGpuDetector

MAX_TEXT_CHARS = 20_000
MAX_BODY_BYTES = 128 * 1024
WEB_ROOT = Path(__file__).resolve().parents[1] / "web"
API_VERSION = "1.1.0"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: StrictStr = Field(min_length=1, max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        return value  # Preserve original text: no cleaning, stripping or chunking.


class PredictResponse(BaseModel):
    request_id: str
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    prediction: Literal[0, 1]
    label: Literal["human", "machine"]
    threshold: float | None
    threshold_mode: Literal["threshold", "reject_all"]
    input_tokens: int
    processed_tokens: int
    truncated: bool
    artifact_id: str
    model_hash: str
    warnings: list[str]


class Busy(Exception):
    pass


class Unavailable(Exception):
    pass


class _Runtime:
    """One worker, no inference queue; a disconnected client cannot release GPU early."""
    def __init__(self, detector):
        self.detector = detector
        self.failed = Event()
        self.busy = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector")

    def submit(self, text):
        if self.failed.is_set():
            raise Unavailable
        if not self.busy.acquire(blocking=False):
            raise Busy
        try:
            if self.failed.is_set():
                raise Unavailable
            future = self.executor.submit(self.detector.predict, text)
        except Unavailable:
            self.busy.release()
            raise
        except Exception:
            self.failed.set()
            self.busy.release()
            raise Unavailable from None

        def completed(value):
            try:
                if value.cancelled() or value.exception() is not None:
                    self.failed.set()
            finally:
                self.busy.release()

        future.add_done_callback(completed)
        return future

    def close(self):
        self.failed.set()
        self.executor.shutdown(wait=True, cancel_futures=False)


def _error(code, status=503, *, retry=False):
    return JSONResponse({"error": {"code": code}}, status_code=status,
                        headers={"Retry-After": "1"} if retry else None)


def create_app(package_path, *, detector_factory=None):
    """Construct without I/O. Lifespan verifies and loads the trusted package once."""
    factory = detector_factory or FrozenGpuDetector

    @asynccontextmanager
    async def lifespan(app):
        runtime = _Runtime(factory(Path(package_path)))
        app.state.runtime = runtime
        try:
            yield
        finally:
            app.state.runtime = None
            runtime.close()

    app = FastAPI(title="AI Text Detector local API", version=API_VERSION, lifespan=lifespan,
                  docs_url=None, redoc_url=None, max_body_size=MAX_BODY_BYTES,
                  strict_content_type=True, telemetry={"tracing": False, "metrics": False})
    app.state.runtime = None
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def local_policy(request: Request, call_next):
        request_id = str(uuid4())
        request.state.request_id = request_id
        origin = request.headers.get("origin")
        if origin is not None and origin != str(request.base_url).rstrip("/"):
            response = _error("cross_origin_not_allowed", 403)
        elif request.url.path == "/v1/predict" and request.query_params:
            response = _error("query_parameters_not_supported", 400)
        elif (request.url.path == "/v1/predict" and request.method == "POST"
              and request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json"):
            response = _error("application_json_required", 415)
        elif request.headers.get("content-encoding", "identity").lower() != "identity":
            response = _error("content_encoding_not_supported", 415)
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "img-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, error):
        # FastAPI's default validation errors include input values: do not echo them.
        return _error("invalid_request", 422)

    @app.get("/healthz")
    async def health():
        return {"status": "ok", "api_version": API_VERSION}

    @app.get("/", include_in_schema=False)
    async def web_home():
        return FileResponse(WEB_ROOT / "index.html")

    app.mount("/assets", StaticFiles(directory=WEB_ROOT / "assets"), name="web_assets")

    @app.get("/readyz")
    async def ready():
        runtime = app.state.runtime
        if runtime is None or runtime.failed.is_set():
            return _error("inference_unavailable")
        package = runtime.detector.package
        return {"status": "ready", "busy": runtime.busy.locked(),
                "artifact_id": package.manifest["artifact_id"], "model_hash": package.manifest["model_hash"],
                "selected_id": package.manifest["selected_id"], "threshold": package.threshold.value,
                "threshold_mode": package.threshold.mode, "device": "cuda:0", "precision": "fp32",
                "max_len": package.manifest["runtime"]["max_len"],
                "max_text_chars": MAX_TEXT_CHARS, "max_body_bytes": MAX_BODY_BYTES,
                "scope": "English SemEval2024 research/portfolio demo; language is not verified"}

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(payload: PredictRequest, request: Request):
        runtime = app.state.runtime
        if runtime is None:
            return _error("inference_unavailable")
        try:
            future = runtime.submit(payload.text)
        except Busy:
            return _error("inference_busy", retry=True)
        except Unavailable:
            return _error("inference_unavailable")
        try:
            # Keep the worker occupied until completion even when the caller disconnects.
            pending = asyncio.wrap_future(future)
            # Consume a late exception even if a disconnected caller no longer awaits it.
            pending.add_done_callback(lambda value: None if value.cancelled() else value.exception())
            result = await asyncio.shield(pending)
        except Exception:
            return _error("inference_unavailable")
        values = asdict(result)
        values.pop("id")
        warnings = ["research_demo", "score_is_not_authorship_probability", "english_only_language_not_verified"]
        if result.truncated:
            warnings.append("text_truncated_to_model_window")
        return {**values, "request_id": request.state.request_id,
                "label": "machine" if result.prediction else "human",
                "threshold_mode": runtime.detector.package.threshold.mode, "warnings": warnings}

    return app
