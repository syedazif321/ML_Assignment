"""
FastAPI application.

Run locally (from the project root):
    .venv/bin/uvicorn src.api.main:app --reload
Production (Render etc.):
    uvicorn src.api.main:app --host 0.0.0.0 --port $PORT
or simply:
    python -m src.api.main        (reads HOST / PORT from the environment)
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

from preprocessing import ALL_FEATURES

from . import predictor
from .predictor import ModelRegistry, ModelUnavailableError
from .schemas import (CATEGORY_VALUES, EQUIVOCAL_MESSAGE, HealthResponse, ModelKey,
                      PredictionRequest, PredictionResponse)
from .settings import (AGE_MAX, AGE_MIN, API_TITLE, API_VERSION, DISCLAIMER, EVALUATION_SUMMARY,
                       MODEL_DIR, NO_MARKER_WARNING, PRIMARY_MODEL_KEY, TRAINING_AGE_MAX,
                       TRAINING_AGE_MIN)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api")


def create_app(model_dir: Path | None = None, registry: ModelRegistry | None = None) -> FastAPI:
    """
    model_dir : where to load models from (default: project models/ folder)
    registry  : a ready-made registry (tests use this to inject mocked models)
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Models are loaded ONCE here, not per request.
        app.state.registry = registry or ModelRegistry.load(model_dir or MODEL_DIR)
        if not app.state.registry.is_ready(PRIMARY_MODEL_KEY):
            logger.error("primary model is NOT ready; /predict will return 503")
        yield

    app = FastAPI(title=API_TITLE, version=API_VERSION, lifespan=lifespan,
                  description=f"**{DISCLAIMER}**")

    @app.exception_handler(ModelUnavailableError)
    async def model_unavailable(_: Request, exc: ModelUnavailableError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception):
        logger.exception("unexpected error")   # details stay in the server log
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @app.get("/")
    def root(request: Request) -> dict:
        registry_ = request.app.state.registry
        return {
            "name": API_TITLE,
            "version": API_VERSION,
            "status": "ok" if registry_.is_ready(PRIMARY_MODEL_KEY) else "unavailable",
            "endpoints": {"GET /health": "health check", "GET /model-info": "model details",
                          "POST /predict": "prediction (default model: logistic_regression)",
                          "POST /predict?model=random_forest": "secondary model",
                          "GET /docs": "interactive Swagger documentation"},
            "disclaimer": DISCLAIMER,
        }

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        registry_ = request.app.state.registry
        ready = registry_.is_ready(PRIMARY_MODEL_KEY)
        body = {"status": "ok" if ready else "unavailable", "primary_model_ready": ready,
                "models": {k.value: "ready" if registry_.is_ready(k.value) else "unavailable"
                           for k in ModelKey}}
        return JSONResponse(status_code=200 if ready else 503, content=body)

    @app.get("/model-info")
    def model_info(request: Request) -> dict:
        registry_ = request.app.state.registry
        return {
            "primary_model": PRIMARY_MODEL_KEY,
            "models": predictor.model_info(registry_),
            "unavailable_models": sorted(registry_.errors),
            "classes": ["ADENO", "SQUAMOUS"],
            "input_features": ALL_FEATURES,
            "allowed_values": {"age": f"number between {AGE_MIN} and {AGE_MAX}",
                               **CATEGORY_VALUES},
            "training_age_range": [TRAINING_AGE_MIN, TRAINING_AGE_MAX],
            "marker_rules": {
                "null_or_omitted": "treated as 'not_tested', never as 'negative'",
                "equivocal": EQUIVOCAL_MESSAGE,
                "no_marker_warning": NO_MARKER_WARNING,
            },
            "evaluation_summary": EVALUATION_SUMMARY,
            "disclaimer": DISCLAIMER,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request,
                model: ModelKey = Query(ModelKey.logistic_regression,
                                        description="Which saved model to use.")):
        loaded = request.app.state.registry.get(model.value)
        return predictor.predict(loaded, payload)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")))
