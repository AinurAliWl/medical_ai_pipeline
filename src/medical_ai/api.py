"""Local MRI research demo API; a trained run bundle is supplied at startup."""

from contextlib import asynccontextmanager
from io import BytesIO
import logging
import os
import warnings

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000


def create_app(run_dir=None, device="cpu") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        configured_run = run_dir or os.environ.get("MODEL_RUN_DIR")
        if configured_run:
            from .workflows import ImagePredictor

            try:
                app.state.predictor = ImagePredictor(configured_run, device)
            except (OSError, ValueError, RuntimeError):
                logging.getLogger(__name__).exception("Could not load the configured MRI run")
        yield
        app.state.predictor = None

    app = FastAPI(
        title="MRI Classification Research Demo",
        version="0.2.0",
        lifespan=lifespan,
        description="Experimental classification of dataset images. Scores are uncalibrated model outputs.",
    )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        predictor = app.state.predictor
        if predictor is None:
            raise HTTPException(503, "A trained MRI run bundle is not loaded.")
        return {"status": "ready", "model_id": predictor.meta["checkpoint_sha256"][:12]}

    @app.post("/predict")
    def predict(file: UploadFile = File(...)):
        if app.state.predictor is None:
            raise HTTPException(503, "A trained MRI run bundle is not loaded.")
        raw = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image exceeds 10 MiB.")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(raw)) as image:
                    if image.format not in {"PNG", "JPEG"}:
                        raise ValueError("Unsupported image format.")
                    if image.width * image.height > MAX_IMAGE_PIXELS:
                        raise ValueError("Image dimensions are too large.")
                    image.load()
                    return app.state.predictor.predict(image)
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombWarning,
            Image.DecompressionBombError,
        ) as error:
            raise HTTPException(422, "Upload a valid PNG or JPEG within the image size limits.") from error

    return app


app = create_app()
