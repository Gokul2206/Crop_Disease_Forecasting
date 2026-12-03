from contextlib import asynccontextmanager
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from inference import DEFAULT_TIFF, TerraSpectraInferenceEngine, resolve_raw_tiff

engine: TerraSpectraInferenceEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = TerraSpectraInferenceEngine()
    print(
        f"TerraSpectra API ready | Device: {engine.device} | "
        f"Weights Loaded: {engine.weights_loaded} | Params: {engine.param_count:,}"
    )
    yield
    engine = None


app = FastAPI(
    title="TerraSpectra Hyperspectral Inference API",
    description="High-throughput 3D-CNN + Vision Transformer REST API for pre-symptomatic crop blight detection.",
    version="0.3.1",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    raw_tiff = resolve_raw_tiff()
    return {
        "status": "online",
        "model": "TerraSpectraHybrid3DCNNViT",
        "parameters": engine.param_count,
        "weights_loaded": engine.weights_loaded,
        "device": str(engine.device),
        "default_raster_ready": DEFAULT_TIFF.exists(),
        "spectral_source": raw_tiff.name if raw_tiff.exists() else None,
    }


@app.get("/api/farm-bounds")
def get_farm_bounds():
    if engine is None or not DEFAULT_TIFF.exists():
        raise HTTPException(status_code=404, detail="Georeferenced GeoTIFF not found.")
    return engine.get_farm_bounds(DEFAULT_TIFF)


@app.get("/api/predict")
def predict_default_raster(
    batch_size: int = Query(default=16, ge=1, le=64, description="Chunk batch size for 3D-CNN+ViT inference"),
):
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    if not DEFAULT_TIFF.exists():
        raise HTTPException(status_code=404, detail=f"Raster not found at {DEFAULT_TIFF}")
    return engine.predict_raster(DEFAULT_TIFF, batch_size=batch_size)


@app.get("/api/spectrum/{patch_id}")
def get_patch_spectrum(patch_id: int):
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    try:
        return engine.extract_patch_spectrum(patch_id)
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/predict-upload")
async def predict_uploaded_raster(
    file: UploadFile = File(..., description="30-band PCA or 200-band raw GeoTIFF (.tif/.tiff)"),
    batch_size: int = Query(default=16, ge=1, le=64),
):
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    if not file.filename or not file.filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(status_code=400, detail="Only GeoTIFF (.tif / .tiff) files are supported.")

    tmp_path = None
    try:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tif") as tmp:
            tmp.write(contents)
            tmp_path = Path(tmp.name)

        result = engine.predict_raster(tmp_path, batch_size=batch_size)
        result["bounds"] = engine.get_farm_bounds(tmp_path)
        result["meta"]["uploaded_filename"] = file.filename
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)