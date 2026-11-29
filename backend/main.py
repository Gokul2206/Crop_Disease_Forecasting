from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from inference import DEFAULT_TIFF, TerraSpectraInferenceEngine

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
    version="0.3.0",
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
    return {
        "status": "online",
        "model": "TerraSpectraHybrid3DCNNViT",
        "parameters": engine.param_count,
        "weights_loaded": engine.weights_loaded,
        "device": str(engine.device),
        "default_raster_ready": DEFAULT_TIFF.exists(),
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