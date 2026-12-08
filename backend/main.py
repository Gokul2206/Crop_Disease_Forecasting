from contextlib import asynccontextmanager
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from inference import DEFAULT_TIFF, TerraSpectraInferenceEngine, resolve_raw_tiff
from tiling import DEFAULT_STITCHED_TIFF, RasterTilingEngine

engine: TerraSpectraInferenceEngine | None = None
tiling_engine: RasterTilingEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, tiling_engine
    engine = TerraSpectraInferenceEngine()
    tiling_engine = RasterTilingEngine()
    print(
        f"TerraSpectra API v0.4 ready | Device: {engine.device} | "
        f"Weights Loaded: {engine.weights_loaded} | Params: {engine.param_count:,}"
    )
    yield
    engine = None
    tiling_engine = None


app = FastAPI(
    title="TerraSpectra Hyperspectral Inference & Tiling API",
    description="Windowed Rasterio tiling, stitched GeoTIFF export, ViT attention, and historical spectral progression API.",
    version="0.4.0",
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
    if engine is None or tiling_engine is None:
        raise HTTPException(status_code=503, detail="Inference engines not initialized.")
    raw_tiff = resolve_raw_tiff()
    return {
        "status": "online",
        "version": "0.4.0",
        "model": "TerraSpectraHybrid3DCNNViT",
        "parameters": engine.param_count,
        "weights_loaded": engine.weights_loaded,
        "device": str(engine.device),
        "default_raster_ready": DEFAULT_TIFF.exists(),
        "stitched_map_ready": DEFAULT_STITCHED_TIFF.exists(),
        "spectral_source": raw_tiff.name if raw_tiff.exists() else None,
    }


@app.get("/api/farm-bounds")
def get_farm_bounds():
    if engine is None or not DEFAULT_TIFF.exists():
        raise HTTPException(status_code=404, detail="Georeferenced GeoTIFF not found.")
    return engine.get_farm_bounds(DEFAULT_TIFF)


@app.get("/api/predict")
def predict_default_raster(
    batch_size: int = Query(default=16, ge=1, le=64),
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


@app.get("/api/attention/{patch_id}")
def get_patch_attention(patch_id: int):
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    if not DEFAULT_TIFF.exists():
        raise HTTPException(status_code=404, detail=f"Raster not found at {DEFAULT_TIFF}")
    try:
        return engine.extract_patch_attention(patch_id, DEFAULT_TIFF)
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/timeline")
def get_historical_timeline():
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    if not DEFAULT_TIFF.exists():
        raise HTTPException(status_code=404, detail=f"Raster not found at {DEFAULT_TIFF}")
    return engine.build_historical_timeline(DEFAULT_TIFF)


@app.post("/api/predict-tiled")
async def predict_tiled_raster(
    file: UploadFile | None = File(default=None, description="Optional 30-band or 200-band GeoTIFF"),
    stride: int = Query(default=16, ge=8, le=32, description="Sliding-window stride (16 = 50% overlap)"),
    batch_size: int = Query(default=16, ge=1, le=64),
):
    if engine is None or tiling_engine is None:
        raise HTTPException(status_code=503, detail="Tiling engine not initialized.")

    tmp_upload: Path | None = None
    tmp_pca: Path | None = None
    try:
        pca_variance_pct = None
        if file is not None:
            if not file.filename or not file.filename.lower().endswith((".tif", ".tiff")):
                raise HTTPException(status_code=400, detail="Only GeoTIFF (.tif / .tiff) files are supported.")
            contents = await file.read()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".tif") as tmp:
                tmp.write(contents)
                tmp_upload = Path(tmp.name)

            with tempfile.NamedTemporaryFile(delete=False, suffix="_pca30.tif") as tmp_p:
                tmp_pca = Path(tmp_p.name)

            target_tiff, pca_variance_pct = engine.ensure_30_band_geotiff(tmp_upload, tmp_pca)
            bounds_info = engine.get_farm_bounds(target_tiff)
        else:
            if not DEFAULT_TIFF.exists():
                raise HTTPException(status_code=404, detail=f"Default raster not found at {DEFAULT_TIFF}")
            target_tiff = DEFAULT_TIFF
            bounds_info = engine.get_farm_bounds(DEFAULT_TIFF)

        res = tiling_engine.run_tiled_inference(
            input_tiff=target_tiff,
            output_tiff=DEFAULT_STITCHED_TIFF,
            stride=stride,
            batch_size=batch_size,
        )
        meta = res["meta"]
        meta["pca_applied_live"] = pca_variance_pct is not None
        meta["pca_variance_pct"] = pca_variance_pct
        meta["uploaded_filename"] = file.filename if file else DEFAULT_TIFF.name
        meta["stitched_download_url"] = "/api/stitched-map"

        return {
            "meta": meta,
            "bounds": bounds_info,
            "predictions": res["predictions"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if tmp_upload and tmp_upload.exists():
            tmp_upload.unlink(missing_ok=True)
        if tmp_pca and tmp_pca.exists():
            tmp_pca.unlink(missing_ok=True)


@app.post("/api/predict-upload")
async def predict_uploaded_raster(
    file: UploadFile = File(..., description="30-band PCA or 200-band raw GeoTIFF (.tif/.tiff)"),
    batch_size: int = Query(default=16, ge=1, le=64),
):
    return await predict_tiled_raster(file=file, stride=16, batch_size=batch_size)


@app.get("/api/stitched-map")
def download_stitched_geotiff():
    if not DEFAULT_STITCHED_TIFF.exists():
        raise HTTPException(
            status_code=404,
            detail="Stitched GeoTIFF not generated yet. Call POST /api/predict-tiled first.",
        )
    return FileResponse(
        path=DEFAULT_STITCHED_TIFF,
        media_type="image/tiff",
        filename="terraspectra_stitched_risk_map.tif",
    )