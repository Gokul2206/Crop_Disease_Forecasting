import time
from pathlib import Path
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from model import TerraSpectraHybrid3DCNNViT

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
DEFAULT_TIFF = DATA_DIR / "reduced_hyperspectral.tif"
WEIGHTS_PATH = BASE_DIR / "terraspectra_weights.pth"

RAW_TIFF_CANDIDATES = [
    DATA_DIR / "mock_hyperspectral.tif",
    DATA_DIR / "raw_hyperspectral.tif",
    DATA_DIR / "hyperspectral_cube.tif",
]

STRESS_MAP = {0: 1, 1: 5, 2: 10}
LABEL_NAMES = {
    0: "Healthy Canopy",
    1: "Moderate Stress",
    2: "Severe Fungal Blight",
}


def resolve_raw_tiff() -> Path:
    for candidate in RAW_TIFF_CANDIDATES:
        if candidate.exists():
            return candidate
    return DEFAULT_TIFF


class TerraSpectraInferenceEngine:
    """
    Loads the trained 3D-CNN + ViT Hybrid model once at startup and performs
    batched, chunked inference and real spectral extraction over GeoTIFFs.
    """

    def __init__(self, weights_path: Path = WEIGHTS_PATH, patch_size: int = 32):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.patch_size = patch_size
        self.weights_path = Path(weights_path)

        self.model = TerraSpectraHybrid3DCNNViT(num_classes=3).to(self.device)
        if self.weights_path.exists():
            state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.weights_loaded = True
        else:
            self.weights_loaded = False

        self.model.eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())

    def get_farm_bounds(self, tiff_path: Path = DEFAULT_TIFF) -> dict:
        with rasterio.open(tiff_path) as src:
            bounds = src.bounds
            center_lng = round((bounds.left + bounds.right) / 2.0, 6)
            center_lat = round((bounds.bottom + bounds.top) / 2.0, 6)

            return {
                "crs": str(src.crs),
                "dimensions": {"width": src.width, "height": src.height, "bands": src.count},
                "center": [center_lng, center_lat],
                "bounds": {
                    "west": round(bounds.left, 6),
                    "south": round(bounds.bottom, 6),
                    "east": round(bounds.right, 6),
                    "north": round(bounds.top, 6),
                },
                "footprint": {
                    "type": "Feature",
                    "properties": {"name": "TerraSpectra GeoTIFF Footprint"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [bounds.left, bounds.top],
                            [bounds.right, bounds.top],
                            [bounds.right, bounds.bottom],
                            [bounds.left, bounds.bottom],
                            [bounds.left, bounds.top],
                        ]],
                    },
                },
            }

    def _compress_to_30_bands(self, cube: np.ndarray) -> tuple[np.ndarray, float | None]:
        """Compress a >30-band hyperspectral cube to 30 PCA components on the fly."""
        bands, h, w = cube.shape
        if bands == 30:
            return cube, None
        if bands < 30:
            raise ValueError(f"Expected at least 30 spectral bands, received {bands}.")

        flat = cube.reshape(bands, -1).T  # (H*W, Bands)
        pca = PCA(n_components=30, random_state=42)
        reduced = pca.fit_transform(flat).T.reshape(30, h, w).astype(np.float32)
        variance_pct = round(float(np.sum(pca.explained_variance_ratio_)) * 100.0, 2)
        return reduced, variance_pct

    def predict_raster(self, tiff_path: Path = DEFAULT_TIFF, batch_size: int = 16) -> dict:
        t0 = time.perf_counter()

        with rasterio.open(tiff_path) as src:
            raw_cube = src.read().astype(np.float32)  # (Bands, H, W)
            transform = src.transform
            crs = str(src.crs)
            orig_bands, h, w = raw_cube.shape

        cube, pca_variance_pct = self._compress_to_30_bands(raw_cube)
        ps = self.patch_size
        patches = []
        coords = []

        patch_id = 0
        for i in range(0, h - ps + 1, ps):
            for j in range(0, w - ps + 1, ps):
                patches.append(cube[:, i:i + ps, j:j + ps])
                lng, lat = transform * (j + ps / 2.0, i + ps / 2.0)
                coords.append((patch_id, round(float(lng), 6), round(float(lat), 6)))
                patch_id += 1

        if not patches:
            raise ValueError(f"Raster dimensions ({h}x{w}) are smaller than patch size {ps}x{ps}.")

        patch_array = np.stack(patches, axis=0)  # (N, 30, 32, 32)
        predictions = []

        with torch.no_grad():
            for start in range(0, len(patch_array), batch_size):
                batch_np = patch_array[start:start + batch_size]
                batch_tensor = torch.from_numpy(batch_np).to(self.device)

                logits = self.model(batch_tensor)
                probs = F.softmax(logits, dim=1).cpu().numpy()
                pred_classes = probs.argmax(axis=1)

                for offset, cls_idx in enumerate(pred_classes):
                    cls_int = int(cls_idx)
                    pid, lng, lat = coords[start + offset]
                    prob_vec = probs[offset]

                    predictions.append({
                        "patch_id": pid,
                        "lng": lng,
                        "lat": lat,
                        "predicted_class": cls_int,
                        "stress_level": STRESS_MAP[cls_int],
                        "status": LABEL_NAMES[cls_int],
                        "confidence": round(float(prob_vec[cls_int]) * 100.0, 2),
                        "probabilities": {
                            "healthy": round(float(prob_vec[0]), 4),
                            "moderate": round(float(prob_vec[1]), 4),
                            "severe": round(float(prob_vec[2]), 4),
                        },
                    })

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        severe_count = sum(1 for p in predictions if p["predicted_class"] == 2)
        moderate_count = sum(1 for p in predictions if p["predicted_class"] == 1)
        healthy_count = sum(1 for p in predictions if p["predicted_class"] == 0)

        return {
            "meta": {
                "model": "TerraSpectraHybrid3DCNNViT",
                "device": str(self.device),
                "crs": crs,
                "input_bands": orig_bands,
                "pca_applied_live": pca_variance_pct is not None,
                "pca_variance_pct": pca_variance_pct,
                "batch_size": batch_size,
                "total_patches": len(predictions),
                "inference_ms": elapsed_ms,
                "summary": {
                    "healthy": healthy_count,
                    "moderate": moderate_count,
                    "severe": severe_count,
                },
            },
            "predictions": predictions,
        }

    def extract_patch_spectrum(self, patch_id: int, tiff_path: Path | None = None) -> dict:
        """
        Extract real band-by-band mean reflectance for a patch alongside
        a healthy canopy reference spectrum (outer corner patch #0).
        """
        target_path = Path(tiff_path) if tiff_path else resolve_raw_tiff()
        with rasterio.open(target_path) as src:
            cube = src.read().astype(np.float32)  # (Bands, H, W)
            bands, h, w = cube.shape

        ps = self.patch_size
        cols = w // ps
        rows = h // ps
        total_patches = rows * cols

        if patch_id < 0 or patch_id >= total_patches:
            raise IndexError(f"patch_id must be between 0 and {total_patches - 1}.")

        r, c = divmod(patch_id, cols)
        patch_cube = cube[:, r * ps:(r + 1) * ps, c * ps:(c + 1) * ps]
        ref_cube = cube[:, 0:ps, 0:ps]  # Corner patch #0 = healthy outer canopy

        patch_curve = patch_cube.mean(axis=(1, 2))
        ref_curve = ref_cube.mean(axis=(1, 2))

        # Compute NDVI proxy & NIR drop when full 200-band spectrum is available
        if bands >= 150:
            red_val = float(patch_curve[45:65].mean())
            nir_val = float(patch_curve[120:165].mean())
            ref_nir = float(ref_curve[120:165].mean())
            ndvi = (nir_val - red_val) / (abs(nir_val) + abs(red_val) + 1e-6)
            nir_drop_pct = ((nir_val - ref_nir) / (abs(ref_nir) + 1e-6)) * 100.0
        else:
            ndvi = float(np.clip(0.5 + 0.1 * patch_curve[0], -1.0, 1.0))
            nir_drop_pct = 0.0

        # Downsample evenly to 50 points for crisp SVG rendering while preserving full band axis
        step = max(1, bands // 50)
        indices = list(range(0, bands, step))

        return {
            "patch_id": patch_id,
            "source_file": target_path.name,
            "total_bands": bands,
            "ndvi": round(ndvi, 3),
            "nir_delta_pct": round(nir_drop_pct, 2),
            "band_indices": indices,
            "patch_reflectance": [round(float(patch_curve[idx]), 4) for idx in indices],
            "healthy_reference": [round(float(ref_curve[idx]), 4) for idx in indices],
        }