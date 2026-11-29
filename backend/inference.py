import time
from pathlib import Path
import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from model import TerraSpectraHybrid3DCNNViT

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
DEFAULT_TIFF = DATA_DIR / "reduced_hyperspectral.tif"
WEIGHTS_PATH = BASE_DIR / "terraspectra_weights.pth"

STRESS_MAP = {0: 1, 1: 5, 2: 10}
LABEL_NAMES = {
    0: "Healthy Canopy",
    1: "Moderate Stress",
    2: "Severe Fungal Blight",
}


class TerraSpectraInferenceEngine:
    """
    Loads the trained 3D-CNN + ViT Hybrid model once at startup and performs
    batched, chunked inference over georeferenced hyperspectral GeoTIFFs.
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

    def predict_raster(self, tiff_path: Path = DEFAULT_TIFF, batch_size: int = 16) -> dict:
        t0 = time.perf_counter()

        with rasterio.open(tiff_path) as src:
            cube = src.read().astype(np.float32)  # (Bands, H, W)
            transform = src.transform
            crs = str(src.crs)
            _, h, w = cube.shape

        ps = self.patch_size
        patches = []
        coords = []

        # Chunk raster into aligned spatial-spectral tiles with exact GPS centers
        patch_id = 0
        for i in range(0, h - ps + 1, ps):
            for j in range(0, w - ps + 1, ps):
                patches.append(cube[:, i:i + ps, j:j + ps])
                lng, lat = transform * (j + ps / 2.0, i + ps / 2.0)
                coords.append((patch_id, round(float(lng), 6), round(float(lat), 6)))
                patch_id += 1

        patch_array = np.stack(patches, axis=0)  # (N, 30, 32, 32)
        predictions = []

        # Run chunked batched inference without tracking gradients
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