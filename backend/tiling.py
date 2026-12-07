import time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from model import TerraSpectraHybrid3DCNNViT

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = ROOT_DIR / "docs"

DEFAULT_INPUT_TIFF = DATA_DIR / "reduced_hyperspectral.tif"
DEFAULT_STITCHED_TIFF = DATA_DIR / "stitched_risk_map.tif"
WEIGHTS_PATH = BASE_DIR / "terraspectra_weights.pth"

LABEL_NAMES = {
    0: "Healthy Canopy",
    1: "Moderate Stress",
    2: "Severe Fungal Blight",
}


def compute_window_offsets(length: int, tile_size: int, stride: int) -> list[int]:
    """Generate sliding-window start offsets ensuring 100% edge coverage."""
    if length <= tile_size:
        return [0]
    offsets = list(range(0, length - tile_size + 1, stride))
    if offsets[-1] != length - tile_size:
        offsets.append(length - tile_size)
    return offsets


def build_blend_kernel(tile_size: int) -> np.ndarray:
    """2D raised-cosine spatial weight kernel (0.2 border -> 1.0 center) for seamless overlap stitching."""
    axis = np.hanning(tile_size).astype(np.float32)
    return 0.2 + 0.8 * np.outer(axis, axis)


class RasterTilingEngine:
    """Memory-bounded Rasterio windowed tiling & stitching engine backed by 3D-CNN + ViT."""

    def __init__(self, weights_path: Path = WEIGHTS_PATH, tile_size: int = 32):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tile_size = tile_size
        self.weights_path = Path(weights_path)

        self.model = TerraSpectraHybrid3DCNNViT(num_classes=3).to(self.device)
        if self.weights_path.exists():
            state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.weights_loaded = True
        else:
            self.weights_loaded = False
            print(f"[WARN] Weights not found at {self.weights_path}; using initialized weights.")

        self.model.eval()
        self.blend_kernel = build_blend_kernel(tile_size)

    def _run_batch(self, batch_tiles: list[np.ndarray]) -> np.ndarray:
        batch_np = np.stack(batch_tiles, axis=0)  # (B, 30, tile_size, tile_size)
        tensor = torch.from_numpy(batch_np).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            return F.softmax(logits, dim=1).cpu().numpy()

    def _accumulate_tiles(
        self,
        probs: np.ndarray,
        coords: list[tuple[int, int]],
        prob_acc: np.ndarray,
        weight_acc: np.ndarray,
        coverage_count: np.ndarray,
    ):
        ts = self.tile_size
        k = self.blend_kernel
        for idx, (r, c) in enumerate(coords):
            p = probs[idx]
            prob_acc[0, r:r + ts, c:c + ts] += p[0] * k
            prob_acc[1, r:r + ts, c:c + ts] += p[1] * k
            prob_acc[2, r:r + ts, c:c + ts] += p[2] * k
            weight_acc[r:r + ts, c:c + ts] += k
            coverage_count[r:r + ts, c:c + ts] += 1

    def _summarize_stitched_grid(
        self,
        blended_probs: np.ndarray,
        risk_score_map: np.ndarray,
        transform,
        cell_size: int = 32,
    ) -> list[dict]:
        _, h, w = blended_probs.shape
        cells = []
        patch_id = 0
        for i in range(0, h - cell_size + 1, cell_size):
            for j in range(0, w - cell_size + 1, cell_size):
                cell_probs = blended_probs[:, i:i + cell_size, j:j + cell_size].mean(axis=(1, 2))
                cls_int = int(np.argmax(cell_probs))
                mean_risk = float(risk_score_map[i:i + cell_size, j:j + cell_size].mean())
                lng, lat = transform * (j + cell_size / 2.0, i + cell_size / 2.0)

                cells.append({
                    "patch_id": patch_id,
                    "lng": round(float(lng), 6),
                    "lat": round(float(lat), 6),
                    "predicted_class": cls_int,
                    "stress_level": round(mean_risk, 2),
                    "status": LABEL_NAMES[cls_int],
                    "confidence": round(float(cell_probs[cls_int]) * 100.0, 2),
                    "probabilities": {
                        "healthy": round(float(cell_probs[0]), 4),
                        "moderate": round(float(cell_probs[1]), 4),
                        "severe": round(float(cell_probs[2]), 4),
                    },
                })
                patch_id += 1
        return cells

    def run_tiled_inference(
        self,
        input_tiff: Path = DEFAULT_INPUT_TIFF,
        output_tiff: Path = DEFAULT_STITCHED_TIFF,
        stride: int = 16,
        batch_size: int = 16,
    ) -> dict:
        t0 = time.perf_counter()
        input_tiff = Path(input_tiff)
        output_tiff = Path(output_tiff)
        ts = self.tile_size

        with rasterio.open(input_tiff) as src:
            bands, height, width = src.count, src.height, src.width
            transform = src.transform
            crs = src.crs
            bounds = src.bounds

            if bands != 30:
                raise ValueError(f"Expected 30-band PCA GeoTIFF; received {bands} bands.")

            row_offsets = compute_window_offsets(height, ts, stride)
            col_offsets = compute_window_offsets(width, ts, stride)
            total_tiles = len(row_offsets) * len(col_offsets)

            prob_acc = np.zeros((3, height, width), dtype=np.float32)
            weight_acc = np.zeros((height, width), dtype=np.float32)
            coverage_count = np.zeros((height, width), dtype=np.uint16)

            batch_tiles: list[np.ndarray] = []
            batch_coords: list[tuple[int, int]] = []
            peak_batch_mb = 0.0

            for r in row_offsets:
                for c in col_offsets:
                    win = Window(col_off=c, row_off=r, width=ts, height=ts)
                    tile = src.read(window=win).astype(np.float32)
                    batch_tiles.append(tile)
                    batch_coords.append((r, c))

                    if len(batch_tiles) == batch_size:
                        peak_batch_mb = max(peak_batch_mb, (len(batch_tiles) * tile.nbytes) / (1024 * 1024))
                        probs = self._run_batch(batch_tiles)
                        self._accumulate_tiles(probs, batch_coords, prob_acc, weight_acc, coverage_count)
                        batch_tiles.clear()
                        batch_coords.clear()

            if batch_tiles:
                peak_batch_mb = max(peak_batch_mb, (len(batch_tiles) * batch_tiles[0].nbytes) / (1024 * 1024))
                probs = self._run_batch(batch_tiles)
                self._accumulate_tiles(probs, batch_coords, prob_acc, weight_acc, coverage_count)

        blended_probs = prob_acc / np.maximum(weight_acc[np.newaxis, :, :], 1e-6)
        class_map = np.argmax(blended_probs, axis=0).astype(np.float32)
        risk_score_map = (1.0 * blended_probs[0] + 5.0 * blended_probs[1] + 10.0 * blended_probs[2]).astype(np.float32)
        severe_prob_map = blended_probs[2].astype(np.float32)

        output_tiff.parent.mkdir(parents=True, exist_ok=True)
        out_profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 3,
            "dtype": "float32",
            "crs": crs,
            "transform": transform,
            "compress": "lzw",
        }
        with rasterio.open(output_tiff, "w", **out_profile) as dst:
            dst.write(class_map, 1)
            dst.set_band_description(1, "predicted_class")
            dst.write(risk_score_map, 2)
            dst.set_band_description(2, "blight_risk_score_1_to_10")
            dst.write(severe_prob_map, 3)
            dst.set_band_description(3, "severe_blight_probability")

        grid_predictions = self._summarize_stitched_grid(blended_probs, risk_score_map, transform, cell_size=ts)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        full_cube_mb = round((bands * height * width * 4) / (1024 * 1024), 2)
        pixel_total = height * width

        return {
            "meta": {
                "engine": "Rasterio Windowed Tiling + Center-Weighted Stitching",
                "device": str(self.device),
                "crs": str(crs),
                "raster_shape": [bands, height, width],
                "tile_size": ts,
                "stride": stride,
                "overlap_pct": round((1.0 - stride / ts) * 100.0, 1),
                "total_tiles_processed": total_tiles,
                "batch_size": batch_size,
                "peak_batch_ram_mb": round(peak_batch_mb, 3),
                "full_cube_ram_mb": full_cube_mb,
                "inference_and_stitch_ms": elapsed_ms,
                "output_geotiff": str(output_tiff),
                "bounds": {
                    "west": round(bounds.left, 6),
                    "south": round(bounds.bottom, 6),
                    "east": round(bounds.right, 6),
                    "north": round(bounds.top, 6),
                },
                "pixel_coverage_pct": round(float((coverage_count > 0).mean()) * 100.0, 2),
                "pixel_summary_pct": {
                    "healthy": round(float((class_map == 0).sum() / pixel_total) * 100.0, 2),
                    "moderate": round(float((class_map == 1).sum() / pixel_total) * 100.0, 2),
                    "severe": round(float((class_map == 2).sum() / pixel_total) * 100.0, 2),
                },
            },
            "predictions": grid_predictions,
            "arrays": {
                "coverage_count": coverage_count,
                "risk_score_map": risk_score_map,
                "class_map": class_map,
                "bounds": bounds,
            },
        }


def save_stitch_preview(result: dict, out_path: Path = DOCS_DIR / "stitched_risk_preview.png"):
    arrays = result["arrays"]
    meta = result["meta"]
    bounds = arrays["bounds"]
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), facecolor="#0b0f17")

    im0 = axes[0].imshow(arrays["coverage_count"], cmap="viridis", extent=extent, aspect="auto")
    axes[0].set_title(f"Window Overlap ({meta['total_tiles_processed']} Tiles, {meta['overlap_pct']}%)", fontsize=9.5, pad=8)
    axes[0].set_xlabel("Longitude (°E)", fontsize=8)
    axes[0].set_ylabel("Latitude (°N)", fontsize=8)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="Tiles / Pixel")

    im1 = axes[1].imshow(arrays["risk_score_map"], cmap="RdYlGn_r", vmin=1.0, vmax=10.0, extent=extent, aspect="auto")
    axes[1].set_title("Stitched Continuous Risk (1–10)", fontsize=9.5, pad=8)
    axes[1].set_xlabel("Longitude (°E)", fontsize=8)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Stress Score")

    cmap_cls = ListedColormap(["#22c55e", "#f5b72f", "#ef4444"])
    im2 = axes[2].imshow(arrays["class_map"], cmap=cmap_cls, vmin=0, vmax=2, extent=extent, aspect="auto")
    axes[2].set_title(f"Stitched Risk GeoTIFF ({meta['crs']})", fontsize=9.5, pad=8)
    axes[2].set_xlabel("Longitude (°E)", fontsize=8)
    cbar2 = fig.colorbar(im2, ax=axes[2], ticks=[0, 1, 2], fraction=0.046, pad=0.04)
    cbar2.ax.set_yticklabels(["Healthy", "Moderate", "Severe"], fontsize=8)

    for ax in axes:
        ax.tick_params(labelsize=7.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    engine = RasterTilingEngine()
    res = engine.run_tiled_inference(
        input_tiff=DEFAULT_INPUT_TIFF,
        output_tiff=DEFAULT_STITCHED_TIFF,
        stride=16,
        batch_size=16,
    )
    preview_path = save_stitch_preview(res)
    m = res["meta"]

    with rasterio.open(DEFAULT_STITCHED_TIFF) as verify_src:
        stitched_crs = str(verify_src.crs)
        stitched_shape = (verify_src.count, verify_src.height, verify_src.width)
        stitched_kb = round(DEFAULT_STITCHED_TIFF.stat().st_size / 1024.0, 2)

    print("=" * 68)
    print("  TERRASPECTRA — WEEK 4 DAY 1: WINDOWED TILING & STITCHING AUDIT")
    print("=" * 68)
    print(f"Device                 : {m['device']}")
    print(f"Tile Config            : {m['tile_size']}x{m['tile_size']} | Stride: {m['stride']} ({m['overlap_pct']}% overlap)")
    print(f"Total Tiles Streamed   : {m['total_tiles_processed']} tiles (batch={m['batch_size']})")
    print(f"Memory Footprint       : {m['peak_batch_ram_mb']} MB peak batch vs {m['full_cube_ram_mb']} MB full cube")
    print(f"Inference + Stitching  : {m['inference_and_stitch_ms']} ms")
    print(f"Pixel Coverage         : {m['pixel_coverage_pct']}%")
    print(f"Stitched GeoTIFF       : {DEFAULT_STITCHED_TIFF.name} ({stitched_kb} KB)")
    print(f"Stitched Shape & CRS   : {stitched_shape} | {stitched_crs}")
    print(
        f"Stitched Pixel Split   : Healthy {m['pixel_summary_pct']['healthy']}% | "
        f"Moderate {m['pixel_summary_pct']['moderate']}% | Severe {m['pixel_summary_pct']['severe']}%"
    )
    print(f"Preview Plot Saved     : {preview_path}")
    print("=" * 68)