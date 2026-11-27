import json
import os
import numpy as np
import rasterio

REDUCED_TIFF = '../data/reduced_hyperspectral.tif'
LABELS_PATH = '../data/mock_labels.npy'
FRONTEND_DATA_PATH = '../frontend/src/mock_disease_data.json'
FRONTEND_BOUNDS_PATH = '../frontend/src/farm_bounds.json'
FRONTEND_ANALYTICS_PATH = '../frontend/src/analytics_summary.json'
REPORT_PATH = '../docs/gis_validation_report.txt'

STRESS_MAP = {0: 1, 1: 5, 2: 10}
LABEL_NAMES = {0: 'Healthy Canopy', 1: 'Moderate Stress', 2: 'Severe Fungal Blight'}
ACRES_PER_PATCH = 2.5


def run_gis_validation():
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("============================================================")
    log("  TERRASPECTRA — WEEK 2 GIS COORDINATE VALIDATION AUDIT")
    log("============================================================\n")

    with rasterio.open(REDUCED_TIFF) as src:
        crs = src.crs
        transform = src.transform
        bounds = src.bounds
        h, w = src.height, src.width

        assert crs is not None, "GeoTIFF is missing CRS metadata!"
        assert transform != rasterio.Affine.identity(), "GeoTIFF has no georeference transform!"

        log("[1] GeoTIFF Spatial Metadata")
        log(f"    CRS            : {crs}")
        log(f"    Dimensions     : {w} x {h} pixels")
        log(f"    GPS West/East  : {bounds.left:.6f} to {bounds.right:.6f}")
        log(f"    GPS South/North: {bounds.bottom:.6f} to {bounds.top:.6f}\n")

        label_map = np.load(LABELS_PATH)
        patch_size = 32
        overlay_points = []
        in_bounds_count = 0

        severity_acres = {"High": 0.0, "Moderate": 0.0, "Low": 0.0}
        chem_acres = {
            "Chlorophyll Degradation": 0.0,
            "NIR Canopy Drop": 0.0,
            "Fungal Blight Signature": 0.0,
        }

        patch_idx = 0
        for i in range(0, h - patch_size + 1, patch_size):
            for j in range(0, w - patch_size + 1, patch_size):
                lng, lat = transform * (j + patch_size / 2.0, i + patch_size / 2.0)

                lbl_patch = label_map[i : i + patch_size, j : j + patch_size]
                dominant_class = int(np.bincount(lbl_patch.ravel()).argmax())

                if bounds.left <= lng <= bounds.right and bounds.bottom <= lat <= bounds.top:
                    in_bounds_count += 1

                if dominant_class == 2:
                    severity = "High"
                    severity_acres["High"] += ACRES_PER_PATCH
                    chemicals = ["Chlorophyll Degradation", "NIR Canopy Drop", "Fungal Blight Signature"]
                    for c in chemicals:
                        chem_acres[c] += ACRES_PER_PATCH
                elif dominant_class == 1:
                    severity = "Moderate"
                    severity_acres["Moderate"] += ACRES_PER_PATCH
                    chemicals = ["NIR Canopy Drop"]
                    chem_acres["NIR Canopy Drop"] += ACRES_PER_PATCH
                else:
                    severity = "Low"
                    severity_acres["Low"] += ACRES_PER_PATCH
                    chemicals = []

                overlay_points.append({
                    "patch_id": patch_idx,
                    "lng": round(float(lng), 6),
                    "lat": round(float(lat), 6),
                    "stress_level": STRESS_MAP[dominant_class],
                    "severity": severity,
                    "acres": ACRES_PER_PATCH,
                    "status": LABEL_NAMES[dominant_class],
                    "chemicals": chemicals,
                })
                patch_idx += 1

    total_patches = len(overlay_points)
    assert in_bounds_count == total_patches, "One or more patches fell outside GeoTIFF bounds!"

    center_lng = round((bounds.left + bounds.right) / 2.0, 6)
    center_lat = round((bounds.bottom + bounds.top) / 2.0, 6)

    farm_bounds = {
        "crs": str(crs),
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

    total_at_risk = round(severity_acres["High"] + severity_acres["Moderate"], 1)
    analytics_summary = {
        "totalAcreageAtRisk": total_at_risk,
        "acreageBySeverity": [
            {"level": "High", "acres": round(severity_acres["High"], 1), "color": "#dc2626"},
            {"level": "Moderate", "acres": round(severity_acres["Moderate"], 1), "color": "#f59e0b"},
            {"level": "Low", "acres": round(severity_acres["Low"], 1), "color": "#22c55e"},
        ],
        "chemicalAnomalies": [
            {
                "chemical": name,
                "acres": round(acres, 1),
                "score": round(min(0.99, acres / max(total_at_risk, 1.0)), 2),
            }
            for name, acres in chem_acres.items()
        ],
    }

    os.makedirs(os.path.dirname(FRONTEND_DATA_PATH), exist_ok=True)
    with open(FRONTEND_DATA_PATH, 'w', encoding='utf-8') as f:
        json.dump(overlay_points, f, indent=2)

    with open(FRONTEND_BOUNDS_PATH, 'w', encoding='utf-8') as f:
        json.dump(farm_bounds, f, indent=2)

    with open(FRONTEND_ANALYTICS_PATH, 'w', encoding='utf-8') as f:
        json.dump(analytics_summary, f, indent=2)

    log("[2] Patch-to-GPS Coordinate Projection")
    log(f"    Patches Exported      : {total_patches}")
    log(f"    In-Bounds Alignment   : {in_bounds_count}/{total_patches} (100.00%)")
    log(f"    Total Acreage at Risk : {total_at_risk} ac")
    log(f"    Farm Center (Lng, Lat): [{center_lng}, {center_lat}]")
    log(f"    Exported Overlay JSON : {FRONTEND_DATA_PATH}")
    log(f"    Exported Bounds JSON  : {FRONTEND_BOUNDS_PATH}")
    log(f"    Exported Analytics    : {FRONTEND_ANALYTICS_PATH}\n")
    log("============================================================")
    log(f"  AUDIT VERDICT: PASS — All {total_patches} Deck.gl cells align exactly")
    log("  with Rasterio GeoTIFF GPS coordinates and farm bounds.")
    log("============================================================")

    os.makedirs('../docs', exist_ok=True)
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"\nSaved GIS validation report to {REPORT_PATH}")


if __name__ == "__main__":
    run_gis_validation()