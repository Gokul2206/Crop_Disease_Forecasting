import time
from pathlib import Path
import numpy as np
import rasterio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import TerraSpectraHybrid3DCNNViT

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
DOCS_DIR = BASE_DIR.parent / "docs"
TIFF_PATH = DATA_DIR / "reduced_hyperspectral.tif"


class Plain3DCNNBaseline(nn.Module):
    """Ablation baseline: identical 3D-CNN stem without the Vision Transformer."""

    def __init__(self, num_classes=3):
        super().__init__()
        self.cnn3d = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(16),
            nn.GELU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),

            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(32),
            nn.GELU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d((1, 1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        return self.head(self.cnn3d(x))


def load_aligned_patches(patch_size=32):
    with rasterio.open(TIFF_PATH) as src:
        cube = src.read().astype(np.float32)  # (30, 256, 256)

    label_candidates = [DATA_DIR / "mock_labels.npy", BASE_DIR / "mock_labels.npy"]
    label_path = next((p for p in label_candidates if p.exists()), None)
    if label_path is None:
        raise FileNotFoundError("Could not locate mock_labels.npy in data/ or backend/.")
    label_mask = np.load(label_path)

    _, h, w = cube.shape
    patches, labels = [], []
    for i in range(0, h - patch_size + 1, patch_size):
        for j in range(0, w - patch_size + 1, patch_size):
            patches.append(cube[:, i:i + patch_size, j:j + patch_size])
            patch_lbl = label_mask[i:i + patch_size, j:j + patch_size]
            vals, counts = np.unique(patch_lbl, return_counts=True)
            labels.append(int(vals[np.argmax(counts)]))

    x_tensor = torch.from_numpy(np.stack(patches, axis=0))
    y_tensor = torch.tensor(labels, dtype=torch.long)
    return x_tensor, y_tensor


def evaluate(model, loader, device, noise_std=0.0, drop_bands=0):
    model.eval()
    correct, total = 0, 0
    gen = torch.Generator().manual_seed(99)

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.clone()
            if noise_std > 0:
                xb = xb + torch.randn(xb.shape, generator=gen) * noise_std
            if drop_bands > 0:
                drop_idx = torch.randperm(xb.shape[1], generator=gen)[:drop_bands]
                xb[:, drop_idx, :, :] = 0.0

            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

    return (correct / max(total, 1)) * 100.0


def train_and_benchmark(model_cls, name, train_loader, val_loader, device, epochs=10):
    torch.manual_seed(42)
    model = model_cls(num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    train_sec = time.perf_counter() - t0

    clean_acc = evaluate(model, val_loader, device)
    noisy_acc = evaluate(model, val_loader, device, noise_std=0.35, drop_bands=6)

    # Measure forward latency on full validation tensor
    sample_x = next(iter(val_loader))[0].to(device)
    model.eval()
    with torch.no_grad():
        t1 = time.perf_counter()
        _ = model(sample_x)
        latency_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "name": name,
        "model": model,
        "params": sum(p.numel() for p in model.parameters()),
        "train_sec": train_sec,
        "clean_acc": clean_acc,
        "noisy_acc": noisy_acc,
        "latency_ms": latency_ms,
    }


def save_attention_heatmap(vit_model, x_all, y_all, device, out_path):
    vit_model.eval()
    severe_idx = (y_all == 2).nonzero(as_tuple=True)[0]
    target_x = x_all[severe_idx[:8] if len(severe_idx) > 0 else slice(0, 8)].to(device)

    with torch.no_grad():
        _, attn = vit_model(target_x, return_attention=True)  # (B, 16, 16)

    mean_attn = attn.mean(dim=0).cpu().numpy()  # (16, 16)
    spectral_matrix = mean_attn[1:, 1:]         # (15, 15) token-to-token correlation
    cls_importance = mean_attn[0, 1:]           # (15,) [CLS] attention per spectral token
    tokens = [f"S{i + 1}" for i in range(spectral_matrix.shape[0])]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="#0b0f17")

    # Left panel: 15x15 Cross-Spectrum Self-Attention Matrix
    im = axes[0].imshow(spectral_matrix, cmap="magma", aspect="auto")
    axes[0].set_facecolor("#121824")
    axes[0].set_title("ViT Cross-Spectrum Attention Matrix (Severe Blight)", fontsize=11, pad=10)
    axes[0].set_xlabel("Key Spectral Token Group (PCA Bands)")
    axes[0].set_ylabel("Query Spectral Token Group (PCA Bands)")
    axes[0].set_xticks(range(len(tokens)))
    axes[0].set_xticklabels(tokens, fontsize=8)
    axes[0].set_yticks(range(len(tokens)))
    axes[0].set_yticklabels(tokens, fontsize=8)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("Attention Weight", fontsize=9)

    # Right panel: [CLS] Token Importance across Spectral Tokens
    axes[1].set_facecolor("#121824")
    bars = axes[1].bar(tokens, cls_importance, color="#22d3ee", alpha=0.88, edgecolor="#0ea5e9")
    top_idx = int(np.argmax(cls_importance))
    bars[top_idx].set_color("#ef4444")
    axes[1].set_title("[CLS] Classification Attention by Spectral Token", fontsize=11, pad=10)
    axes[1].set_xlabel("Spectral Token Group (Red = Peak Diagnostic Weight)")
    axes[1].set_ylabel("Mean Attention Weight")
    axes[1].grid(axis="y", color="#202a3c", linestyle="--", linewidth=0.7)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    top3 = np.argsort(cls_importance)[::-1][:3]
    return [(f"S{i + 1}", float(cls_importance[i])) for i in top3]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_all, y_all = load_aligned_patches(patch_size=32)

    dataset = TensorDataset(x_all, y_all)
    train_len = int(0.8 * len(dataset))
    val_len = len(dataset) - train_len
    train_ds, val_ds = random_split(
        dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    cnn_res = train_and_benchmark(Plain3DCNNBaseline, "Plain 3D-CNN (No ViT)", train_loader, val_loader, device)
    vit_res = train_and_benchmark(TerraSpectraHybrid3DCNNViT, "Hybrid 3D-CNN + ViT", train_loader, val_loader, device)

    heatmap_path = DOCS_DIR / "vit_attention_heatmap.png"
    top_tokens = save_attention_heatmap(vit_res["model"], x_all, y_all, device, heatmap_path)

    lines = [
        "=" * 64,
        "  TERRASPECTRA — WEEK 3 ViT ABLATION & ATTENTION AUDIT",
        "=" * 64,
        f"Device          : {device}",
        f"Dataset Split   : {train_len} train / {val_len} val patches (30x32x32)",
        "",
        f"{'Model Architecture':<24} | {'Params':>8} | {'Clean Acc':>9} | {'Noisy+Drop':>10} | {'Latency':>8}",
        "-" * 64,
        f"{cnn_res['name']:<24} | {cnn_res['params']:>8,} | {cnn_res['clean_acc']:>8.2f}% | {cnn_res['noisy_acc']:>9.2f}% | {cnn_res['latency_ms']:>6.1f}ms",
        f"{vit_res['name']:<24} | {vit_res['params']:>8,} | {vit_res['clean_acc']:>8.2f}% | {vit_res['noisy_acc']:>9.2f}% | {vit_res['latency_ms']:>6.1f}ms",
        "",
        "Top Cross-Spectrum Attention Tokens ([CLS] -> Spectral Groups):",
        *[f"  - {tok}: {weight:.4f}" for tok, weight in top_tokens],
        "",
        f"Saved ViT Attention Heatmap -> {heatmap_path}",
        "=" * 64,
    ]
    report = "\n".join(lines)
    print(report)

    report_path = DOCS_DIR / "vit_ablation_report.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()