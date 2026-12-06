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
WEIGHTS_PATH = BASE_DIR / "terraspectra_weights.pth"


def load_patches(patch_size: int = 32):
    with rasterio.open(TIFF_PATH) as src:
        cube = src.read().astype(np.float32)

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
            lbl = label_mask[i:i + patch_size, j:j + patch_size]
            vals, counts = np.unique(lbl, return_counts=True)
            labels.append(int(vals[np.argmax(counts)]))

    return torch.from_numpy(np.stack(patches, axis=0)), torch.tensor(labels, dtype=torch.long)


def apply_spectral_masking(xb: torch.Tensor, max_drop: int = 6, noise_std: float = 0.15) -> torch.Tensor:
    """
    Randomly masks spectral bands and injects mild sensor noise during training
    so ViT self-attention learns distributed cross-spectrum correlations.
    """
    aug = xb.clone()
    if torch.rand(1).item() < 0.75:
        aug = aug + torch.randn_like(aug) * noise_std
    if torch.rand(1).item() < 0.75:
        b, bands = aug.size(0), aug.size(1)
        for idx in range(b):
            n_drop = int(torch.randint(2, max_drop + 1, (1,)).item())
            drop_bands = torch.randperm(bands, device=aug.device)[:n_drop]
            aug[idx, drop_bands, :, :] = 0.0
    return aug


def train_model(epochs: int = 35, batch_size: int = 16, lr: float = 1.5e-3):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_all, y_all = load_patches(patch_size=32)

    dataset = TensorDataset(x_all, y_all)
    train_len = int(0.8 * len(dataset))
    val_len = len(dataset) - train_len
    train_ds, val_ds = random_split(
        dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TerraSpectraHybrid3DCNNViT(num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    train_losses, val_losses, val_accs = [], [], []

    for _ in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = apply_spectral_masking(xb)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
        scheduler.step()
        train_losses.append(running_loss / train_len)

        model.eval()
        v_loss, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                v_loss += criterion(logits, yb).item() * xb.size(0)
                correct += (logits.argmax(dim=1) == yb).sum().item()

        val_losses.append(v_loss / val_len)
        val_accs.append((correct / val_len) * 100.0)

    torch.save(model.state_dict(), WEIGHTS_PATH)
    print(
        f"Training complete ({device}) | Final Val Acc: {val_accs[-1]:.2f}% | "
        f"Val Loss: {val_losses[-1]:.4f} | Saved -> {WEIGHTS_PATH}"
    )

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), facecolor="#0b0f17")
    ax1.set_facecolor("#121824")
    ax1.plot(train_losses, label="Train Loss (Spectral Masking)", color="#22d3ee")
    ax1.plot(val_losses, label="Val Loss", color="#f5b72f")
    ax1.set_title("3D-CNN + ViT Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend(fontsize=8)
    ax1.grid(color="#202a3c", linestyle="--", linewidth=0.6)

    ax2.set_facecolor("#121824")
    ax2.plot(val_accs, label="Val Accuracy (%)", color="#22c55e")
    ax2.set_title("Validation Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 105)
    ax2.legend(fontsize=8)
    ax2.grid(color="#202a3c", linestyle="--", linewidth=0.6)

    plt.tight_layout()
    plt.savefig(DOCS_DIR / "training_metrics.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    train_model()