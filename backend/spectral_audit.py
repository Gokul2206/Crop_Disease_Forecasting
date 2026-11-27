from dataclasses import dataclass
from typing import Dict, Tuple
import torch


@dataclass
class SpectralAuditReport:
    shape: Tuple[int, ...]
    num_channels: int
    height: int
    width: int
    dtype: str
    min_per_channel: list[float]
    max_per_channel: list[float]
    nan_count: int
    inf_count: int


def audit_tensor(x: torch.Tensor, expected_channels: int | None = None) -> SpectralAuditReport:
    """Validate a (B, C, H, W) tensor and report band statistics."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")

    _, channels, height, width = x.shape
    if expected_channels is not None and channels != expected_channels:
        raise ValueError(
            f"Channel count mismatch: expected {expected_channels} spectral bands, got {channels}"
        )

    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid spatial dimensions: H={height}, W={width}")

    nan_count = int(torch.isnan(x).sum().item())
    inf_count = int(torch.isinf(x).sum().item())
    if nan_count > 0 or inf_count > 0:
        raise ValueError(f"Found invalid values in input tensor: NaNs={nan_count}, Infs={inf_count}")

    x_float = x.float()
    min_per_c = [round(float(x_float[:, c].min().item()), 6) for c in range(channels)]
    max_per_c = [round(float(x_float[:, c].max().item()), 6) for c in range(channels)]

    return SpectralAuditReport(
        shape=tuple(x.shape),
        num_channels=channels,
        height=height,
        width=width,
        dtype=str(x.dtype),
        min_per_channel=min_per_c,
        max_per_channel=max_per_c,
        nan_count=nan_count,
        inf_count=inf_count,
    )


def normalize_per_channel(
    x: torch.Tensor,
    mean: list[float],
    std: list[float],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalize each spectral channel independently using (x - mean) / std."""
    expected_c = x.shape[1]
    if len(mean) != expected_c or len(std) != expected_c:
        raise ValueError(
            f"mean/std length ({len(mean)}/{len(std)}) must match channels ({expected_c})"
        )

    mean_t = torch.tensor(mean, dtype=torch.float32, device=x.device).view(1, expected_c, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=x.device).view(1, expected_c, 1, 1).clamp_min(eps)
    return (x.float() - mean_t) / std_t


if __name__ == "__main__":
    # Example smoke test with 2 samples, 6 spectral bands, 128x128 resolution
    sample_batch = torch.rand(2, 6, 128, 128)
    report: Dict[str, object] = audit_tensor(sample_batch, expected_channels=6).__dict__
    print("Audit report:", report)

    normalized = normalize_per_channel(
        sample_batch,
        mean=[0.5] * 6,
        std=[0.25] * 6,
    )
    print("Normalized shape:", tuple(normalized.shape), "dtype:", normalized.dtype)