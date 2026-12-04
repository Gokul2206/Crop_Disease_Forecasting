import torch
import torch.nn as nn


class SpectralTransformerBlock(nn.Module):
    """Pre-Norm Vision Transformer block that optionally returns attention maps."""

    def __init__(self, embed_dim=64, num_heads=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, need_weights=False):
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(
            normed,
            normed,
            normed,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class TerraSpectraHybrid3DCNNViT(nn.Module):
    """
    Hybrid 3D-CNN + Vision Transformer (ViT) for hyperspectral crop disease forecasting.
    - Stage 1 (3D-CNN): Captures local spatial-spectral canopy features.
    - Stage 2 (ViT Encoder): Models global cross-spectrum correlations via self-attention.
    """

    def __init__(
        self,
        num_classes=3,
        num_spectral_tokens=15,
        embed_dim=64,
        num_heads=4,
        num_transformer_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        # Stage 1: 3D-CNN Spatial-Spectral Feature Extractor
        self.cnn3d = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(16),
            nn.GELU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),  # (B, 16, 30, 16, 16)

            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(32),
            nn.GELU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),  # (B, 32, 15, 8, 8)
        )

        # Preserve spectral sequence length while pooling spatial map to 2x2 quadrants
        self.spectral_pool = nn.AdaptiveAvgPool3d((num_spectral_tokens, 2, 2))

        # Stage 2: Spectral Token Embedding + [CLS] Token + Positional Encoding
        token_raw_dim = 32 * 2 * 2  # 128 features per spectral token
        self.token_proj = nn.Linear(token_raw_dim, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_spectral_tokens + 1, embed_dim) * 0.02
        )
        self.embed_dropout = nn.Dropout(dropout)

        # Stage 3: Vision Transformer (ViT) Encoder with Extractable Attention
        self.transformer_blocks = nn.ModuleList([
            SpectralTransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            for _ in range(num_transformer_layers)
        ])

        # Stage 4: Classification Head
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x, return_attention=False):
        if x.dim() == 4:
            x = x.unsqueeze(1)

        # 3D-CNN extraction -> (B, 32, 15, 2, 2)
        x = self.cnn3d(x)
        x = self.spectral_pool(x)

        # Spectral sequence tokens -> (B, 15, 128) -> (B, 15, 64)
        b = x.size(0)
        x = x.permute(0, 2, 1, 3, 4).contiguous().flatten(2)
        x = self.token_proj(x)

        # Prepend [CLS] token + positional embeddings -> (B, 16, 64)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.embed_dropout(x + self.pos_embedding)

        # Multi-head self-attention across spectral tokens
        last_attn = None
        for idx, block in enumerate(self.transformer_blocks):
            is_last = idx == len(self.transformer_blocks) - 1
            x, attn = block(x, need_weights=(return_attention and is_last))
            if is_last:
                last_attn = attn

        cls_out = self.norm(x[:, 0])
        logits = self.classifier(cls_out)

        if return_attention:
            return logits, last_attn
        return logits


# Backward-compatible alias for train.py and extraction_audit.py
Hyperspectral3DCNN = TerraSpectraHybrid3DCNNViT


if __name__ == "__main__":
    print("TerraSpectra: Testing Hybrid 3D-CNN + ViT with Extractable Attention...")
    model = TerraSpectraHybrid3DCNNViT(num_classes=3)
    dummy_batch = torch.randn(16, 30, 32, 32)
    logits, attn_map = model(dummy_batch, return_attention=True)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Input Shape    : {dummy_batch.shape}")
    print(f"Logits Shape   : {logits.shape}")
    print(f"Attention Shape: {attn_map.shape}")
    print(f"Total Params   : {total_params:,}")