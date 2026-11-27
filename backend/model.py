import torch
import torch.nn as nn


class TerraSpectraHybrid3DCNNViT(nn.Module):
    """
    Hybrid 3D-CNN + Vision Transformer (ViT) for hyperspectral crop disease forecasting.
    - Stage 1 (3D-CNN): Captures local spatial-spectral canopy patterns.
    - Stage 2 (ViT Encoder): Uses multi-head self-attention across deep spectral tokens.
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

        # Stage 3: Vision Transformer (ViT) Encoder for Global Spectral Attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.vit_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_transformer_layers,
        )

        # Stage 4: Classification Head
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # Accept (B, Bands, H, W) from HyperspectralDataset or (B, 1, Bands, H, W)
        if x.dim() == 4:
            x = x.unsqueeze(1)

        # 3D-CNN spatial-spectral extraction -> (B, 32, 15, 2, 2)
        x = self.cnn3d(x)
        x = self.spectral_pool(x)

        # Reorder into spectral sequence -> (B, 15, 128) -> (B, 15, 64)
        b = x.size(0)
        x = x.permute(0, 2, 1, 3, 4).contiguous().flatten(2)
        x = self.token_proj(x)

        # Prepend [CLS] token and add positional embeddings -> (B, 16, 64)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.embed_dropout(x + self.pos_embedding)

        # Global self-attention across spectral tokens -> (B, 16, 64)
        x = self.vit_encoder(x)

        # Classify from the [CLS] summary representation -> (B, num_classes)
        cls_out = self.norm(x[:, 0])
        return self.classifier(cls_out)


# Backward-compatible alias so train.py and extraction_audit.py work seamlessly
Hyperspectral3DCNN = TerraSpectraHybrid3DCNNViT


if __name__ == "__main__":
    print("🧠 TerraSpectra: Testing Hybrid 3D-CNN + ViT Architecture...")
    model = TerraSpectraHybrid3DCNNViT(num_classes=3)
    dummy_batch = torch.randn(16, 30, 32, 32)
    output = model(dummy_batch)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Input Shape : {dummy_batch.shape}")
    print(f"Output Shape: {output.shape}")
    print(f"Total Params: {total_params:,}")