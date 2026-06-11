# modeling/audio_adapter.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class AcousticTokenAdapter(nn.Module):
    """
    轻量时序建模模块：对 encodec token embedding (B, L, D) 做结构增强。
    - 多层 TransformerEncoderLayer
    - 可选: 层归一化、dropout、残差
    """
    def __init__(self, d_model: int, nhead: int = 8, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:

        """
        x: (B, L, D)
        key_padding_mask: (B, L)  True 表示 pad（TransformerEncoder 的语义）
        """
        y = self.enc(x, src_key_padding_mask=key_padding_mask)
        y = self.ln(y)
        return y
