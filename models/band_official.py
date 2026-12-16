"""Adapter for the pinned LLNL/BAnD model."""
from pathlib import Path
import sys

import torch
from torch import nn

UPSTREAM_COMMIT = "bd9f19e767345cc5e6ed6a323d84e395d115e27c"
_vendor = Path(__file__).resolve().parents[1] / "third_party" / "llnl_band"
if str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))

from band.models.models import S3ConvXTransFC
from band.models.TransformerFM import BertConfig


def official_config(layers=1):
    """Official scratch/finetune config."""
    if layers not in (1, 2):
        raise ValueError("Official scratch has one layer; official finetune has two")
    return BertConfig(
        vocab_size_or_config_json_file=-1, hidden_size=512,
        num_hidden_layers=layers, num_attention_heads=8,
        intermediate_size=512, hidden_act="relu",
        hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2,
        max_position_embeddings=128, type_vocab_size=None,
        initializer_range=0.02, layer_norm_eps=1e-12,
    )


def initialize_like_public_scratch(model):
    """Xavier-init convs and classifier like upstream."""
    for component in (model.convs, model.classifier):
        for parameter in component.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)


class BAnD(nn.Module):
    def __init__(self, in_channels=1, num_classes=7, base_channels=64,
                 transformer_layers=1, num_heads=8, feedforward_dim=512,
                 dropout=0.2, frame_chunk_size=0, max_sequence_length=40):
        super().__init__()
        if (in_channels, base_channels, num_heads, feedforward_dim, dropout) != (1, 64, 8, 512, 0.2):
            raise ValueError("Use the official 1-channel/64-base/8-head/512-FFN/dropout0.2 configuration")
        if frame_chunk_size != 0:
            raise ValueError("Official BatchNorm encodes the full B*T frame batch; chunking is disabled")
        if not 1 <= max_sequence_length <= 127:
            raise ValueError("Upstream has 128 learned positions, including the CLS token")
        self.max_sequence_length = max_sequence_length
        self.embedding_dim = 512
        self.official = S3ConvXTransFC(1, num_classes, official_config(transformer_layers), 512)
        initialize_like_public_scratch(self.official)

    def forward(self, fmri):
        if fmri.ndim != 6 or fmri.shape[1] != 1:
            raise ValueError("Expected framework input [B,1,H,W,D,T]")
        if fmri.shape[-1] > self.max_sequence_length:
            raise ValueError("Input exceeds the registered temporal length")
        # Upstream expects [B,T,H,W,D].
        x = fmri[:, 0].permute(0, 4, 1, 2, 3).contiguous()
        return self.official(x)
