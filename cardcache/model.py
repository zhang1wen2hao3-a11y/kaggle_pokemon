"""CardProgram Transformer: graph self-attention + typed relation mixing.

The encoder is intentionally small.  It is pre-trained offline on the card
graph using a masked node-feature reconstruction objective; the resulting
node vectors are the static CardVec / SourceVec / EffectVec cache used by the
play-time tokenizer.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from catpv.config import ModelConfig
from catpv.encoder import JointEncoder

from .features import (
    CARD_RELATION_TYPES,
    FEATURE_DIM,
)


class CardProgramTransformer(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int = FEATURE_DIM,
        d_model: int = 64,
        heads: int = 4,
        ffn: int = 128,
        layers: int = 2,
        relation_types: tuple[str, ...] = CARD_RELATION_TYPES,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.d_model = d_model
        cfg = ModelConfig(
            d=d_model,
            heads=heads,
            ffn=ffn,
            enc_layers=layers,
            dec_layers=1,
            pre_belief_layers=1,
            input_dim=feature_dim,
            num_token_types=14,
            num_roles=32,
            relation_types=relation_types,
            prediction_heads=(),
            injection="off",
        )
        self.input_proj = nn.Linear(feature_dim, d_model)
        self.encoder = JointEncoder(cfg)
        self.reconstruct = nn.Linear(d_model, feature_dim)

    def encode(
        self,
        features: torch.Tensor,
        node_mask: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_type: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.input_proj(features)
        return self.encoder(
            h,
            node_mask,
            edge_src,
            edge_dst,
            edge_type,
            edge_mask,
            final_norm=True,
        )

    def forward(
        self,
        features: torch.Tensor,
        node_mask: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_type: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(
            features, node_mask, edge_src, edge_dst, edge_type, edge_mask
        )
        reconstruction = self.reconstruct(h)
        return h, reconstruction
