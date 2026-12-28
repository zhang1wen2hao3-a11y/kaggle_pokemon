"""Joint encoder: global self-attention plus typed relation message passing."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import SelfAttention
from .config import ModelConfig


class RelationMixer(nn.Module):
    def __init__(self, d: int, num_relation_types: int):
        super().__init__()
        self.msg = nn.Linear(d, d)
        self.edge_emb = nn.Embedding(num_relation_types, d)
        self.out = nn.Linear(2 * d, d)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_type: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        if edge_src.numel() == 0 or not bool(edge_mask.any()):
            return x

        b, length, d = x.shape
        edge_type = edge_type.clamp(0, self.edge_emb.num_embeddings - 1)
        msg = self.msg(
            x.gather(1, edge_src.unsqueeze(-1).expand(-1, -1, d))
        ) + self.edge_emb(edge_type)
        msg = msg * edge_mask.unsqueeze(-1)

        aggregated = []
        for batch_index in range(b):
            valid = edge_mask[batch_index]
            if not bool(valid.any()):
                aggregated.append(x.new_zeros(length, d))
                continue
            dst = edge_dst[batch_index][valid]
            batch_msg = msg[batch_index][valid]
            summed = x.new_zeros(length, d).index_add(0, dst, batch_msg)
            counts = x.new_zeros(length).index_add(
                0,
                dst,
                torch.ones(
                    dst.shape[0], device=x.device, dtype=x.dtype
                ),
            )
            aggregated.append(summed / counts.clamp_min(1).unsqueeze(-1))

        agg = torch.stack(aggregated, dim=0)
        mixed = self.out(torch.cat([x, agg], dim=-1))
        return x + torch.sigmoid(self.gate) * mixed


class JointBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, num_relation_types: int):
        super().__init__()
        self.ln_attn = nn.LayerNorm(d)
        self.attn = SelfAttention(d, heads)
        self.ln_rel = nn.LayerNorm(d)
        self.rel = RelationMixer(d, num_relation_types)
        self.ln_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d)
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_type: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = mask[:, None, None, :]
        x = x + self.attn(self.ln_attn(x), attn_mask)
        x = x + self.rel(
            self.ln_rel(x), edge_src, edge_dst, edge_type, edge_mask
        )
        x = x + self.ffn(self.ln_ffn(x))
        return x


class JointEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.blocks = nn.ModuleList(
            JointBlock(cfg.d, cfg.heads, cfg.ffn, cfg.num_relation_types)
            for _ in range(cfg.enc_layers)
        )
        self.ln_f = nn.LayerNorm(cfg.d)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_type: torch.Tensor,
        edge_mask: torch.Tensor,
        *,
        start: int = 0,
        end: int | None = None,
        final_norm: bool = False,
    ) -> torch.Tensor:
        end = len(self.blocks) if end is None else end
        for block in self.blocks[start:end]:
            x = block(
                x, mask, edge_src, edge_dst, edge_type, edge_mask
            )
        return self.ln_f(x) if final_norm else x
