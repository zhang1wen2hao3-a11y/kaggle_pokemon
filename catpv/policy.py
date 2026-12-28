"""Autoregressive multi-select action decoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CrossAttention, SelfAttention
from .batch import TokenType
from .config import ModelConfig


class DecoderBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int):
        super().__init__()
        self.ln_self = nn.LayerNorm(d)
        self.self_attn = SelfAttention(d, heads)
        self.ln_cross = nn.LayerNorm(d)
        self.cross_attn = CrossAttention(d, heads)
        self.ln_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d)
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: torch.Tensor,
        cross_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.ln_self(x), self_mask)
        x = x + self.cross_attn(self.ln_cross(x), memory, cross_mask)
        x = x + self.ffn(self.ln_ffn(x))
        return x


class ActionDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d = cfg.d
        self.max_prefix_len = cfg.max_prefix_len
        self.bos = nn.Parameter(torch.randn(cfg.d) * 0.02)
        self.pos_emb = nn.Embedding(cfg.max_prefix_len, cfg.d)
        self.type_emb = nn.Embedding(2, cfg.d)  # 0=BOS, 1=selected
        self.blocks = nn.ModuleList(
            DecoderBlock(cfg.d, cfg.heads, cfg.ffn)
            for _ in range(cfg.dec_layers)
        )
        self.ln_f = nn.LayerNorm(cfg.d)

    def forward(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        prefix_indices: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, length, d = memory.shape
        if prefix_indices is None:
            p = 0
            selected = memory.new_zeros(b, 0, d)
            prefix_mask = memory.new_zeros(b, 0, dtype=torch.bool)
        else:
            p = prefix_indices.shape[1]
            if p + 1 > self.max_prefix_len:
                raise ValueError(
                    f"prefix length {p} exceeds max_prefix_len "
                    f"{self.max_prefix_len}"
                )
            if prefix_mask is None:
                prefix_mask = torch.ones_like(
                    prefix_indices, dtype=torch.bool
                )
            indices = prefix_indices.clamp(0, length - 1)
            selected = memory.gather(
                1, indices.unsqueeze(-1).expand(-1, -1, d)
            )
            selected = selected * prefix_mask.unsqueeze(-1)

        x = torch.cat([self.bos.expand(b, 1, d), selected], dim=1)
        valid = torch.cat(
            [
                torch.ones(b, 1, dtype=torch.bool, device=memory.device),
                prefix_mask,
            ],
            dim=1,
        )
        positions = torch.arange(p + 1, device=memory.device)
        x = x + self.pos_emb(positions).unsqueeze(0)
        token_types = torch.zeros(
            p + 1, dtype=torch.long, device=memory.device
        )
        token_types[1:] = 1
        x = x + self.type_emb(token_types).unsqueeze(0)

        causal = torch.ones(
            p + 1, p + 1, dtype=torch.bool, device=memory.device
        ).tril()
        self_mask = (
            causal.unsqueeze(0) & valid[:, None, :]
        ).unsqueeze(1)
        cross_mask = memory_mask[:, None, None, :]

        for block in self.blocks:
            x = block(x, memory, self_mask, cross_mask)
        return self.ln_f(x)


class PointerScorer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.scale = d**-0.5

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        logits = (
            self.q(query) @ self.k(keys).transpose(-1, -2)
        ) * self.scale
        return logits.masked_fill(
            ~key_mask[:, None, :], torch.tensor(-1e9, device=logits.device)
        )


class ActionPolicy(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.decoder = ActionDecoder(cfg)
        self.scorer = PointerScorer(cfg.d)

    def forward(
        self,
        memory: torch.Tensor,
        option_mask: torch.Tensor,
        prefix_indices: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
        *,
        token_type: torch.Tensor | None = None,
        min_count: torch.Tensor | None = None,
        max_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = self.decoder(
            memory, option_mask, prefix_indices, prefix_mask
        )
        logits = self.scorer(query, memory, option_mask)
        if token_type is None or (min_count is None and max_count is None):
            return logits
        # Decoder position q predicts the next pick after q picks have been
        # made, so the host contract is enforced per position (not per row).
        b, steps, length = logits.shape
        is_stop = (token_type == int(TokenType.STOP))[:, None, :]
        q = torch.arange(steps, device=logits.device).view(1, steps, 1)
        allowed = option_mask[:, None, :].expand(b, steps, length).clone()
        if min_count is not None:
            allowed = allowed & (~is_stop | (q >= min_count[:, None, None]))
        if max_count is not None:
            allowed = allowed & (is_stop | (q < max_count[:, None, None]))
        return logits.masked_fill(
            ~allowed, torch.tensor(-1e9, device=logits.device)
        )

    @torch.no_grad()
    def greedy_decode(
        self,
        memory: torch.Tensor,
        option_mask: torch.Tensor,
        token_type: torch.Tensor,
        *,
        max_steps: int | None = None,
        min_count: torch.Tensor | None = None,
        max_count: torch.Tensor | None = None,
    ) -> list[list[int]]:
        """Greedy no-repeat decode for a batch; returns picked positions."""
        b, length, _ = memory.shape
        outputs: list[list[int]] = []
        for batch_index in range(b):
            legal = option_mask[batch_index].clone()
            max_steps_row = (
                int(legal.sum().item()) if max_steps is None else max_steps
            )
            prefix: list[int] = []
            picks: list[int] = []
            for _ in range(max_steps_row):
                if not bool(legal.any()):
                    break
                if prefix:
                    indices = torch.tensor(
                        [prefix],
                        dtype=torch.long,
                        device=memory.device,
                    )
                    prefix_mask = torch.ones_like(
                        indices, dtype=torch.bool
                    )
                else:
                    indices = None
                    prefix_mask = None
                logits = self.forward(
                    memory[batch_index : batch_index + 1],
                    legal.unsqueeze(0),
                    indices,
                    prefix_mask,
                    token_type=token_type[batch_index : batch_index + 1],
                    min_count=(
                        None
                        if min_count is None
                        else min_count[batch_index : batch_index + 1]
                    ),
                    max_count=(
                        None
                        if max_count is None
                        else max_count[batch_index : batch_index + 1]
                    ),
                )[0, -1]
                pick = int(logits.argmax().item())
                picks.append(pick)
                if int(token_type[batch_index, pick]) == int(TokenType.STOP):
                    break
                prefix.append(pick)
                legal[pick] = False
            outputs.append(picks)
        return outputs
