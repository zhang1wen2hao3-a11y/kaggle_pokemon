"""Value head, hidden-state prediction heads, and the belief token interface."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import COUNT_HEADS, ModelConfig


class ValueHead(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d, cfg.value_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.value_hidden_dim, 1),
        )

    def forward(self, root_h: torch.Tensor) -> torch.Tensor:
        return self.net(root_h).squeeze(-1)


class PredictionHeads(nn.Module):
    """Per-card count heads plus next-action / threat heads.

    Count heads return non-negative raw counts (softplus).  The normalized
    distribution is only formed for the belief summary; this keeps the loss
    and the belief interface separate.
    """

    def __init__(self, cfg: ModelConfig, ctx_dim: int):
        super().__init__()
        self.enabled = tuple(cfg.prediction_heads)
        self.enabled_set = set(self.enabled)
        self.cfg = cfg
        hidden = cfg.prediction_hidden_dim

        self.ctx = nn.Sequential(
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
        )

        self.count_heads = nn.ModuleDict(
            {
                name: nn.Linear(hidden, cfg.vocab_size)
                for name in COUNT_HEADS
                if name in self.enabled_set
            }
        )
        self.next_head = (
            nn.Linear(hidden, cfg.num_option_types)
            if "opp_next_action_type" in self.enabled_set
            else None
        )
        self.threat_head = (
            nn.Linear(hidden, 1) if "threat" in self.enabled_set else None
        )

        self.card_embed = nn.Embedding(cfg.vocab_size, cfg.card_embed_dim)
        self.action_type_embed = nn.Embedding(
            cfg.num_option_types, cfg.action_type_embed_dim
        )

    @property
    def summary_dims(self) -> dict[str, int]:
        dims: dict[str, int] = {}
        for name in COUNT_HEADS:
            if name in self.enabled_set:
                dims[name] = self.cfg.card_embed_dim + 3
        if "opp_next_action_type" in self.enabled_set:
            dims["opp_next_action_type"] = self.cfg.action_type_embed_dim + 1
        if "threat" in self.enabled_set:
            dims["threat"] = 2
        return dims

    def predict(self, ctx: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.ctx(ctx)
        preds: dict[str, torch.Tensor] = {}
        for name, head in self.count_heads.items():
            preds[name] = F.softplus(head(hidden))
        if self.next_head is not None:
            preds["opp_next_action_type"] = self.next_head(hidden)
        if self.threat_head is not None:
            preds["threat"] = self.threat_head(hidden).squeeze(-1)
        return preds

    def summarize(self, preds: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        summaries: dict[str, torch.Tensor] = {}
        for name in COUNT_HEADS:
            if name not in self.enabled_set:
                continue
            counts = preds[name]
            total = counts.sum(dim=-1, keepdim=True)
            probs = counts / total.clamp_min(1e-6)
            expected = probs @ self.card_embed.weight
            entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(
                dim=-1, keepdim=True
            )
            max_prob = probs.max(dim=-1, keepdim=True).values
            summaries[name] = torch.cat(
                [expected, entropy, max_prob, torch.log1p(total)], dim=-1
            )

        if "opp_next_action_type" in self.enabled_set:
            logits = preds["opp_next_action_type"]
            probs = F.softmax(logits, dim=-1)
            expected = probs @ self.action_type_embed.weight
            entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(
                dim=-1, keepdim=True
            )
            summaries["opp_next_action_type"] = torch.cat(
                [expected, entropy], dim=-1
            )

        if "threat" in self.enabled_set:
            logit = preds["threat"]
            prob = torch.sigmoid(logit)
            entropy = -(
                prob * torch.log(prob.clamp_min(1e-8))
                + (1.0 - prob) * torch.log((1.0 - prob).clamp_min(1e-8))
            )
            summaries["threat"] = torch.stack([prob, entropy], dim=-1)

        return summaries


class BeliefAdapter(nn.Module):
    """Turn each head's summary into one belief token."""

    def __init__(self, cfg: ModelConfig, summary_dims: dict[str, int]):
        super().__init__()
        self.head_names = tuple(cfg.prediction_heads)
        self.mlps = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(summary_dims[name], cfg.d),
                    nn.GELU(),
                    nn.Linear(cfg.d, cfg.d),
                )
                for name in self.head_names
            }
        )
        self.type_emb = nn.Embedding(len(self.head_names), cfg.d)
        # Start near off; the whole interface can also be disabled outright
        # with injection="off".
        self.gate = nn.Parameter(
            torch.full((len(self.head_names),), float(cfg.belief_gate_init))
        )

    def forward(self, summaries: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = []
        for index, name in enumerate(self.head_names):
            token = self.mlps[name](summaries[name]) + self.type_emb.weight[index]
            tokens.append(token)
        stacked = torch.stack(tokens, dim=1)  # [B, K, d]
        return stacked * self.gate.view(1, -1, 1)
