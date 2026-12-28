"""CAT-PV v0: joint encoder + autoregressive action decoder + belief interface."""

from __future__ import annotations

import torch
import torch.nn as nn

from .batch import TokenBatch, TokenType
from .config import VALID_INJECTIONS, ModelConfig
from .encoder import JointEncoder
from .heads import BeliefAdapter, PredictionHeads, ValueHead
from .policy import ActionPolicy


class TokenEmbedder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.content = nn.Linear(cfg.input_dim, cfg.d)
        self.type_emb = nn.Embedding(cfg.num_token_types, cfg.d)
        self.role_emb = nn.Embedding(cfg.num_roles, cfg.d)
        self.norm = nn.LayerNorm(cfg.d)

    def forward(
        self,
        content: torch.Tensor,
        token_type: torch.Tensor,
        role: torch.Tensor,
    ) -> torch.Tensor:
        token_type = token_type.clamp(0, self.type_emb.num_embeddings - 1)
        role = role.clamp(0, self.role_emb.num_embeddings - 1)
        x = self.content(content) + self.type_emb(token_type) + self.role_emb(role)
        return self.norm(x)


class CatPVModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedder = TokenEmbedder(cfg)
        self.encoder = JointEncoder(cfg)
        self.prediction_heads = PredictionHeads(cfg, ctx_dim=2 * cfg.d)
        self.belief_adapter = BeliefAdapter(
            cfg, self.prediction_heads.summary_dims
        )
        self.action_policy = ActionPolicy(cfg)
        self.value_head = ValueHead(cfg)

    # ------------------------------------------------------------------
    # encoding
    # ------------------------------------------------------------------
    def _root_index(
        self, token_type: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        roots = (token_type == int(TokenType.ROOT)) & mask
        if not bool(roots.any(dim=1).all()):
            raise ValueError("every batch row needs a valid ROOT token")
        return roots.to(torch.long).argmax(dim=1)

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        counts = mask.sum(dim=1, keepdim=True).clamp_min(1)
        return (x * mask.unsqueeze(-1)).sum(dim=1) / counts

    def encode(
        self, batch: TokenBatch, *, injection: str | None = None
    ) -> dict[str, torch.Tensor | dict | None]:
        injection = self.cfg.injection if injection is None else injection
        if injection not in VALID_INJECTIONS:
            raise ValueError(f"invalid injection mode: {injection}")
        if injection != "off" and not self.cfg.prediction_heads:
            raise ValueError("cannot inject belief without prediction heads")

        h = self.token_embedder(batch.content, batch.token_type, batch.role)
        edges = (
            batch.edge_src,
            batch.edge_dst,
            batch.edge_type,
            batch.edge_mask,
        )
        pre_end = self.cfg.pre_belief_layers
        h_pre = self.encoder(
            h,
            batch.mask,
            *edges,
            start=0,
            end=pre_end,
            final_norm=False,
        )

        root_index = self._root_index(batch.token_type, batch.mask)
        root_pre = h_pre.gather(
            1, root_index[:, None, None].expand(-1, 1, self.cfg.d)
        ).squeeze(1)

        root_for_heads = h_pre.gather(
            1, root_index[:, None, None].expand(-1, 1, self.cfg.d)
        ).squeeze(1)
        state_mask = (
            batch.mask
            & ~batch.option_mask
            & (batch.token_type != int(TokenType.ROOT))
        )
        pooled_state = self._masked_mean(h_pre, state_mask)
        head_ctx = torch.cat([root_for_heads, pooled_state], dim=-1)

        preds: dict[str, torch.Tensor] = {}
        preds_belief: dict[str, torch.Tensor] | None = None
        summaries: dict[str, torch.Tensor] = {}
        if self.cfg.prediction_heads:
            if injection == "off":
                aux_ctx = head_ctx.detach() if self.cfg.aux_detach else head_ctx
                preds = self.prediction_heads.predict(aux_ctx)
                summaries = self.prediction_heads.summarize(preds)
            else:
                # aux_detach only cuts the *aux loss* path.  The belief path
                # itself follows `injection`: joint stays end-to-end, while
                # stopgrad cuts it at the adapter input below.
                if self.cfg.aux_detach:
                    preds = self.prediction_heads.predict(head_ctx.detach())
                    preds_belief = self.prediction_heads.predict(head_ctx)
                else:
                    preds_belief = self.prediction_heads.predict(head_ctx)
                    preds = preds_belief
                summaries = self.prediction_heads.summarize(preds_belief)

        belief_tokens: torch.Tensor | None = None
        token_type = batch.token_type
        option_mask = batch.option_mask
        mask = batch.mask
        if injection != "off":
            if injection == "stopgrad":
                summaries = {k: v.detach() for k, v in summaries.items()}
            belief_tokens = self.belief_adapter(summaries)
            k = belief_tokens.shape[1]
            h = torch.cat([h_pre, belief_tokens], dim=1)
            mask = torch.cat(
                [
                    batch.mask,
                    torch.ones(
                        batch.mask.shape[0],
                        k,
                        dtype=torch.bool,
                        device=batch.mask.device,
                    ),
                ],
                dim=1,
            )
            token_type = torch.cat(
                [
                    batch.token_type,
                    torch.full(
                        (batch.token_type.shape[0], k),
                        int(TokenType.BELIEF),
                        dtype=torch.long,
                        device=batch.token_type.device,
                    ),
                ],
                dim=1,
            )
            option_mask = torch.cat(
                [
                    batch.option_mask,
                    torch.zeros(
                        batch.option_mask.shape[0],
                        k,
                        dtype=torch.bool,
                        device=batch.option_mask.device,
                    ),
                ],
                dim=1,
            )
        else:
            h = h_pre

        h_out = self.encoder(
            h,
            mask,
            *edges,
            start=pre_end,
            end=len(self.encoder.blocks),
            final_norm=True,
        )
        return {
            "memory": h_out,
            "token_mask": mask,
            "option_mask": option_mask,
            "token_type": token_type,
            "root_index": root_index,
            "root_pre": root_pre,
            "h_pre": h_pre,
            "preds": preds,
            "preds_belief": preds_belief,
            "summaries": summaries,
            "belief_tokens": belief_tokens,
            "injection": injection,
        }

    # ------------------------------------------------------------------
    # heads
    # ------------------------------------------------------------------
    def forward(
        self,
        batch: TokenBatch,
        *,
        injection: str | None = None,
        prefix_indices: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
        min_count: torch.Tensor | None = None,
        max_count: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | dict | None]:
        encoded = self.encode(batch, injection=injection)
        if min_count is None:
            min_count = batch.min_count
        if max_count is None:
            max_count = batch.max_count
        memory = encoded["memory"]
        root_index = encoded["root_index"]
        root_h = memory.gather(
            1, root_index[:, None, None].expand(-1, 1, self.cfg.d)
        ).squeeze(1)
        value = self.value_head(root_h)
        logits = self.action_policy(
            memory,
            encoded["option_mask"],
            prefix_indices,
            prefix_mask,
            token_type=encoded["token_type"],
            min_count=min_count,
            max_count=max_count,
        )
        encoded["logits"] = logits
        encoded["value"] = value
        return encoded

    @torch.no_grad()
    def greedy_decode(
        self,
        batch: TokenBatch,
        *,
        injection: str | None = None,
        max_steps: int | None = None,
        min_count: torch.Tensor | None = None,
        max_count: torch.Tensor | None = None,
    ) -> list[list[int]]:
        encoded = self.encode(batch, injection=injection)
        if min_count is None:
            min_count = batch.min_count
        if max_count is None:
            max_count = batch.max_count
        return self.action_policy.greedy_decode(
            encoded["memory"],
            encoded["option_mask"],
            encoded["token_type"],
            max_steps=max_steps,
            min_count=min_count,
            max_count=max_count,
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
