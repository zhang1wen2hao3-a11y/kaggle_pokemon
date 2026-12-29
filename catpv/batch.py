"""Tensor batch schema for the CAT-PV model.

The model deliberately takes token *content* (the concatenation of cached
card/source/effect vectors and dynamic fields) rather than looking up cards
internally.  That keeps the policy model decoupled from the card cache build.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch


class TokenType(IntEnum):
    ROOT = 0
    ENTITY = 1
    ATTACHMENT = 2
    CONTEXT = 3
    OPTION = 4
    STOP = 5
    BELIEF = 6  # internal, appended between encoder halves
    HISTORY_SUMMARY = 7
    HISTORY_CARD = 8
    HISTORY_GROUP = 9
    HISTORY_EVENT = 10
    MY_UNSEEN = 11
    MY_PRIZE_KNOWN = 12
    OPP_REVEALED = 13


@dataclass
class TokenBatch:
    content: torch.Tensor  # [B, L, input_dim]
    token_type: torch.Tensor  # [B, L] long
    role: torch.Tensor  # [B, L] long
    mask: torch.Tensor  # [B, L] bool
    option_mask: torch.Tensor  # [B, L] bool: legal options + STOP
    edge_src: torch.Tensor  # [B, E] long
    edge_dst: torch.Tensor  # [B, E] long
    edge_type: torch.Tensor  # [B, E] long
    edge_mask: torch.Tensor  # [B, E] bool
    # Optional host-contract constraints for the policy decoder.
    min_count: torch.Tensor | None = None  # [B] long
    max_count: torch.Tensor | None = None  # [B] long
