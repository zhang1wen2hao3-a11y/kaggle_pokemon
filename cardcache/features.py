"""Node feature extraction for the CardProgram transformer.

The graph schema is the output of ``cardgen.generator.build_graph``.  Features
are deterministic, fixed-width vectors so the CardProgram encoder can be
pre-trained offline and the resulting cache can be frozen.

Feature layout (256 dims):
  node type one-hot       7
  effect type one-hot    32
  stage one-hot          10
  energy type one-hot    14
  rule one-hot            6
  numeric fields          20
  hashed text tokens    167
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Mapping

import numpy as np

from cardgen.generator import build_graph
from cardgen.text_parser import EFFECT_TYPES, ENERGY_MAP, STAGE_MAP

NODE_TYPES = ("CARD", "ATTACK", "ABILITY", "COST", "EFFECT", "CONDITION", "TARGET")
NODE_TYPE_DIM = len(NODE_TYPES)

EFFECT_TYPE_LIST = tuple(sorted(EFFECT_TYPES))
EFFECT_TYPE_INDEX = {name: idx for idx, name in enumerate(EFFECT_TYPE_LIST)}
EFFECT_TYPE_DIM = 32  # 0..len-1; rest reserved

STAGE_LIST = tuple(sorted(set(STAGE_MAP.values())))
STAGE_INDEX = {name: idx for idx, name in enumerate(STAGE_LIST)}
STAGE_DIM = 10

ENERGY_TYPE_LIST = (
    "GRASS",
    "FIRE",
    "WATER",
    "LIGHTNING",
    "PSYCHIC",
    "FIGHTING",
    "DARKNESS",
    "METAL",
    "DRAGON",
    "COLORLESS",
    "FAIRY",
    "TEAM_ROCKET",
    "UNKNOWN",
)
ENERGY_INDEX = {name: idx for idx, name in enumerate(ENERGY_TYPE_LIST)}
ENERGY_DIM = 14

RULE_LIST = ("Pokémon ex", "Mega Pokémon ex", "ACE SPEC")
RULE_INDEX = {name: idx for idx, name in enumerate(RULE_LIST)}
RULE_DIM = 6

NUMERIC_DIM = 20
TEXT_DIM = 167
FEATURE_DIM = (
    NODE_TYPE_DIM
    + EFFECT_TYPE_DIM
    + STAGE_DIM
    + ENERGY_DIM
    + RULE_DIM
    + NUMERIC_DIM
    + TEXT_DIM
)
assert FEATURE_DIM == 256, FEATURE_DIM

CARD_RELATION_TYPES = (
    "has_attack",
    "has_ability",
    "cost",
    "has_effect",
    "condition",
    "then",
    "else",
    "target",
    "binds",
    "other",
)
CARD_RELATION_INDEX = {name: idx for idx, name in enumerate(CARD_RELATION_TYPES)}

_NUMERIC_KEYS = (
    "hp",
    "retreat",
    "base_damage",
    "damage_value",
    "draw_count",
    "heal_count",
    "count",
    "value",
    "order",
    "amount",
    "damage_modifier",
)
_NUMERIC_DIVISORS = {
    "hp": 400.0,
    "retreat": 5.0,
    "base_damage": 400.0,
    "damage_value": 20.0,
    "draw_count": 10.0,
    "heal_count": 20.0,
    "count": 10.0,
    "value": 100.0,
    "order": 10.0,
    "amount": 100.0,
    "damage_modifier": 5.0,
}

_TEXT_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _recursive_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        result: list[str] = []
        for key, child in value.items():
            result.append(str(key))
            result.extend(_recursive_strings(child))
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for child in value:
            result.extend(_recursive_strings(child))
        return result
    return [str(value)]


def _numeric_feature(fields: Mapping[str, Any], key: str) -> float:
    value = fields.get(key)
    if value is None:
        return 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) / _NUMERIC_DIVISORS.get(key, 1.0)
    if key == "damage_modifier":
        text = str(value).strip()
        if text:
            return 0.25 if text == "×" else 0.125
    return 0.0


def _energy_index(value: Any) -> int | None:
    if isinstance(value, list):
        values = value
    elif value is None:
        values = []
    else:
        values = [value]
    for item in values:
        name = str(item).strip().upper()
        name = name.replace("{", "").replace("}", "")
        if name in ENERGY_INDEX:
            return ENERGY_INDEX[name]
    return None


def _text_hash(fields: Mapping[str, Any]) -> np.ndarray:
    tokens: list[str] = []
    for text in _recursive_strings(fields):
        tokens.extend(match.group(0).lower() for match in _TEXT_TOKEN_RE.finditer(text))
    vector = np.zeros(TEXT_DIM, dtype=np.float32)
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest, "little") % TEXT_DIM
        vector[bucket] += 1.0
    vector /= math.sqrt(float(len(tokens))) or 1.0
    return vector


def node_features(node: Mapping[str, Any]) -> np.ndarray:
    """Return the fixed-width feature vector for one graph node."""
    vector = np.zeros(FEATURE_DIM, dtype=np.float32)
    node_type = str(node.get("type", "")).upper()
    if node_type in NODE_TYPES:
        vector[NODE_TYPES.index(node_type)] = 1.0

    fields = node.get("fields") or {}
    if not isinstance(fields, Mapping):
        fields = {}

    effect_type = fields.get("effect_type")
    if effect_type is not None:
        idx = EFFECT_TYPE_INDEX.get(str(effect_type))
        if idx is not None and idx < EFFECT_TYPE_DIM:
            vector[NODE_TYPE_DIM + idx] = 1.0

    stage = fields.get("stage")
    if stage is not None:
        idx = STAGE_INDEX.get(str(stage))
        if idx is not None and idx < STAGE_DIM:
            vector[NODE_TYPE_DIM + EFFECT_TYPE_DIM + idx] = 1.0

    energy = _energy_index(fields.get("type"))
    if energy is not None and energy < ENERGY_DIM:
        offset = NODE_TYPE_DIM + EFFECT_TYPE_DIM + STAGE_DIM
        vector[offset + energy] = 1.0

    rule = fields.get("rule_box")
    if rule is not None:
        idx = RULE_INDEX.get(str(rule))
        if idx is not None and idx < RULE_DIM:
            offset = NODE_TYPE_DIM + EFFECT_TYPE_DIM + STAGE_DIM + ENERGY_DIM
            vector[offset + idx] = 1.0

    numeric_offset = (
        NODE_TYPE_DIM + EFFECT_TYPE_DIM + STAGE_DIM + ENERGY_DIM + RULE_DIM
    )
    for idx, key in enumerate(_NUMERIC_KEYS[:NUMERIC_DIM]):
        vector[numeric_offset + idx] = _numeric_feature(fields, key)

    text_offset = numeric_offset + NUMERIC_DIM
    vector[text_offset:] = _text_hash(fields)
    return vector


def graph_features(graph: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a card graph into node features, edge lists, and key metadata."""
    nodes = graph.get("nodes") or []
    node_index = {node["id"]: idx for idx, node in enumerate(nodes)}
    features = np.stack([node_features(node) for node in nodes], axis=0).astype(
        np.float32
    )
    edges: list[tuple[int, int, int]] = []
    for edge in graph.get("edges") or []:
        src = node_index.get(edge.get("src"))
        dst = node_index.get(edge.get("dst"))
        if src is None or dst is None:
            continue
        etype = CARD_RELATION_INDEX.get(str(edge.get("type")), CARD_RELATION_INDEX["other"])
        edges.append((src, dst, etype))
    node_types = [str(node.get("type", "")) for node in nodes]
    node_ids = [str(node.get("id", "")) for node in nodes]
    card_nodes = [i for i, t in enumerate(node_types) if t == "CARD"]
    card_id = None
    if card_nodes:
        card_id = nodes[card_nodes[0]].get("fields", {}).get("id")
    return {
        "features": features,
        "edges": edges,
        "node_types": node_types,
        "node_ids": node_ids,
        "card_id": card_id,
        "card_node": card_nodes[0] if card_nodes else None,
    }


def load_card_graphs(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    graphs = []
    for card in cards:
        graph = build_graph(card)
        item = graph_features(graph)
        item["ast"] = card
        item["graph"] = graph
        graphs.append(item)
    return graphs


def collate_graphs(
    graphs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pad a list of graph feature dicts into a single batch."""
    import torch

    batch_size = len(graphs)
    max_nodes = max(1, max(g["features"].shape[0] for g in graphs))
    max_edges = max(1, max(len(g["edges"]) for g in graphs))
    features = torch.zeros(batch_size, max_nodes, FEATURE_DIM, dtype=torch.float32)
    node_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    edge_src = torch.zeros(batch_size, max_edges, dtype=torch.long)
    edge_dst = torch.zeros(batch_size, max_edges, dtype=torch.long)
    edge_type = torch.zeros(batch_size, max_edges, dtype=torch.long)
    edge_mask = torch.zeros(batch_size, max_edges, dtype=torch.bool)
    for b, graph in enumerate(graphs):
        n = graph["features"].shape[0]
        features[b, :n] = torch.from_numpy(graph["features"])
        node_mask[b, :n] = True
        for e, (src, dst, etype) in enumerate(graph["edges"]):
            edge_src[b, e] = src
            edge_dst[b, e] = dst
            edge_type[b, e] = etype
            edge_mask[b, e] = True
    return {
        "features": features,
        "node_mask": node_mask,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_type": edge_type,
        "edge_mask": edge_mask,
    }
