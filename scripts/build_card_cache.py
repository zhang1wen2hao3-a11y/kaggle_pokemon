#!/usr/bin/env python3
"""Train the small CardProgram transformer and export a frozen card cache.

Outputs (under ``data/card_cache`` by default):
  model.pt          trained CardProgramTransformer state dict
  cache.npz         card/source/effect vectors keyed by engine card/attack id
  metadata.json     feature layout, relation/node/effect vocab, mapping stats
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bcdataset.card_tables import build_scalar_arrays  # noqa: E402
from cardcache.features import (  # noqa: E402
    CARD_RELATION_TYPES,
    EFFECT_TYPE_LIST,
    ENERGY_TYPE_LIST,
    FEATURE_DIM,
    NODE_TYPES,
    RULE_LIST,
    STAGE_LIST,
    collate_graphs,
    graph_features,
    load_card_graphs,
)
from cardcache.model import CardProgramTransformer  # noqa: E402
from cardgen.generator import build_graph  # noqa: E402


def _norm_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _load_cards(cards_dir: Path) -> list[dict]:
    cards = []
    for path in sorted(cards_dir.glob("*.yaml")):
        card = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(card, dict):
            cards.append(card)
    return cards


def _train(
    graphs: list[dict],
    *,
    steps: int,
    batch_size: int,
    mask_prob: float,
    seed: int,
    lr: float,
) -> tuple[CardProgramTransformer, list[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CardProgramTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    losses: list[float] = []
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = np.random.randint(0, len(graphs), size=batch_size)
        batch = collate_graphs([graphs[i] for i in idx])
        features = batch["features"]
        node_mask = batch["node_mask"]
        mask = (torch.rand_like(features) < mask_prob) & node_mask.unsqueeze(-1)
        if not bool(mask.any()):
            mask[0, 0, 0] = True
        corrupted = features.masked_fill(mask, 0.0)
        _, reconstruction = model(
            corrupted,
            node_mask,
            batch["edge_src"],
            batch["edge_dst"],
            batch["edge_type"],
            batch["edge_mask"],
        )
        loss = ((reconstruction - features) ** 2 * mask).sum() / mask.sum()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"step {step}/{steps} loss={float(loss):.5f} "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
    model.eval()
    return model, losses


def _encode_graphs(
    model: CardProgramTransformer, graphs: list[dict], batch_size: int = 64
) -> list[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            batch_graphs = graphs[start : start + batch_size]
            batch = collate_graphs(batch_graphs)
            h = model.encode(
                batch["features"],
                batch["node_mask"],
                batch["edge_src"],
                batch["edge_dst"],
                batch["edge_type"],
                batch["edge_mask"],
            )
            for i, graph in enumerate(batch_graphs):
                n = graph["features"].shape[0]
                outputs.append(h[i, :n].cpu())
    return outputs


def _load_engine(engine_data_dir: Path):
    if str(engine_data_dir) not in sys.path:
        sys.path.insert(0, str(engine_data_dir))
    from cg.api import all_attack, all_card_data  # type: ignore

    return {c.cardId: c for c in all_card_data()}, {
        a.attackId: a for a in all_attack()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards-dir", default=str(ROOT / "cards"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "card_cache"))
    ap.add_argument(
        "--engine-data-dir",
        default="/home/zhang/code/kaggle/the-pokemon-company/port_repo/data",
    )
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--mask-prob", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cards = _load_cards(Path(args.cards_dir))
    print(f"loaded cards: {len(cards)}", flush=True)
    graphs = load_card_graphs(cards)
    model, losses = _train(
        graphs,
        steps=args.steps,
        batch_size=args.batch_size,
        mask_prob=args.mask_prob,
        seed=args.seed,
        lr=args.lr,
    )
    outputs = _encode_graphs(model, graphs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")

    engine_cards, engine_attacks = _load_engine(Path(args.engine_data_dir))

    card_ids: list[int] = []
    card_vecs: list[np.ndarray] = []
    card_effect_vecs: list[np.ndarray] = []
    card_ability_vecs: list[np.ndarray] = []
    card_names: list[str] = []
    attack_ids: list[int] = []
    attack_card_ids: list[int] = []
    attack_names: list[str] = []
    attack_vecs: list[np.ndarray] = []
    ability_card_ids: list[int] = []
    ability_names: list[str] = []
    ability_vecs: list[np.ndarray] = []
    skill_card_ids: list[int] = []
    skill_names: list[str] = []
    skill_vecs: list[np.ndarray] = []
    missing_attacks: list[tuple[int, str]] = []
    mapped_attacks = 0
    total_engine_attacks = 0
    missing_skills: list[tuple[int, str]] = []
    mapped_skills = 0
    total_engine_skills = 0
    card_effect_counts: list[int] = []
    card_skill_vecs: list[np.ndarray] = []

    for graph, h in zip(graphs, outputs):
        ast = graph["ast"]
        card_id = int(ast["id"])
        node_index = {node_id: i for i, node_id in enumerate(graph["node_ids"])}
        card_node = graph["card_node"]
        if card_node is None:
            continue
        h_np = h.numpy().astype(np.float32)
        all_mean = h_np.mean(axis=0)
        card_vec = (h_np[card_node] + all_mean) * 0.5
        card_ids.append(card_id)
        card_names.append(str(ast.get("name") or ""))
        card_vecs.append(card_vec)

        # Top-level card effects: graph edges of type has_effect from CARD.
        card_effect_nodes = []
        for edge in graph["graph"].get("edges") or []:
            if edge.get("src") == graph["node_ids"][card_node] and edge.get("type") == "has_effect":
                idx = node_index.get(edge.get("dst"))
                if idx is not None:
                    card_effect_nodes.append(idx)
        card_effect_counts.append(len(card_effect_nodes))
        if card_effect_nodes:
            card_effect_vec = h_np[card_effect_nodes].mean(axis=0)
        else:
            card_effect_vec = np.zeros_like(card_vec)
        card_effect_vecs.append(card_effect_vec)

        # Ability / card-effect cache.  Engine ``CardData.skills`` contains
        # both named Abilities and card-level effects (e.g. special Energy or
        # Trainer text), so map each skill to an ABILITY node when possible,
        # otherwise to the card-level EFFECT vector.
        ability_nodes = {
            _norm_name(graph["graph"]["nodes"][i].get("fields", {}).get("name")): i
            for i, t in enumerate(graph["node_types"])
            if t == "ABILITY"
        }
        ability_vec_list = []
        skill_vec_list = []
        eng_card = engine_cards.get(card_id)
        if eng_card is not None:
            for skill in getattr(eng_card, "skills", []) or []:
                total_engine_skills += 1
                key = _norm_name(skill.name)
                idx = ability_nodes.get(key)
                if idx is not None:
                    vector = h_np[idx]
                    ability_vec_list.append(vector)
                    ability_card_ids.append(card_id)
                    ability_names.append(skill.name)
                    ability_vecs.append(vector)
                elif card_effect_nodes:
                    vector = card_effect_vec
                else:
                    missing_skills.append((card_id, skill.name))
                    continue
                skill_vec_list.append(vector)
                skill_card_ids.append(card_id)
                skill_names.append(skill.name)
                skill_vecs.append(vector)
                mapped_skills += 1
        if not skill_vec_list:
            skill_vec_list.append(np.zeros_like(card_vec))
        card_ability_vecs.append(
            np.mean(ability_vec_list, axis=0)
            if ability_vec_list
            else np.zeros_like(card_vec)
        )
        card_skill_vecs.append(np.mean(skill_vec_list, axis=0))

        # Attack cache keyed by engine attackId.  The AST attack nodes use
        # names; match them to the engine attack names per card.
        attack_nodes_by_name: dict[str, list[int]] = {}
        for i, t in enumerate(graph["node_types"]):
            if t == "ATTACK":
                name = _norm_name(graph["graph"]["nodes"][i].get("fields", {}).get("name"))
                attack_nodes_by_name.setdefault(name, []).append(i)
        if eng_card is not None:
            used_nodes: set[int] = set()
            for aid in getattr(eng_card, "attacks", []) or []:
                total_engine_attacks += 1
                attack = engine_attacks.get(aid)
                if attack is None:
                    missing_attacks.append((card_id, f"attackId={aid}"))
                    continue
                key = _norm_name(attack.name)
                candidates = attack_nodes_by_name.get(key, [])
                idx = next((i for i in candidates if i not in used_nodes), None)
                if idx is None:
                    missing_attacks.append((card_id, f"{attack.name} (id={aid})"))
                    continue
                used_nodes.add(idx)
                vector = h_np[idx]
                attack_ids.append(int(aid))
                attack_card_ids.append(card_id)
                attack_names.append(attack.name)
                attack_vecs.append(vector)
                mapped_attacks += 1

    npz = {
        "card_ids": np.asarray(card_ids, dtype=np.int64),
        "card_vecs": np.asarray(card_vecs, dtype=np.float32),
        "card_effect_vecs": np.asarray(card_effect_vecs, dtype=np.float32),
        "card_ability_vecs": np.asarray(card_ability_vecs, dtype=np.float32),
        "attack_ids": np.asarray(attack_ids, dtype=np.int64),
        "attack_card_ids": np.asarray(attack_card_ids, dtype=np.int64),
        "attack_vecs": np.asarray(attack_vecs, dtype=np.float32),
        "ability_card_ids": np.asarray(ability_card_ids, dtype=np.int64),
        "ability_vecs": np.asarray(ability_vecs, dtype=np.float32),
        "skill_card_ids": np.asarray(skill_card_ids, dtype=np.int64),
        "skill_vecs": np.asarray(skill_vecs, dtype=np.float32),
        "card_skill_vecs": np.asarray(card_skill_vecs, dtype=np.float32),
    }
    npz.update(
        build_scalar_arrays(
            np.asarray(card_ids, dtype=np.int64),
            np.asarray(attack_ids, dtype=np.int64),
            args.engine_data_dir,
        )
    )
    np.savez_compressed(out_dir / "cache.npz", **npz)
    metadata = {
        "schema": "cat-pv.cardcache.v0",
        "cache_dim": 64,
        "feature_dim": FEATURE_DIM,
        "node_types": list(NODE_TYPES),
        "effect_types": list(EFFECT_TYPE_LIST),
        "stage_types": list(STAGE_LIST),
        "energy_types": list(ENERGY_TYPE_LIST),
        "rules": list(RULE_LIST),
        "relation_types": list(CARD_RELATION_TYPES),
        "card_count": len(card_ids),
        "attack_count": len(attack_ids),
        "ability_count": len(ability_card_ids),
        "mapped_attacks": mapped_attacks,
        "engine_attacks": total_engine_attacks,
        "missing_attacks": missing_attacks[:100],
        "mapped_skills": mapped_skills,
        "engine_skills": total_engine_skills,
        "missing_skills": missing_skills[:100],
        "card_effect_counts": card_effect_counts,
        "card_names": card_names,
        "attack_names": attack_names,
        "ability_names": ability_names,
        "skill_names": skill_names,
        "training_steps": args.steps,
        "training_loss_first": losses[0] if losses else None,
        "training_loss_last": losses[-1] if losses else None,
        "seed": args.seed,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"cards={len(card_ids)} attacks={len(attack_ids)} "
        f"(mapped {mapped_attacks}/{total_engine_attacks}) "
        f"abilities={len(ability_card_ids)} "
        f"(mapped {mapped_skills}/{total_engine_skills}) "
        f"missing_attacks={len(missing_attacks)} "
        f"missing_skills={len(missing_skills)}",
        flush=True,
    )
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
