"""Scalar card/attack tables used by the tokenizer.

The semantic CardCache vectors are produced by the CardProgram Transformer;
the runtime also needs a few deterministic scalars (energy type, weakness,
resistance, retreat cost, attack costs/damage, supporter flag).  They are
exported from the engine card tables into ``data/card_cache/cache.npz`` by
``scripts/build_card_cache.py`` and loaded by :class:`CardCache`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

MAX_TOP_ATTACKS = 4
N_ENERGY_TYPES = 12


def build_scalar_arrays(
    card_ids: np.ndarray,
    attack_ids: np.ndarray,
    engine_data_dir: str | Path,
) -> dict[str, np.ndarray]:
    """Build scalar arrays aligned with the frozen card/attack caches."""
    data_dir = str(engine_data_dir)
    import sys

    if data_dir not in sys.path:
        sys.path.insert(0, data_dir)
    from cg.api import CardType, all_attack, all_card_data  # type: ignore

    engine_cards = {int(c.cardId): c for c in all_card_data()}
    engine_attacks = {int(a.attackId): a for a in all_attack()}

    n_cards = len(card_ids)
    n_attacks = len(attack_ids)
    card_energy_types = np.full(n_cards, -1, dtype=np.int64)
    card_weakness = np.full(n_cards, -1, dtype=np.int64)
    card_resistance = np.full(n_cards, -1, dtype=np.int64)
    card_retreat = np.zeros(n_cards, dtype=np.int64)
    card_is_supporter = np.zeros(n_cards, dtype=np.bool_)
    card_top_attacks = np.zeros((n_cards, MAX_TOP_ATTACKS), dtype=np.int64)

    for i, raw_cid in enumerate(card_ids):
        card = engine_cards.get(int(raw_cid))
        if card is None:
            continue
        card_energy_types[i] = int(card.energyType)
        card_weakness[i] = -1 if card.weakness is None else int(card.weakness)
        card_resistance[i] = -1 if card.resistance is None else int(card.resistance)
        card_retreat[i] = int(card.retreatCost or 0)
        card_is_supporter[i] = card.cardType == CardType.SUPPORTER
        attack_rows = [
            (int(aid), int(engine_attacks[int(aid)].damage or 0))
            for aid in (card.attacks or [])
            if int(aid) in engine_attacks
        ]
        attack_rows.sort(key=lambda item: (-item[1], item[0]))
        for k, (aid, _damage) in enumerate(attack_rows[:MAX_TOP_ATTACKS]):
            card_top_attacks[i, k] = aid

    attack_costs = np.zeros((n_attacks, N_ENERGY_TYPES), dtype=np.int32)
    attack_damage = np.zeros((n_attacks,), dtype=np.float32)
    for i, raw_aid in enumerate(attack_ids):
        attack = engine_attacks.get(int(raw_aid))
        if attack is None:
            continue
        attack_damage[i] = float(attack.damage or 0)
        for energy in attack.energies or []:
            e = int(energy)
            if 0 <= e < N_ENERGY_TYPES:
                attack_costs[i, e] += 1

    return {
        "card_energy_types": card_energy_types,
        "card_weakness": card_weakness,
        "card_resistance": card_resistance,
        "card_retreat": card_retreat,
        "card_is_supporter": card_is_supporter,
        "card_top_attack_ids": card_top_attacks,
        "attack_costs": attack_costs,
        "attack_damage": attack_damage,
    }


def enrich_cache(path: str | Path, engine_data_dir: str | Path) -> None:
    """Add scalar arrays to an existing cache.npz, preserving vectors."""
    path = Path(path)
    with np.load(path) as data:
        payload: dict[str, Any] = {k: data[k] for k in data.files}
    scalars = build_scalar_arrays(
        payload["card_ids"],
        payload["attack_ids"],
        engine_data_dir,
    )
    payload.update(scalars)
    np.savez_compressed(path, **payload)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache",
        default=str(Path(__file__).resolve().parents[1] / "data" / "card_cache" / "cache.npz"),
    )
    ap.add_argument(
        "--engine-data-dir",
        default="/home/zhang/code/kaggle/the-pokemon-company/port_repo/data",
    )
    args = ap.parse_args()
    enrich_cache(args.cache, args.engine_data_dir)
    print("enriched", args.cache)
