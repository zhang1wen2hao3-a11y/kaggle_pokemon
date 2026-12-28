"""Rule-based card CSV -> structured card AST parser.

This module turns the engine card table (one row per attack/ability/card
effect) into the AST shape consumed by ``cardgen.generator``.  The parser is
deliberately conservative: it extracts card metadata, attacks, costs, damage,
abilities, and a first structural effect type; the raw effect text is always
preserved on the effect node.  Text that does not match a known pattern is
emitted as a ``TEXT`` effect, not silently discarded.

The output is one YAML file per card under ``cards/`` (filename
``<card_id>_<slug>.yaml``).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

# ---------------------------------------------------------------------------
# Schema vocabulary
# ---------------------------------------------------------------------------

STAGE_MAP = {
    "Basic Pokémon": "BASIC",
    "Stage 1 Pokémon": "STAGE_1",
    "Stage 2 Pokémon": "STAGE_2",
    "Item": "ITEM",
    "Supporter": "SUPPORTER",
    "Pokémon Tool": "TOOL",
    "Stadium": "STADIUM",
    "Special Energy": "SPECIAL_ENERGY",
    "Basic Energy": "BASIC_ENERGY",
}

ENERGY_MAP = {
    "{G}": "GRASS",
    "{R}": "FIRE",
    "{W}": "WATER",
    "{L}": "LIGHTNING",
    "{P}": "PSYCHIC",
    "{F}": "FIGHTING",
    "{D}": "DARKNESS",
    "{M}": "METAL",
    "{N}": "DRAGON",
    "{C}": "COLORLESS",
    "{Y}": "FAIRY",
    "●": "COLORLESS",
}

POKEMON_STAGES = {"Basic Pokémon", "Stage 1 Pokémon", "Stage 2 Pokémon"}
TRAINER_ENERGY_STAGES = {
    "Item",
    "Supporter",
    "Pokémon Tool",
    "Stadium",
    "Special Energy",
    "Basic Energy",
}

# Effect types emitted by this parser.  The graph generator still applies
# generic structural expansion for types outside its explicit rule table.
EFFECT_TYPES = {
    "DAMAGE",
    "DISCARD",
    "DRAW",
    "SEARCH",
    "HEAL",
    "SWITCH",
    "ATTACH",
    "EVOLVE",
    "STATUS",
    "COIN_FLIP",
    "CONDITIONAL",
    "PREVENT",
    "LOOK",
    "SHUFFLE",
    "RETURN",
    "MOVE",
    "PASSIVE",
    "IMMUNITY",
    "RESTRICTION",
    "REVEAL",
    "MODIFIER",
    "KNOCKOUT",
    "PLAY_CONDITION",
    "DEVOLVE",
    "COPY_ATTACK",
    "CHOICE",
    "TEXT",
}

STATUS_WORDS = ("Asleep", "Confused", "Paralyzed", "Poisoned", "Burned")


def slugify(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed"


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\xa0", " ").replace("\u200b", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _clean_optional(value: Any) -> str | None:
    text = normalize_text(value)
    if not text or text.lower() == "n/a":
        return None
    return text


def parse_energy_symbol(value: str) -> str:
    value = value.strip()
    if value in ENERGY_MAP:
        return ENERGY_MAP[value]
    if value.startswith("{") and value.endswith("}"):
        inner = value[1:-1].strip()
        # Preserve non-standard symbols that occur in the card table (e.g.
        # Team Rocket) as a stable uppercase token instead of dropping them.
        return re.sub(r"[^A-Za-z0-9]+", "_", inner).strip("_").upper() or "UNKNOWN"
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").upper() or "UNKNOWN"


def parse_cost(value: Any) -> list[dict[str, Any]]:
    text = normalize_text(value)
    if not text or text.lower() == "n/a":
        return []
    tokens = re.findall(r"\{[^}]+\}|●", text)
    counts: Counter[str] = Counter()
    order: list[str] = []
    for token in tokens:
        if token == "●":
            energy = "COLORLESS"
        else:
            energy = parse_energy_symbol(token)
        if energy not in counts:
            order.append(energy)
        counts[energy] += 1
    if not order:
        return [{"type": "UNKNOWN", "count": 1, "raw": text}]
    return [{"type": energy, "count": counts[energy]} for energy in order]


def parse_damage(value: Any) -> tuple[int | None, str | None, str | None]:
    text = normalize_text(value)
    if not text or text.lower() == "n/a":
        return None, None, None
    match = re.match(r"^(\d+)\s*([+×xX]?)(.*)$", text)
    if not match:
        return None, None, text
    base = int(match.group(1))
    modifier = match.group(2) or None
    if modifier and modifier.lower() == "x":
        modifier = "×"
    return base, modifier, text


def parse_type_multiset(value: Any) -> list[str]:
    text = normalize_text(value)
    if not text or text.lower() == "n/a":
        return []
    tokens = re.findall(r"\{[^}]+\}|●", text)
    if not tokens:
        return []
    result: list[str] = []
    for token in tokens:
        result.append("COLORLESS" if token == "●" else parse_energy_symbol(token))
    return result


# ---------------------------------------------------------------------------
# Effect text parsing
# ---------------------------------------------------------------------------

_DRAW_RE = re.compile(r"\bdraw\s+(?:up to\s+)?(\d+|a|an)\s+cards?\b", re.I)
_DAMAGE_RE = re.compile(r"(\d+)\s+damage(?:\s+counters?)?", re.I)
_HEAL_RE = re.compile(r"\bheal\s+(\d+)\s+damage\b", re.I)


def _simple_effect(text: str) -> dict[str, Any]:
    lower = text.lower()
    effect: dict[str, Any] = {"text": text}

    if re.match(r"^(flip (?:a coin|coins))", lower) or re.search(r"\bflips? (?:a coin|\d+ coins?)\b", lower):
        effect["type"] = "COIN_FLIP"
    elif re.match(r"^this attack (?:does|also does)", lower) or "damage counter" in lower:
        effect["type"] = "DAMAGE"
    elif re.search(r"\bdamage\b", lower) and re.search(r"\b(?:does|do|put|place)\b", lower):
        effect["type"] = "DAMAGE"
    elif re.search(r"\bsearch(?:es|ed|ing)?\b", lower):
        effect["type"] = "SEARCH"
    elif re.search(r"\bdiscard(?:s|ed|ing)?\b", lower):
        effect["type"] = "DISCARD"
    elif re.search(r"\bdraw(?:s|n)?\b", lower):
        effect["type"] = "DRAW"
    elif re.search(r"\bheal(?:s|ed|ing)?\b", lower) and "damage" in lower:
        effect["type"] = "HEAL"
    elif re.search(r"\bswitch(?:es|ed|ing)?\b", lower):
        effect["type"] = "SWITCH"
    elif re.search(r"\battach(?:es|ed|ing)?\b", lower):
        effect["type"] = "ATTACH"
    elif re.search(r"\bevolv(?:e|es|ed|ing)\b", lower):
        effect["type"] = "EVOLVE"
    elif re.search(r"\bdevolv(?:e|es|ed|ing)\b", lower):
        effect["type"] = "DEVOLVE"
    elif any(
        f"is now {status.lower()}" in lower or f"are now {status.lower()}" in lower
        for status in STATUS_WORDS
    ):
        effect["type"] = "STATUS"
    elif re.search(r"\bprevent(?:s|ed|ing)? all\b", lower):
        effect["type"] = "PREVENT"
    elif re.search(r"^(look at)\b", lower):
        effect["type"] = "LOOK"
    elif re.search(r"\bshuffle(?:s|d|ing)?\b", lower):
        effect["type"] = "SHUFFLE"
    elif re.search(r"\breturn(?:s|ed|ing)?\b", lower) and "hand" in lower:
        effect["type"] = "RETURN"
    elif re.search(r"\bmove(?:s|d|ing)?\b", lower):
        effect["type"] = "MOVE"
    elif re.search(r"damage (?:isn't|is not|isn’t) affected|isn't affected|isn’t affected|is not affected", lower):
        effect["type"] = "IMMUNITY"
    elif re.search(r"\b(?:can't|cannot|can’t)\b", lower):
        effect["type"] = "RESTRICTION"
    elif re.search(r"\breveals?\b", lower) or re.search(r"\breveal\b", lower):
        effect["type"] = "REVEAL"
    elif re.search(r"\b(?:do|does)\b.*\b(?:more|less)\s+damage\b", lower) or re.search(
        r"\btakes?\b.*\b(?:more|less)\s+damage\b", lower
    ) or re.search(r"\bgets?\s+[+-]\d+\s+hp\b", lower) or re.search(
        r"\bprovides?\b.*\benergy\b", lower
    ) or re.search(r"\bretreat cost\b", lower):
        effect["type"] = "MODIFIER"
    elif re.search(r"\b(?:knock(?:ed)? out|knock out)\b", lower):
        effect["type"] = "KNOCKOUT"
    elif re.search(r"^choose 1 of your opponent's .*attacks? and use it as this attack", lower):
        effect["type"] = "COPY_ATTACK"
    elif re.search(r"^choose 1:?", lower):
        effect["type"] = "CHOICE"
    elif re.search(r"^you can use this (?:card|attack) only (?:if|when)\b", lower):
        effect["type"] = "PLAY_CONDITION"
    elif re.search(r"^put this pok[eé]mon into play only with\b", lower):
        effect["type"] = "PLAY_CONDITION"
    elif re.search(r"^you must play \d+ .* at once\b", lower):
        effect["type"] = "PLAY_CONDITION"
    elif re.search(r"\bcost(?:s)?\b.*\b(?:more|less)\b", lower) or re.search(
        r"\b(?:no weakness|base damage is|up to \d+ pok[eé]mon on their bench|weakness of each)\b", lower
    ) or re.search(r"\brecovers? from all special conditions\b", lower):
        effect["type"] = "MODIFIER"
    elif re.search(r"\bhave no abilities\b", lower):
        effect["type"] = "RESTRICTION"
    elif re.search(
        r"^(as long as|once during|during your opponent'?s|during your turn|when you play|whenever|the effect of)\b",
        lower,
    ):
        effect["type"] = "PASSIVE"
    else:
        effect["type"] = "TEXT"

    # Store a few obvious numeric fields as structured attributes; the raw
    # text remains the authoritative source for unresolved wording.
    m = _DRAW_RE.search(text)
    if m:
        raw = m.group(1).lower()
        effect["draw_count"] = 1 if raw in {"a", "an"} else int(raw)
    m = _HEAL_RE.search(text)
    if m:
        effect["heal_count"] = int(m.group(1))
    if effect["type"] == "DAMAGE":
        m = _DAMAGE_RE.search(text)
        if m:
            effect["damage_value"] = int(m.group(1))
    return effect


def _parse_paragraph(text: str) -> list[dict[str, Any]]:
    """Parse one effect paragraph; keep raw text and a first structural type."""
    text = normalize_text(text)
    if not text:
        return []

    # "If <condition>, <effect>" is the most common conditional form.  The
    # condition itself is kept as a TEXT condition node so the graph still
    # has an explicit condition edge without inventing false structure.
    m = re.match(r"^If\s+(.+?),\s*(.+)$", text, re.I | re.S)
    if m:
        condition_text = normalize_text(m.group(1))
        rest = normalize_text(m.group(2))
        then = _parse_paragraph(rest)
        if then:
            return [
                {
                    "type": "CONDITIONAL",
                    "text": text,
                    "condition": {"type": "TEXT", "text": condition_text},
                    "then": then,
                    "else": [],
                }
            ]

    return [_simple_effect(text)]


def parse_effect_text(value: Any) -> list[dict[str, Any]]:
    text = normalize_text(value)
    if not text or text.lower() == "n/a":
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    effects: list[dict[str, Any]] = []
    for paragraph in paragraphs:
        effects.extend(_parse_paragraph(paragraph))
    return effects


# ---------------------------------------------------------------------------
# Card row grouping
# ---------------------------------------------------------------------------


def _unique_id(base: str, used: set[str]) -> str:
    candidate = base
    n = 2
    while candidate in used:
        candidate = f"{base}_{n}"
        n += 1
    used.add(candidate)
    return candidate


def parse_card_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    if not rows:
        raise ValueError("card has no rows")
    first = rows[0]
    raw_stage = normalize_text(first.get("Stage (Pokémon)/Type (Energy and Trainer)"))
    stage = STAGE_MAP.get(raw_stage, re.sub(r"[^A-Za-z0-9]+", "_", raw_stage).strip("_").upper())

    card_types = parse_type_multiset(first.get("Type"))
    card: dict[str, Any] = {
        "id": int(first["Card ID"]),
        "name": normalize_text(first.get("Card Name")),
        "expansion": _clean_optional(first.get("Expansion")),
        "collection_no": _clean_optional(first.get("Collection No.")),
        "stage": stage,
        "category": raw_stage,
        "hp": None,
        "type": card_types[0] if len(card_types) == 1 else (card_types or None),
        "weakness": parse_type_multiset(first.get("Weakness")) or None,
        "resistance": parse_type_multiset(first.get("Resistance (Type)")) or None,
        "retreat": None,
        "previous_stage": _clean_optional(first.get("Previous stage")),
        "species": _clean_optional(first.get("Species")),
        "rule": _clean_optional(first.get("Rule")),
        "rule_box": _clean_optional(first.get("Rule")),
        "category_tag": _clean_optional(first.get("Category")),
    }
    hp = _clean_optional(first.get("HP"))
    if hp and hp.isdigit():
        card["hp"] = int(hp)
    retreat = _clean_optional(first.get("Retreat"))
    if retreat and retreat.isdigit():
        card["retreat"] = int(retreat)

    attacks: list[dict[str, Any]] = []
    abilities: list[dict[str, Any]] = []
    card_effects: list[dict[str, Any]] = []
    used_attack_ids: set[str] = set()
    used_ability_ids: set[str] = set()

    for row in rows:
        move = normalize_text(row.get("Move Name"))
        effect_text = normalize_text(row.get("Effect Explanation"))
        effects = parse_effect_text(effect_text)
        effects = [e for e in effects if e]

        if move.startswith("[Ability]"):
            name = normalize_text(move[len("[Ability]") :])
            base_id = slugify(name)
            ability_id = _unique_id(base_id, used_ability_ids)
            abilities.append({"id": ability_id, "name": name, "effects": effects})
            continue

        if move.startswith("[Tera]"):
            # Tera is a card-level rule, not an attack.  Keep its text on a
            # top-level effect so the text is not lost.
            tera_effects = effects or ([_simple_effect(effect_text)] if effect_text else [])
            for effect in tera_effects:
                item = dict(effect)
                item.setdefault("name", "Tera")
                card_effects.append(item)
            continue

        if move and move.lower() != "n/a":
            base_id = slugify(move)
            attack_id = _unique_id(base_id, used_attack_ids)
            base_damage, damage_modifier, damage_text = parse_damage(row.get("Damage"))
            attack: dict[str, Any] = {
                "id": attack_id,
                "name": move,
                "cost": parse_cost(row.get("Cost")),
                "effects": effects,
            }
            if base_damage is not None:
                attack["base_damage"] = base_damage
            if damage_modifier:
                attack["damage_modifier"] = damage_modifier
            if damage_text:
                attack["damage_text"] = damage_text
            attacks.append(attack)
            continue

        # No move name: trainer / energy / passive card effect.
        if effect_text and effect_text.lower() != "n/a":
            for effect in effects:
                item = dict(effect)
                if card.get("type") is None and raw_stage in ("Special Energy", "Basic Energy"):
                    item.setdefault("source_type", "ENERGY")
                card_effects.append(item)

    if attacks:
        card["attacks"] = attacks
    if abilities:
        card["abilities"] = abilities
    if card_effects:
        card["effects"] = card_effects
    return card


def load_card_rows(path: str | Path) -> dict[int, list[dict[str, str]]]:
    by_id: dict[int, list[dict[str, str]]] = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            by_id[int(row["Card ID"])].append(row)
    return dict(by_id)


def parse_card_csv(path: str | Path) -> list[dict[str, Any]]:
    by_id = load_card_rows(path)
    return [parse_card_rows(rows) for _, rows in sorted(by_id.items())]


def card_filename(card: Mapping[str, Any]) -> str:
    return f"{int(card['id']):04d}_{slugify(card['name'])}.yaml"


def write_card_yamls(cards: Iterable[Mapping[str, Any]], out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for card in cards:
        path = out_dir / card_filename(card)
        path.write_text(
            yaml.safe_dump(
                card,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            ),
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def parse_effect_coverage(cards: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    cards_with_fallback = 0
    cards_with_effects = 0
    for card in cards:
        has_effect = False
        has_fallback = False
        containers = []
        for attack in card.get("attacks", []) or []:
            containers.append(attack)
        for ability in card.get("abilities", []) or []:
            containers.append(ability)
        for effect in card.get("effects", []) or []:
            containers.append({"effects": [effect]})
        for container in containers:
            for effect in container.get("effects", []) or []:
                has_effect = True
                etype = str(effect.get("type", "TEXT"))
                counts[etype] += 1
                if etype == "TEXT":
                    has_fallback = True
        if has_effect:
            cards_with_effects += 1
        if has_fallback:
            cards_with_fallback += 1
    total = sum(counts.values())
    return {
        "cards": sum(1 for _ in cards) if not isinstance(cards, list) else len(cards),
        "cards_with_effects": cards_with_effects,
        "cards_with_fallback_effect": cards_with_fallback,
        "effects_total": total,
        "effect_types": dict(counts.most_common()),
        "fallback_effects": counts.get("TEXT", 0),
        "fallback_effect_ratio": (counts.get("TEXT", 0) / total) if total else 0.0,
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Parse engine card CSV into card AST YAMLs")
    ap.add_argument("--csv", required=True, help="EN_Card_Data.csv path")
    ap.add_argument("--out", default="cards", help="output directory for one YAML per card")
    ap.add_argument("--report", default="", help="optional JSON coverage report path")
    args = ap.parse_args()

    cards = parse_card_csv(args.csv)
    paths = write_card_yamls(cards, args.out)
    report = parse_effect_coverage(cards)
    report["yaml_files"] = len(paths)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        Path(args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
