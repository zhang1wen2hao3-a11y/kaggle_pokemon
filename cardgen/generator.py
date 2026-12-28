"""Convert a structured card AST (YAML/dict) into the categorical card graph.

The output is a JSON-serialisable dict with:
  nodes: [{"id", "type", "fields"}]
  edges: [{"src", "type", "dst", "data"?}]

Node ids are stable within a card and follow the AST path, which makes the
graph diff-friendly and lets a future cache key a card by node path.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .rules import (
    KNOWN_EFFECT_TYPES,
    NESTED_CONDITION_KEYS,
    STRUCTURAL_EFFECT_KEYS,
)

GRAPH_SCHEMA_VERSION = "cat-pv.cardgraph.v0"


class CardGraphError(ValueError):
    """Raised when an AST cannot be converted into a graph."""


def _normalize_card_ast(card_ast: Mapping[str, Any]) -> dict[str, Any]:
    """Accept both flat and ``{card: {...}, attacks: [...]}`` shaped ASTs."""
    if not isinstance(card_ast, Mapping):
        raise CardGraphError("card AST must be a mapping")

    if "card" in card_ast and isinstance(card_ast["card"], Mapping):
        card = dict(card_ast["card"])
        for key in ("attacks", "abilities", "effects"):
            if key in card_ast:
                card[key] = card_ast[key]
        for key, value in card_ast.items():
            if key not in {"card", "attacks", "abilities", "effects"}:
                card.setdefault(key, value)
        return card

    return dict(card_ast)


def slugify(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed"


class GraphBuilder:
    def __init__(self, card_ast: Mapping[str, Any], *, strict: bool = False):
        self.card = _normalize_card_ast(card_ast)
        self.strict = strict
        self.nodes: list[dict[str, Any]] = []
        self.edges: list[dict[str, Any]] = []
        self.diagnostics: list[str] = []
        self._ids: set[str] = set()
        self.card_slug = slugify(
            self.card.get("id") or self.card.get("name") or "card"
        )
        self.card_id = f"card:{self.card_slug}"

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def build(self) -> dict[str, Any]:
        if not self.card.get("name"):
            raise CardGraphError("card.name is required")

        card_fields = {
            k: v
            for k, v in self.card.items()
            if k not in {"attacks", "abilities", "effects"}
        }
        self._add_node("CARD", self.card_id, card_fields)

        for idx, attack in enumerate(self._list_field("attacks")):
            self._build_attack(attack, idx)

        for idx, ability in enumerate(self._list_field("abilities")):
            self._build_ability(ability, idx)

        # Trainer / stadium / tool / energy style effects live on the card
        # itself and attach directly to the CARD node.
        self._build_effect_list(
            self._list_field("effects"),
            parent_id=self.card_id,
            edge_type="has_effect",
            base_path=f"effect:{self.card_slug}:e",
            scope={},
        )

        return {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "card": {"id": self.card_id, "name": self.card.get("name")},
            "nodes": self.nodes,
            "edges": self.edges,
            "diagnostics": self.diagnostics,
        }

    # ------------------------------------------------------------------
    # card-level entities
    # ------------------------------------------------------------------
    def _build_attack(self, attack: Mapping[str, Any], index: int) -> None:
        if not isinstance(attack, Mapping):
            raise CardGraphError(f"attacks[{index}] must be a mapping")
        if not attack.get("name") and not attack.get("id"):
            raise CardGraphError(f"attacks[{index}] needs an id or name")

        attack_slug = slugify(attack.get("id") or attack.get("name"))
        attack_id = f"attack:{attack_slug}"
        fields = {k: v for k, v in attack.items() if k not in {"cost", "effects"}}
        self._add_node("ATTACK", attack_id, fields)
        self._add_edge(self.card_id, "has_attack", attack_id)

        if "cost" in attack:
            cost_id = f"cost:{attack_slug}"
            self._add_node("COST", cost_id, {"cost": attack["cost"]})
            self._add_edge(attack_id, "cost", cost_id)

        self._build_effect_list(
            attack.get("effects"),
            parent_id=attack_id,
            edge_type="has_effect",
            base_path=f"effect:{attack_slug}:e",
            scope={},
        )

    def _build_ability(self, ability: Mapping[str, Any], index: int) -> None:
        if not isinstance(ability, Mapping):
            raise CardGraphError(f"abilities[{index}] must be a mapping")
        if not ability.get("name") and not ability.get("id"):
            raise CardGraphError(f"abilities[{index}] needs an id or name")

        ability_slug = slugify(ability.get("id") or ability.get("name"))
        ability_id = f"ability:{ability_slug}"
        fields = {k: v for k, v in ability.items() if k != "effects"}
        self._add_node("ABILITY", ability_id, fields)
        self._add_edge(self.card_id, "has_ability", ability_id)

        self._build_effect_list(
            ability.get("effects"),
            parent_id=ability_id,
            edge_type="has_effect",
            base_path=f"effect:{ability_slug}:e",
            scope={},
        )

    # ------------------------------------------------------------------
    # effects
    # ------------------------------------------------------------------
    def _build_effect_list(
        self,
        effects: Any,
        *,
        parent_id: str,
        edge_type: str,
        base_path: str,
        scope: Mapping[str, str],
    ) -> None:
        if effects is None:
            return
        if not isinstance(effects, list):
            raise CardGraphError(f"{base_path}: effects must be a list")
        for idx, effect in enumerate(effects):
            effect_id = f"{base_path}{idx}"
            self._build_effect(
                effect,
                parent_id=parent_id,
                edge_type=edge_type,
                order=idx,
                effect_id=effect_id,
                scope=scope,
            )

    def _build_effect(
        self,
        effect: Any,
        *,
        parent_id: str,
        edge_type: str,
        order: int,
        effect_id: str,
        scope: Mapping[str, str],
    ) -> None:
        if not isinstance(effect, Mapping):
            raise CardGraphError(f"{effect_id}: effect must be a mapping")
        effect_type = effect.get("type")
        if not effect_type:
            raise CardGraphError(f"{effect_id}: effect.type is required")
        effect_type = str(effect_type)

        if effect_type not in KNOWN_EFFECT_TYPES:
            message = (
                f"{effect_id}: unknown effect type {effect_type!r}; "
                "generic graph expansion applied"
            )
            if self.strict:
                raise CardGraphError(message)
            self.diagnostics.append(message)

        fields = {
            k: v
            for k, v in effect.items()
            if k not in STRUCTURAL_EFFECT_KEYS and k != "type"
        }
        fields["effect_type"] = effect_type
        self._add_node("EFFECT", effect_id, fields)
        self._add_edge(parent_id, edge_type, effect_id, {"order": order})

        condition_bindings: dict[str, str] = {}
        if "condition" in effect and effect["condition"] is not None:
            condition_bindings = self._build_condition(
                effect["condition"],
                owner_id=effect_id,
                edge_type="condition",
                condition_id=f"{effect_id}:cond",
            )

        # Bindings from this effect's own condition are visible to its target
        # and to its `then` branch; the `else` branch does not see them.
        visible_scope = {**scope, **condition_bindings}

        if "target" in effect and effect["target"] is not None:
            self._build_target(
                effect["target"],
                owner_id=effect_id,
                owner_path=effect_id,
                scope=visible_scope,
            )

        if "effects" in effect and effect["effects"] is not None:
            self._build_effect_list(
                effect["effects"],
                parent_id=effect_id,
                edge_type="has_effect",
                base_path=f"{effect_id}:effects",
                scope=visible_scope,
            )

        if "then" in effect and effect["then"] is not None:
            self._build_effect_list(
                effect["then"],
                parent_id=effect_id,
                edge_type="then",
                base_path=f"{effect_id}:then",
                scope=visible_scope,
            )

        if "else" in effect and effect["else"] is not None:
            self._build_effect_list(
                effect["else"],
                parent_id=effect_id,
                edge_type="else",
                base_path=f"{effect_id}:else",
                scope=scope,
            )

    # ------------------------------------------------------------------
    # conditions and targets
    # ------------------------------------------------------------------
    def _build_condition(
        self,
        condition: Any,
        *,
        owner_id: str,
        edge_type: str,
        condition_id: str,
    ) -> dict[str, str]:
        if not isinstance(condition, Mapping):
            raise CardGraphError(f"{condition_id}: condition must be a mapping")

        nested = {
            key: condition[key]
            for key in NESTED_CONDITION_KEYS
            if key in condition and condition[key] is not None
        }
        fields = {k: v for k, v in condition.items() if k not in nested}
        self._add_node("CONDITION", condition_id, fields)
        self._add_edge(owner_id, edge_type, condition_id)

        bindings: dict[str, str] = {}
        if condition.get("bind") is not None:
            bind_name = str(condition["bind"])
            target_fields = {k: v for k, v in condition.items() if k != "bind"}
            target_fields["bind_name"] = bind_name
            target_id = f"target:{condition_id}:bind:{slugify(bind_name)}"
            self._add_node("TARGET", target_id, target_fields)
            self._add_edge(
                condition_id, "binds", target_id, {"name": bind_name}
            )
            bindings[bind_name] = target_id

        for key, children in nested.items():
            if not isinstance(children, list):
                raise CardGraphError(
                    f"{condition_id}: condition.{key} must be a list"
                )
            for idx, child in enumerate(children):
                child_id = f"{condition_id}:{key}{idx}"
                child_bindings = self._build_condition(
                    child,
                    owner_id=condition_id,
                    edge_type="condition",
                    condition_id=child_id,
                )
                bindings.update(child_bindings)

        return bindings

    def _build_target(
        self,
        target: Any,
        *,
        owner_id: str,
        owner_path: str,
        scope: Mapping[str, str],
        slot: int | None = None,
    ) -> None:
        if isinstance(target, list):
            for idx, child in enumerate(target):
                self._build_target(
                    child,
                    owner_id=owner_id,
                    owner_path=owner_path,
                    scope=scope,
                    slot=idx,
                )
            return

        if isinstance(target, Mapping) and "ref" in target:
            ref_name = str(target["ref"])
            if ref_name not in scope:
                raise CardGraphError(
                    f"{owner_path}: unresolved target ref {ref_name!r}"
                )
            self._add_edge(
                owner_id,
                "target",
                scope[ref_name],
                {"ref": ref_name},
            )
            return

        fields = dict(target) if isinstance(target, Mapping) else {"value": target}
        suffix = "" if slot is None else str(slot)
        target_id = f"target:{owner_path}:target{suffix}"
        self._add_node("TARGET", target_id, fields)
        self._add_edge(owner_id, "target", target_id)

    # ------------------------------------------------------------------
    # graph primitives
    # ------------------------------------------------------------------
    def _list_field(self, name: str) -> list[Any]:
        value = self.card.get(name)
        if value is None:
            return []
        if not isinstance(value, list):
            raise CardGraphError(f"card.{name} must be a list")
        return value

    def _add_node(self, node_type: str, node_id: str, fields: Mapping[str, Any]) -> None:
        if node_id in self._ids:
            raise CardGraphError(f"duplicate node id: {node_id}")
        self._ids.add(node_id)
        self.nodes.append(
            {"id": node_id, "type": node_type, "fields": dict(fields)}
        )

    def _add_edge(
        self,
        src: str,
        edge_type: str,
        dst: str,
        data: Mapping[str, Any] | None = None,
    ) -> None:
        edge: dict[str, Any] = {"src": src, "type": edge_type, "dst": dst}
        if data:
            edge["data"] = dict(data)
        self.edges.append(edge)


def build_graph(card_ast: Mapping[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """Build a card graph from a card AST dict."""
    return GraphBuilder(card_ast, strict=strict).build()
