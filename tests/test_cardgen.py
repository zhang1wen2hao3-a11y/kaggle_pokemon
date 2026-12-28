import unittest
from pathlib import Path

import yaml

from cardgen import CardGraphError, build_graph

ROOT = Path(__file__).resolve().parents[1]
TINGLU = ROOT / "examples" / "cards" / "tinglu.yaml"


class TingLuExampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TINGLU.open(encoding="utf-8") as handle:
            cls.graph = build_graph(yaml.safe_load(handle))

    def node(self, node_id):
        for item in self.graph["nodes"]:
            if item["id"] == node_id:
                return item
        self.fail(f"node not found: {node_id}")

    def edges(self, *, src=None, edge_type=None):
        result = []
        for edge in self.graph["edges"]:
            if src is not None and edge["src"] != src:
                continue
            if edge_type is not None and edge["type"] != edge_type:
                continue
            result.append(edge)
        return result

    def test_both_attacks_are_present(self):
        attacks = {
            node["fields"]["name"]
            for node in self.graph["nodes"]
            if node["type"] == "ATTACK"
        }
        self.assertEqual(attacks, {"Ground Crasher", "Hammer In"})
        self.assertEqual(self.graph["diagnostics"], [])
        self.assertEqual(len(self.graph["nodes"]), 11)
        self.assertEqual(len(self.graph["edges"]), 11)

    def test_hammer_in_has_cost_but_no_effect(self):
        self.assertTrue(self.edges(src="attack:hammer_in", edge_type="cost"))
        self.assertEqual(
            self.edges(src="attack:hammer_in", edge_type="has_effect"), []
        )
        cost = self.node("cost:hammer_in")
        self.assertEqual(
            cost["fields"]["cost"],
            [
                {"type": "FIGHTING", "count": 2},
                {"type": "COLORLESS", "count": 1},
            ],
        )

    def test_ground_crasher_is_a_branch(self):
        cond = self.node("effect:ground_crasher:e0")
        self.assertEqual(cond["fields"]["effect_type"], "CONDITIONAL")
        self.assertEqual(
            {edge["dst"] for edge in self.edges(
                src="effect:ground_crasher:e0", edge_type="then"
            )},
            {
                "effect:ground_crasher:e0:then0",
                "effect:ground_crasher:e0:then1",
            },
        )
        condition = self.node("effect:ground_crasher:e0:cond")
        self.assertEqual(condition["fields"]["type"], "EXISTS")
        self.assertEqual(condition["fields"]["bind"], "stadium")

    def test_damage_keeps_weakness_resistance_flag(self):
        damage = self.node("effect:ground_crasher:e0:then0")
        self.assertEqual(damage["fields"]["effect_type"], "DAMAGE")
        self.assertEqual(damage["fields"]["value"], 30)
        self.assertIs(damage["fields"]["apply_weakness_resistance"], False)
        target = self.node("target:effect:ground_crasher:e0:then0:target")
        self.assertEqual(target["fields"]["selector"], "EACH")
        self.assertEqual(target["fields"]["zone"], "BENCH")

    def test_ref_points_to_the_bound_stadium_node(self):
        bind_target = self.node(
            "target:effect:ground_crasher:e0:cond:bind:stadium"
        )
        discard_targets = [
            edge
            for edge in self.edges(
                src="effect:ground_crasher:e0:then1", edge_type="target"
            )
        ]
        self.assertEqual(len(discard_targets), 1)
        edge = discard_targets[0]
        self.assertEqual(edge["dst"], bind_target["id"])
        self.assertEqual(edge["data"], {"ref": "stadium"})
        self.assertEqual(bind_target["fields"]["entity"], "STADIUM")


class GenericAstTest(unittest.TestCase):
    def test_flat_ast_is_accepted(self):
        graph = build_graph(
            {
                "name": "Flatmon",
                "hp": 60,
                "stage": "BASIC",
                "type": "LIGHTNING",
                "attacks": [{"name": "Quick Attack", "base_damage": 20}],
            }
        )
        self.assertEqual(graph["card"]["name"], "Flatmon")
        self.assertIn("attack:quick_attack", {n["id"] for n in graph["nodes"]})

    def test_ability_and_card_level_effects(self):
        graph = build_graph(
            {
                "card": {"name": "Testmon"},
                "abilities": [
                    {
                        "name": "Test Ability",
                        "effects": [{"type": "DRAW", "count": 2}],
                    }
                ],
                "effects": [{"type": "HEAL", "amount": 30}],
            }
        )
        self.assertIn("ability:test_ability", {n["id"] for n in graph["nodes"]})
        self.assertIn("effect:testmon:e0", {n["id"] for n in graph["nodes"]})
        self.assertTrue(
            any(
                edge["src"] == "card:testmon"
                and edge["type"] == "has_effect"
                and edge["dst"] == "effect:testmon:e0"
                for edge in graph["edges"]
            )
        )
        # DRAW/HEAL are now known parser effect types; unknown-type
        # diagnostics are covered by the dedicated test below.
        self.assertEqual(len(graph["diagnostics"]), 0)

    def test_unresolved_ref_is_an_error(self):
        with self.assertRaises(CardGraphError):
            build_graph(
                {
                    "card": {"name": "Broken"},
                    "attacks": [
                        {
                            "name": "Broken Attack",
                            "effects": [
                                {
                                    "type": "DISCARD",
                                    "target": {"ref": "missing"},
                                }
                            ],
                        }
                    ],
                }
            )

    def test_unknown_effect_generic_and_strict(self):
        ast = {
            "card": {"name": "Mystery"},
            "effects": [{"type": "MYSTERY_OP", "value": 1}],
        }
        graph = build_graph(ast)
        self.assertTrue(graph["diagnostics"][0].startswith("effect:mystery:e0"))
        with self.assertRaises(CardGraphError):
            build_graph(ast, strict=True)


if __name__ == "__main__":
    unittest.main()
