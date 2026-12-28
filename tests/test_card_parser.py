from pathlib import Path
import unittest
import yaml

from cardgen.generator import build_graph
from cardgen.text_parser import (
    parse_card_rows,
    parse_cost,
    parse_damage,
)


def row(**overrides):
    base = {
        "Card ID": "999",
        "Card Name": "Testmon ex",
        "Expansion": "TST",
        "Collection No.": "1",
        "Stage (Pokémon)/Type (Energy and Trainer)": "Basic Pokémon",
        "Rule": "Pokémon ex",
        "Category": "n/a",
        "Previous stage": "n/a",
        "HP": "150",
        "Type": "{P}",
        "Weakness": "{D}",
        "Resistance (Type)": "n/a",
        "Retreat": "2",
        "Move Name": "",
        "Cost": "n/a",
        "Damage": "n/a",
        "Effect Explanation": "n/a",
        "Species": "n/a",
    }
    base.update(overrides)
    return base


class CardParserTests(unittest.TestCase):
    def test_cost_and_damage(self):
        self.assertEqual(
            parse_cost("{P}{P}●"),
            [{"type": "PSYCHIC", "count": 2}, {"type": "COLORLESS", "count": 1}],
        )
        self.assertEqual(parse_cost("n/a"), [])
        self.assertEqual(parse_damage("30×")[:2], (30, "×"))
        self.assertEqual(parse_damage("n/a"), (None, None, None))

    def test_parse_card_rows(self):
        rows = [
            row(),
            row(
                **{
                    "Move Name": "[Ability] Test Ability",
                    "Effect Explanation": "Once during your turn, draw a card.",
                }
            ),
            row(
                **{
                    "Move Name": "Test Attack",
                    "Cost": "{P}●",
                    "Damage": "120",
                    "Effect Explanation": "Discard an Energy from your opponent’s Active Pokémon.",
                }
            ),
        ]
        card = parse_card_rows(rows)
        self.assertEqual(card["stage"], "BASIC")
        self.assertEqual(card["hp"], 150)
        self.assertEqual(card["type"], "PSYCHIC")
        self.assertEqual(card["abilities"][0]["name"], "Test Ability")
        self.assertEqual(card["attacks"][0]["base_damage"], 120)
        self.assertEqual(card["attacks"][0]["cost"][0], {"type": "PSYCHIC", "count": 1})
        self.assertEqual(card["attacks"][0]["effects"][0]["type"], "DISCARD")

    def test_all_generated_cards_build_graphs(self):
        paths = sorted(Path("cards").glob("*.yaml"))
        self.assertGreaterEqual(len(paths), 1400)
        for path in paths:
            card = yaml.safe_load(path.read_text(encoding="utf-8"))
            graph = build_graph(card)
            self.assertTrue(graph["nodes"])
            if any(k in card for k in ("attacks", "abilities", "effects")):
                self.assertTrue(graph["edges"])


if __name__ == "__main__":
    unittest.main()
