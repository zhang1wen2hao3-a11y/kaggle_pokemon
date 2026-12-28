"""CLI for the card AST -> graph generator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from .generator import CardGraphError, build_graph


def _load_card(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        card = yaml.safe_load(handle)
    if not isinstance(card, dict):
        raise CardGraphError(f"{path}: top-level YAML must be a mapping")
    return card


def _summary(graph: dict) -> str:
    effect_types = sorted(
        {
            node["fields"].get("effect_type", "")
            for node in graph["nodes"]
            if node["type"] == "EFFECT"
        }
    )
    return (
        f"nodes={len(graph['nodes'])} edges={len(graph['edges'])} "
        f"effect_types={','.join(effect_types) or '-'}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cardgen",
        description="Convert a card AST YAML into a card graph JSON.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build a graph JSON")
    build.add_argument("input", help="card AST YAML file")
    build.add_argument("-o", "--output", help="output graph JSON path")
    build.add_argument("--indent", type=int, default=2)
    build.add_argument(
        "--strict",
        action="store_true",
        help="treat unknown effect types as errors",
    )

    validate = sub.add_parser(
        "validate", help="parse and validate an AST without writing a graph"
    )
    validate.add_argument("input")
    validate.add_argument(
        "--strict",
        action="store_true",
        help="treat unknown effect types as errors",
    )

    parse = sub.add_parser(
        "parse-cards",
        help="parse the engine card CSV into one AST YAML per card",
    )
    parse.add_argument("--csv", required=True, help="EN_Card_Data.csv path")
    parse.add_argument("--out", default="cards", help="output directory")
    parse.add_argument("--report", default="", help="optional JSON report path")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "parse-cards":
        from .text_parser import parse_card_csv, parse_effect_coverage, write_card_yamls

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
        return 0
    try:
        card = _load_card(args.input)
        graph = build_graph(card, strict=args.strict)
    except (OSError, yaml.YAMLError, CardGraphError) as exc:
        print(f"cardgen: {exc}", file=sys.stderr)
        return 2

    for message in graph.get("diagnostics", []):
        print(f"warning: {message}", file=sys.stderr)

    if args.command == "validate":
        print(_summary(graph))
        return 0

    text = json.dumps(graph, ensure_ascii=False, indent=args.indent) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(f"{_summary(graph)} -> {output}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0
