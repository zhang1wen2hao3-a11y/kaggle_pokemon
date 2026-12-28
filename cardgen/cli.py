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

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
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
