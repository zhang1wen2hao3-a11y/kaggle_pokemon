"""Rules used by the card AST -> graph generator.

The input is the card AST (YAML) shape documented in README 2.1.1.  This
module deliberately keeps the per-effect rule table small: the generator
turns the common structural keys below into graph edges for *every* effect
type, and uses KNOWN_EFFECT_TYPES only to decide whether an effect type is
explicitly covered by the current rules.

To add a new effect type with non-standard structure, extend the generator's
`_build_effect` (and add the type here).  Types that are not listed still
produce an EFFECT node plus generic expansion of condition/target/then/else/
effects; the CLI reports them as diagnostics.
"""

# Structural keys of an EFFECT node.  They become graph nodes/edges, not
# opaque fields on the effect node.
STRUCTURAL_EFFECT_KEYS = frozenset(
    {"condition", "target", "then", "else", "effects"}
)

# Effect types with explicit v0 handling.  Generic structural expansion also
# works for unlisted types, but they are reported as diagnostics.
KNOWN_EFFECT_TYPES = frozenset({
    "CONDITIONAL", "DAMAGE", "DISCARD", "DRAW", "SEARCH", "HEAL", "SWITCH",
    "ATTACH", "EVOLVE", "STATUS", "COIN_FLIP", "PREVENT", "LOOK", "SHUFFLE",
    "RETURN", "MOVE", "PASSIVE", "IMMUNITY", "RESTRICTION", "REVEAL",
    "MODIFIER", "KNOCKOUT", "PLAY_CONDITION", "DEVOLVE", "COPY_ATTACK",
    "CHOICE", "TEXT",
})

# Keys whose condition children are represented as nested CONDITION nodes.
NESTED_CONDITION_KEYS = ("conditions", "children", "all", "any")
