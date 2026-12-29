"""Model configuration for the CAT-PV v0 prototype."""

from __future__ import annotations

from dataclasses import dataclass, fields

DEFAULT_RELATION_TYPES = (
    "host",
    "attachment",
    "pre_evolution",
    "option_source",
    "option_target",
    "effect_target",
    "modifier",
    "other",
    "history_member",
)

COUNT_HEADS = (
    "opp_hand_counts",
    "opp_deck_counts",
    "opp_prize_counts",
)
ALL_PREDICTION_HEADS = COUNT_HEADS + ("opp_next_action_type", "threat")
VALID_INJECTIONS = ("off", "stopgrad", "joint")


@dataclass(frozen=True)
class ModelConfig:
    # transformer trunk
    d: int = 256
    heads: int = 8
    ffn: int = 1024
    enc_layers: int = 10
    dec_layers: int = 3
    pre_belief_layers: int = 6

    # token input
    input_dim: int = 320
    num_token_types: int = 14  # ROOT..STOP + BELIEF + HISTORY_* + tracker pools
    num_roles: int = 32

    # relation graph
    relation_types: tuple[str, ...] = DEFAULT_RELATION_TYPES

    # policy
    max_prefix_len: int = 65

    # prediction heads / belief interface
    vocab_size: int = 1432  # card IDs are 1..1431; 0 is padding/unknown
    num_option_types: int = 17  # cg.api OptionType 0..16
    card_embed_dim: int = 128
    action_type_embed_dim: int = 64
    prediction_heads: tuple[str, ...] = ALL_PREDICTION_HEADS
    prediction_hidden_dim: int = 256
    value_hidden_dim: int = 256
    injection: str = "off"  # off | stopgrad | joint
    aux_detach: bool = True  # L_head only updates heads, not encoder
    belief_gate_init: float = 0.0

    def __post_init__(self) -> None:
        if self.d <= 0 or self.heads <= 0:
            raise ValueError("d and heads must be positive")
        if self.d % self.heads != 0:
            raise ValueError(f"d={self.d} must be divisible by heads={self.heads}")
        if self.pre_belief_layers < 0 or self.pre_belief_layers > self.enc_layers:
            raise ValueError("pre_belief_layers must be in [0, enc_layers]")
        if self.injection not in VALID_INJECTIONS:
            raise ValueError(f"injection must be one of {VALID_INJECTIONS}")
        unknown = set(self.prediction_heads) - set(ALL_PREDICTION_HEADS)
        if unknown:
            raise ValueError(f"unknown prediction heads: {sorted(unknown)}")
        if self.injection != "off" and not self.prediction_heads:
            raise ValueError("belief injection requires at least one prediction head")
        if self.num_token_types < 14:
            raise ValueError(
                "num_token_types must cover ROOT..STOP, BELIEF, HISTORY_*, "
                "and tracker pools"
            )
        if self.max_prefix_len <= 0:
            raise ValueError("max_prefix_len must be positive")

    @property
    def num_relation_types(self) -> int:
        return len(self.relation_types)

    @property
    def num_belief_tokens(self) -> int:
        return len(self.prediction_heads)

    def replace(self, **kwargs) -> "ModelConfig":
        return ModelConfig(**{**self.__dict__, **kwargs})


PRESETS = {
    "probe_4m": ModelConfig(
        d=144, heads=4, ffn=576, enc_layers=6, dec_layers=2, pre_belief_layers=3
    ),
    "prototype_16m": ModelConfig(),
    "probe_32m": ModelConfig(
        d=384, heads=8, ffn=1536, enc_layers=10, dec_layers=3, pre_belief_layers=6
    ),
    "ref_large": ModelConfig(
        d=512, heads=8, ffn=2048, enc_layers=10, dec_layers=3, pre_belief_layers=6
    ),
}


def get_preset(name: str) -> ModelConfig:
    try:
        return PRESETS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown preset {name!r}; choose from {sorted(PRESETS)}"
        ) from exc


def config_fields() -> tuple[str, ...]:
    return tuple(field.name for field in fields(ModelConfig))
