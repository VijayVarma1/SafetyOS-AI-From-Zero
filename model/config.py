from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    context_length: int
    ffn_dim: int

    # Future scaling features
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True


DEBUG_CONFIG = ModelConfig(
    name="safetyos-debug",
    vocab_size=1024,
    d_model=256,
    n_layers=4,
    n_heads=4,
    context_length=512,
    ffn_dim=1024,
)

DEVELOPMENT_CONFIG = ModelConfig(
    name="safetyos-development",
    vocab_size=8192,
    d_model=768,
    n_layers=12,
    n_heads=12,
    context_length=1024,
    ffn_dim=3072,
)

SAFETYOS_1B_CONFIG = ModelConfig(
    name="safetyos-1b",
    vocab_size=32768,
    d_model=2048,
    n_layers=24,
    n_heads=16,
    context_length=2048,
    ffn_dim=5504,
)


def count_parameters(config: ModelConfig) -> int:
    """
    Approximate parameter count for a decoder-only Transformer.

    This intentionally estimates the architecture before implementation.
    """
    embedding = config.vocab_size * config.d_model

    attention_per_layer = (
        4 * config.d_model * config.d_model
    )

    mlp_per_layer = (
        2 * config.d_model * config.ffn_dim
    )

    norm_per_layer = 2 * config.d_model

    transformer_layers = config.n_layers * (
        attention_per_layer
        + mlp_per_layer
        + norm_per_layer
    )

    final_norm = config.d_model

    lm_head = (
        0
        if config.tie_embeddings
        else config.d_model * config.vocab_size
    )

    return (
        embedding
        + transformer_layers
        + final_norm
        + lm_head
    )