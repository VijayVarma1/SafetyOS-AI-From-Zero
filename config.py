from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocabulary_size: int = 259
    context_length: int = 128

    embedding_size: int = 64

    layers: int = 4
    heads: int = 4

    hidden_size: int = 256

    dropout: float = 0.0