import math
import random

from nn.module import Module, Parameter
from nn.layers import Embedding, Linear
from transformer.block import TransformerBlock
from tensor.tensor import Tensor


class LanguageModel(Module):
    def __init__(
            self,
            vocabulary_size,
            embedding_size=32,
            heads=2,
            layers=2,
            context_length=128,
            hidden_size=None,
    ):
        super().__init__()

        if vocabulary_size <= 0:
            raise ValueError(
                "vocabulary_size must be positive."
            )

        if embedding_size % heads != 0:
            raise ValueError(
                "embedding_size must be divisible by heads."
            )

        if hidden_size is None:
            hidden_size = embedding_size * 4

        self.vocabulary_size = vocabulary_size
        self.embedding_size = embedding_size
        self.heads = heads
        self.layers = layers
        self.context_length = context_length
        self.hidden_size = hidden_size

        # -----------------------------------------------------
        # Token embedding
        # -----------------------------------------------------

        self.token_embedding = Embedding(
            vocabulary_size,
            embedding_size,
        )

        self.register_module(
            "token_embedding",
            self.token_embedding,
        )

        # -----------------------------------------------------
        # Transformer blocks
        # -----------------------------------------------------

        self.blocks = []

        for index in range(layers):
            block = TransformerBlock(
                embedding_size=embedding_size,
                heads=heads,
                hidden_size=hidden_size,
            )

            self.blocks.append(block)

            self.register_module(
                f"block_{index}",
                block,
            )

        # -----------------------------------------------------
        # Language-model head
        # -----------------------------------------------------

        self.lm_head = Linear(
            embedding_size,
            vocabulary_size,
        )

        self.register_module(
            "lm_head",
            self.lm_head,
        )

        # -----------------------------------------------------
        # Learnable positional embeddings
        # -----------------------------------------------------

        scale = 1.0 / math.sqrt(
            embedding_size
        )

        positions = [
            [
                random.uniform(
                    -scale,
                    scale,
                )
                for _ in range(embedding_size)
            ]
            for _ in range(context_length)
        ]

        self.position_embedding = Parameter(
            Tensor(
                positions,
                requires_grad=True,
            )
        )

        self.register_parameter(
            "position_embedding",
            self.position_embedding,
        )

    def forward(self, token_ids):
        if not token_ids:
            raise ValueError(
                "token_ids cannot be empty."
            )

        if len(token_ids) > self.context_length:
            raise ValueError(
                "Sequence exceeds context length."
            )

        for token_id in token_ids:
            if not 0 <= int(token_id) < self.vocabulary_size:
                raise ValueError(
                    f"Token ID {token_id} is outside "
                    f"vocabulary size {self.vocabulary_size}."
                )

        # -----------------------------------------------------
        # Token embeddings
        # -----------------------------------------------------

        x = self.token_embedding(
            token_ids
        )

        # -----------------------------------------------------
        # Positional embeddings
        # -----------------------------------------------------

        positions = Tensor(
            [
                list(
                    self.position_embedding.data[index]
                )
                for index in range(len(token_ids))
            ],
            requires_grad=False,
        )

        x = x + positions

        # -----------------------------------------------------
        # Transformer
        # -----------------------------------------------------

        for block in self.blocks:
            x = block(x)

        # -----------------------------------------------------
        # Vocabulary logits
        # -----------------------------------------------------

        return self.lm_head(x)