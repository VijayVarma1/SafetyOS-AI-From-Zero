import math
import random

from tensor.tensor import Tensor
from nn.module import Module, Parameter
from nn.layers import LayerNorm, Linear
from transformer_block.block import TransformerBlock


class LanguageModel(Module):
    """
    Small causal Transformer language model.

    Accepted input forms:
        [sequence]              -> returns [sequence, vocabulary]
        [batch, sequence]       -> returns [batch, sequence, vocabulary]

    The first form is supported because the existing TextDataset/Trainer
    passes one training example at a time.
    """

    def __init__(
        self,
        vocabulary_size,
        dimension=32,
        num_heads=4,
        num_layers=2,
        context_length=32,
        mlp_dimension=None,
        causal=True,
        seed=None,
    ):
        super().__init__()

        if seed is not None:
            random.seed(seed)

        if vocabulary_size <= 0:
            raise ValueError("vocabulary_size must be positive.")

        if dimension <= 0:
            raise ValueError("dimension must be positive.")

        if dimension % num_heads != 0:
            raise ValueError(
                "dimension must be divisible by num_heads."
            )

        if num_layers <= 0:
            raise ValueError(
                "num_layers must be positive."
            )

        if context_length <= 0:
            raise ValueError(
                "context_length must be positive."
            )

        if mlp_dimension is None:
            mlp_dimension = dimension * 4

        self.vocabulary_size = vocabulary_size
        self.dimension = dimension
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.context_length = context_length
        self.mlp_dimension = mlp_dimension

        scale = 1.0 / math.sqrt(dimension)

        token_weights = [
            [
                random.uniform(-scale, scale)
                for _ in range(dimension)
            ]
            for _ in range(vocabulary_size)
        ]

        position_weights = [
            [
                random.uniform(-scale, scale)
                for _ in range(dimension)
            ]
            for _ in range(context_length)
        ]

        self.token_embedding = Parameter(
            Tensor(
                token_weights,
                requires_grad=True,
            )
        )

        self.position_embedding = Parameter(
            Tensor(
                position_weights,
                requires_grad=True,
            )
        )

        self.register_parameter(
            "token_embedding",
            self.token_embedding,
        )

        self.register_parameter(
            "position_embedding",
            self.position_embedding,
        )

        self.blocks = []

        for index in range(num_layers):
            block = TransformerBlock(
                dimension=dimension,
                num_heads=num_heads,
                mlp_dimension=mlp_dimension,
                causal=causal,
            )

            self.blocks.append(block)

            for parameter_index, parameter in enumerate(
                block.parameters()
            ):
                self.register_parameter(
                    f"block_{index}_parameter_{parameter_index}",
                    parameter,
                )

        self.final_norm = LayerNorm(dimension)

        self.register_parameter(
            "final_norm_gamma",
            self.final_norm.gamma,
        )

        self.register_parameter(
            "final_norm_beta",
            self.final_norm.beta,
        )

        self.lm_head = Linear(
            dimension,
            vocabulary_size,
        )

        self.register_parameter(
            "lm_head_weight",
            self.lm_head.weight,
        )

        self.register_parameter(
            "lm_head_bias",
            self.lm_head.bias,
        )

    @staticmethod
    def _is_sequence_of_token_ids(token_ids):
        return (
            isinstance(token_ids, list)
            and (
                len(token_ids) == 0
                or not isinstance(token_ids[0], list)
            )
        )

    def _embed_tokens(self, token_ids):
        batch_size = len(token_ids)
        sequence_length = len(token_ids[0])

        data = []

        for batch in token_ids:
            batch_rows = []

            for token_id in batch:
                index = int(token_id)

                if not 0 <= index < self.vocabulary_size:
                    raise IndexError(
                        f"Token ID {index} outside vocabulary "
                        f"0..{self.vocabulary_size - 1}."
                    )

                batch_rows.append(
                    list(self.token_embedding.data[index])
                )

            data.append(batch_rows)

        result = Tensor(
            data,
            requires_grad=True,
            parents=(self.token_embedding.tensor,),
            operation="token_embedding_batched",
        )

        def backward():
            if result.grad is None:
                return

            gradient = self.token_embedding.tensor._zeros_like(
                self.token_embedding.tensor.data
            )

            for batch_index, batch in enumerate(token_ids):
                for sequence_index, token_id in enumerate(batch):
                    token_index = int(token_id)

                    for dimension_index, value in enumerate(
                        result.grad[batch_index][sequence_index]
                    ):
                        gradient[token_index][dimension_index] += value

            self.token_embedding.tensor._accumulate_grad(
                gradient
            )

        result._backward = backward

        return result

    def _add_position_embeddings(self, x):
        batch_size, sequence_length, dimension = x.shape

        data = []

        for _ in range(batch_size):
            batch_rows = []

            for position in range(sequence_length):
                batch_rows.append([
                    self.position_embedding.data[position][j]
                    for j in range(dimension)
                ])

            data.append(batch_rows)

        positions = Tensor(
            data,
            requires_grad=True,
            parents=(self.position_embedding.tensor,),
            operation="position_embedding_broadcast",
        )

        def backward():
            if positions.grad is None:
                return

            gradient = self.position_embedding.tensor._zeros_like(
                self.position_embedding.tensor.data
            )

            for batch_index in range(batch_size):
                for position in range(sequence_length):
                    for j in range(dimension):
                        gradient[position][j] += (
                            positions.grad[batch_index][position][j]
                        )

            self.position_embedding.tensor._accumulate_grad(
                gradient
            )

        positions._backward = backward

        return x + positions

    def forward(self, token_ids):
        if not isinstance(token_ids, list):
            raise TypeError(
                "token_ids must be a list of token IDs."
            )

        if len(token_ids) == 0:
            raise ValueError(
                "token_ids must not be empty."
            )

        single_sequence = self._is_sequence_of_token_ids(
            token_ids
        )

        if single_sequence:
            token_ids = [token_ids]

        sequence_length = len(token_ids[0])

        if sequence_length == 0:
            raise ValueError(
                "token_ids must contain at least one token."
            )

        for row in token_ids:
            if len(row) != sequence_length:
                raise ValueError(
                    "All token sequences must have equal length."
                )

        if sequence_length > self.context_length:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"context length {self.context_length}."
            )

        x = self._embed_tokens(token_ids)

        x = self._add_position_embeddings(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        # Keep the batch dimension even for a single sequence.
        # The existing CrossEntropy implementation consumes
        # [batch, sequence, vocabulary] logits, while TextDataset
        # supplies one sequence at a time.
        return logits

    def configuration(self):
        return {
            "architecture": "SafetyOSZeroCausalTransformer",
            "vocabulary_size": self.vocabulary_size,
            "dimension": self.dimension,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "context_length": self.context_length,
            "mlp_dimension": self.mlp_dimension,
        }
