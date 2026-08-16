import math

from tensor.tensor import Tensor
from nn.module import Module
from nn.layers import Linear, Softmax


class SelfAttention(Module):
    def __init__(
            self,
            embedding_size,
            heads=1,
    ):
        super().__init__()

        if embedding_size % heads != 0:
            raise ValueError(
                "embedding_size must be divisible by heads."
            )

        self.embedding_size = embedding_size
        self.heads = heads
        self.head_size = embedding_size // heads

        self.query = Linear(
            embedding_size,
            embedding_size,
        )

        self.key = Linear(
            embedding_size,
            embedding_size,
        )

        self.value = Linear(
            embedding_size,
            embedding_size,
        )

        self.output = Linear(
            embedding_size,
            embedding_size,
        )

        self.register_module("query", self.query)
        self.register_module("key", self.key)
        self.register_module("value", self.value)
        self.register_module("output", self.output)

        self.softmax = Softmax()

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = (
                         q @ k.transpose()
                 ) / math.sqrt(
            self.embedding_size
        )

        # Causal mask is represented as an additive tensor
        # operation so the unmasked score graph remains active.
        sequence_length = scores.shape[0]

        mask = []

        for i in range(sequence_length):
            row = []

            for j in range(sequence_length):
                if j > i:
                    row.append(-1e9)
                else:
                    row.append(0.0)

            mask.append(row)

        scores = scores + Tensor(mask)

        attention = self.softmax(scores)

        output = attention @ v

        return self.output(output)