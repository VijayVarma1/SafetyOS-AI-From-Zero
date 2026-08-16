from nn.module import Module
from nn.layers import Linear, GELU, LayerNorm
from transformer.attention import SelfAttention


class TransformerBlock(Module):
    def __init__(
            self,
            embedding_size,
            heads=1,
            hidden_size=None,
    ):
        super().__init__()

        if hidden_size is None:
            hidden_size = embedding_size * 4

        self.attention = SelfAttention(
            embedding_size,
            heads,
        )

        self.norm1 = LayerNorm(
            embedding_size
        )

        self.mlp1 = Linear(
            embedding_size,
            hidden_size,
        )

        self.activation = GELU()

        self.mlp2 = Linear(
            hidden_size,
            embedding_size,
        )

        self.norm2 = LayerNorm(
            embedding_size
        )

        self.register_module(
            "attention",
            self.attention
        )

        self.register_module(
            "norm1",
            self.norm1
        )

        self.register_module(
            "mlp1",
            self.mlp1
        )

        self.register_module(
            "activation",
            self.activation
        )

        self.register_module(
            "mlp2",
            self.mlp2
        )

        self.register_module(
            "norm2",
            self.norm2
        )

    def forward(self, x):
        attention_output = self.attention(x)

        residual1 = x + attention_output

        normalized1 = self.norm1(
            residual1
        )

        feed_forward = self.mlp1(
            normalized1
        )

        feed_forward = self.activation(
            feed_forward
        )

        feed_forward = self.mlp2(
            feed_forward
        )

        residual2 = (
                normalized1
                + feed_forward
        )

        return self.norm2(
            residual2
        )