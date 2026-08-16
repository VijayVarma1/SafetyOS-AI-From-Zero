import math

from nn.module import Module
from nn.layers import LayerNorm, MultiHeadAttention, Linear, GELU


class TransformerBlock(Module):
    """
    Pre-normalization causal Transformer block.

        x
        │
        ├── LayerNorm
        │
        ├── Multi-Head Self Attention
        │
        └── residual add
                │
                ▼
        LayerNorm
                │
                ├── Linear
                ├── GELU
                ├── Linear
                │
                └── residual add

    Input/output shape:
        [batch, sequence, dimension]
    """

    def __init__(
        self,
        dimension,
        num_heads,
        mlp_dimension=None,
        causal=True,
        epsilon=1e-5,
    ):
        super().__init__()

        if mlp_dimension is None:
            mlp_dimension = dimension * 4

        self.dimension = dimension
        self.num_heads = num_heads
        self.mlp_dimension = mlp_dimension

        self.norm1 = LayerNorm(
            dimension,
            epsilon=epsilon,
        )

        self.attention = MultiHeadAttention(
            dimension,
            num_heads,
            causal=causal,
        )

        self.norm2 = LayerNorm(
            dimension,
            epsilon=epsilon,
        )

        self.mlp_up = Linear(
            dimension,
            mlp_dimension,
        )

        self.activation = GELU()

        self.mlp_down = Linear(
            mlp_dimension,
            dimension,
        )

        # Module in this project exposes register_parameter(), not
        # add_module(). Register every trainable child parameter explicitly
        # so the optimizer can discover the complete block.
        self.register_parameter(
            "norm1_gamma",
            self.norm1.gamma,
        )
        self.register_parameter(
            "norm1_beta",
            self.norm1.beta,
        )

        self.register_parameter(
            "attention_q_weight",
            self.attention.q_projection.weight,
        )
        self.register_parameter(
            "attention_q_bias",
            self.attention.q_projection.bias,
        )
        self.register_parameter(
            "attention_k_weight",
            self.attention.k_projection.weight,
        )
        self.register_parameter(
            "attention_k_bias",
            self.attention.k_projection.bias,
        )
        self.register_parameter(
            "attention_v_weight",
            self.attention.v_projection.weight,
        )
        self.register_parameter(
            "attention_v_bias",
            self.attention.v_projection.bias,
        )
        self.register_parameter(
            "attention_output_weight",
            self.attention.output_projection.weight,
        )
        self.register_parameter(
            "attention_output_bias",
            self.attention.output_projection.bias,
        )

        self.register_parameter(
            "norm2_gamma",
            self.norm2.gamma,
        )
        self.register_parameter(
            "norm2_beta",
            self.norm2.beta,
        )

        self.register_parameter(
            "mlp_up_weight",
            self.mlp_up.weight,
        )
        self.register_parameter(
            "mlp_up_bias",
            self.mlp_up.bias,
        )
        self.register_parameter(
            "mlp_down_weight",
            self.mlp_down.weight,
        )
        self.register_parameter(
            "mlp_down_bias",
            self.mlp_down.bias,
        )

    def forward(self, x):
        normalized_attention_input = self.norm1(x)

        attention_output = self.attention(
            normalized_attention_input
        )

        residual_attention = (
            x + attention_output
        )

        normalized_mlp_input = self.norm2(
            residual_attention
        )

        mlp_hidden = self.mlp_up(
            normalized_mlp_input
        )

        mlp_hidden = self.activation(
            mlp_hidden
        )

        mlp_output = self.mlp_down(
            mlp_hidden
        )

        return (
            residual_attention
            + mlp_output
        )
