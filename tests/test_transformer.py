from tensor.tensor import Tensor
from transformer.attention import SelfAttention
from transformer.block import TransformerBlock


def test_attention():
    attention = SelfAttention(
        embedding_size=8,
        heads=2,
    )

    x = Tensor([
        [
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
        ],
        [
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
        ],
        [
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
        ],
    ])

    y = attention(x)

    assert y.shape == (3, 8)


def test_transformer_block():
    block = TransformerBlock(
        embedding_size=8,
        heads=2,
        hidden_size=16,
    )

    x = Tensor([
        [0.1] * 8,
        [0.2] * 8,
        [0.3] * 8,
        ])

    y = block(x)

    assert y.shape == (3, 8)


if __name__ == "__main__":
    test_attention()
    test_transformer_block()

    print("TRANSFORMER TESTS PASSED")