from tensor.tensor import Tensor
from nn.layers import ScaledDotProductAttention, MultiHeadAttention


def assert_close(a, b, tolerance=1e-6):
    assert abs(a - b) <= tolerance, (
        f"Expected {b}, received {a}"
    )


def test_scaled_attention_shape():
    attention = ScaledDotProductAttention(
        dimension=2,
        causal=True,
    )

    q = Tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ]
        ],
        requires_grad=True,
    )

    k = Tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ]
        ],
        requires_grad=True,
    )

    v = Tensor(
        [
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
            ]
        ],
        requires_grad=True,
    )

    y = attention(q, k, v)

    assert y.shape == (1, 3, 2)

    print("Scaled attention shape: PASS")


def test_causal_attention():
    attention = ScaledDotProductAttention(
        dimension=2,
        causal=True,
    )

    q = Tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ],
        requires_grad=False,
    )

    k = Tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ],
        requires_grad=False,
    )

    v = Tensor(
        [
            [
                [10.0, 0.0],
                [0.0, 20.0],
            ]
        ],
        requires_grad=False,
    )

    y = attention(q, k, v)

    # First token can only attend to token 0.
    assert_close(y.data[0][0][0], 10.0, 1e-5)
    assert_close(y.data[0][0][1], 0.0, 1e-5)

    # Second token can attend to both tokens.
    assert y.data[0][1][0] > 0.0
    assert y.data[0][1][1] > 0.0

    print("Causal mask: PASS")


def test_scaled_attention_backward():
    attention = ScaledDotProductAttention(
        dimension=2,
        causal=True,
    )

    q = Tensor(
        [
            [
                [0.2, -0.4],
                [0.7, 0.3],
            ]
        ],
        requires_grad=True,
    )

    k = Tensor(
        [
            [
                [-0.5, 0.8],
                [0.1, -0.6],
            ]
        ],
        requires_grad=True,
    )

    v = Tensor(
        [
            [
                [0.4, 0.2],
                [-0.3, 0.9],
            ]
        ],
        requires_grad=True,
    )

    y = attention(q, k, v)

    loss = y.sum()

    loss.backward()

    assert q.grad is not None
    assert k.grad is not None
    assert v.grad is not None

    assert q.shape == (1, 2, 2)
    assert k.shape == (1, 2, 2)
    assert v.shape == (1, 2, 2)

    print("Scaled attention backward: PASS")


def test_multi_head_attention_shape():
    layer = MultiHeadAttention(
        dimension=4,
        num_heads=2,
        causal=True,
    )

    x = Tensor(
        [
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.5, 0.6, 0.7, 0.8],
                [0.9, 1.0, 1.1, 1.2],
            ],
            [
                [-0.1, -0.2, -0.3, -0.4],
                [-0.5, -0.6, -0.7, -0.8],
                [-0.9, -1.0, -1.1, -1.2],
            ],
        ],
        requires_grad=True,
    )

    y = layer(x)

    assert y.shape == (2, 3, 4)

    print("Multi-head attention shape: PASS")


def test_multi_head_attention_backward():
    layer = MultiHeadAttention(
        dimension=4,
        num_heads=2,
        causal=True,
    )

    x = Tensor(
        [
            [
                [0.2, -0.4, 0.7, 0.3],
                [0.9, 0.1, -0.3, 0.5],
                [-0.5, 0.8, 0.2, -0.6],
            ],
            [
                [0.4, -0.2, 0.6, 0.1],
                [-0.7, 0.3, 0.5, -0.4],
                [0.8, -0.1, -0.2, 0.9],
            ],
        ],
        requires_grad=True,
    )

    y = layer(x)

    loss = y.sum()

    loss.backward()

    assert x.grad is not None

    for parameter in layer.parameters():
        assert parameter.tensor.grad is not None

    print("Multi-head attention backward: PASS")


if __name__ == "__main__":
    test_scaled_attention_shape()
    test_causal_attention()
    test_scaled_attention_backward()
    test_multi_head_attention_shape()
    test_multi_head_attention_backward()

    print("ATTENTION TESTS PASSED")
