from tensor.tensor import Tensor
from nn.layers import Linear, ReLU, GELU, Embedding, LayerNorm, Softmax
from nn.optimizer import Adam


def test_linear_forward():
    layer = Linear(3, 2)

    x = Tensor([
        [1, 2, 3],
        [4, 5, 6],
    ])

    y = layer(x)

    assert y.shape == (2, 2)


def test_relu():
    layer = ReLU()

    x = Tensor([
        [-1, 0, 2],
    ])

    y = layer(x)

    assert y.data == [
        [0.0, 0.0, 2.0]
    ]


def test_gelu():
    layer = GELU()

    x = Tensor([
        [-1, 0, 1],
    ])

    y = layer(x)

    assert y.shape == (1, 3)
    assert abs(y.data[0][1]) < 1e-12


def test_embedding():
    layer = Embedding(
        vocabulary_size=10,
        embedding_size=4
    )

    y = layer([1, 3, 7])

    assert y.shape == (3, 4)


def test_layer_norm():
    layer = LayerNorm(3)

    x = Tensor([
        [1, 2, 3],
        [4, 5, 6],
    ])

    y = layer(x)

    assert y.shape == (2, 3)


def test_softmax():
    layer = Softmax()

    x = Tensor([
        [1, 2, 3]
    ])

    y = layer(x)

    total = sum(y.data[0])

    assert abs(total - 1.0) < 1e-10

    assert (
            y.data[0][0]
            < y.data[0][1]
            < y.data[0][2]
    )


def test_adam():
    layer = Linear(2, 1)

    optimizer = Adam(
        layer.parameters(),
        learning_rate=0.001
    )

    original = [
        list(row)
        for row in layer.weight.data
    ]

    x = Tensor([
        [1, 2]
    ], requires_grad=True)

    y = layer(x)

    loss = y.sum()

    loss.backward()

    optimizer.step()

    changed = (
            layer.weight.data != original
    )

    assert changed


if __name__ == "__main__":
    test_linear_forward()
    test_relu()
    test_gelu()
    test_embedding()
    test_layer_norm()
    test_softmax()
    test_adam()

    print("NEURAL NETWORK TESTS PASSED")