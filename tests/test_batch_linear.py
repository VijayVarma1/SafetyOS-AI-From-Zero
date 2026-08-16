from tensor.tensor import Tensor
from nn.layers import Linear


def test_batch_linear_forward():
    layer = Linear(
        2,
        3,
    )

    x = Tensor([
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        [
            [5.0, 6.0],
            [7.0, 8.0],
        ],
    ])

    y = layer(x)

    assert y.shape == (
        2,
        2,
        3,
    )

    print(
        "Input shape:",
        x.shape,
    )

    print(
        "Output shape:",
        y.shape,
    )


def test_batch_linear_backward():
    layer = Linear(
        2,
        3,
    )

    x = Tensor([
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        [
            [5.0, 6.0],
            [7.0, 8.0],
        ],
    ], requires_grad=True)

    y = layer(x)

    loss = y.sum()

    loss.backward()

    assert x.grad is not None

    for parameter in layer.parameters():
        assert parameter.grad is not None

    print(
        "Input gradients: PASS"
    )

    print(
        "Parameter gradients: PASS"
    )


if __name__ == "__main__":
    test_batch_linear_forward()
    test_batch_linear_backward()

    print(
        "BATCHED LINEAR TESTS PASSED"
    )