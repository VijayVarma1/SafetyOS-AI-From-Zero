from tensor.tensor import Tensor
from nn.layers import LayerNorm


def close(a, b, tolerance=1e-4):
    return abs(a - b) <= tolerance


def get_value(data, indices):
    value = data

    for index in indices:
        value = value[index]

    return value


def set_value(data, indices, value):
    target = data

    for index in indices[:-1]:
        target = target[index]

    target[indices[-1]] = value


def test_forward_shape():
    layer = LayerNorm(3)

    x = Tensor(
        [
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ],
            [
                [7.0, 8.0, 9.0],
                [10.0, 11.0, 12.0],
            ],
        ],
        requires_grad=True
    )

    y = layer(x)

    assert y.shape == (2, 2, 3)

    print("LayerNorm 3D shape: PASS")


def test_normalization():
    layer = LayerNorm(3)

    x = Tensor(
        [
            [1.0, 2.0, 3.0],
            [10.0, 20.0, 30.0],
        ],
        requires_grad=False
    )

    y = layer(x)

    for row in y.data:
        mean = sum(row) / len(row)

        assert abs(mean) < 1e-4

    print("LayerNorm normalization: PASS")


def test_parameter_initialization():
    layer = LayerNorm(4)

    assert layer.gamma.tensor.data == [
        1.0,
        1.0,
        1.0,
        1.0,
    ]

    assert layer.beta.tensor.data == [
        0.0,
        0.0,
        0.0,
        0.0,
    ]

    print("LayerNorm parameters: PASS")


def numerical_gradient_input(
    layer,
    x_data,
    indices,
    epsilon=1e-5,
):
    plus_data = [
        [
            list(row)
            for row in batch
        ]
        for batch in x_data
    ]

    minus_data = [
        [
            list(row)
            for row in batch
        ]
        for batch in x_data
    ]

    original = get_value(
        x_data,
        indices
    )

    set_value(
        plus_data,
        indices,
        original + epsilon
    )

    set_value(
        minus_data,
        indices,
        original - epsilon
    )

    plus = Tensor(
        plus_data,
        requires_grad=False
    )

    minus = Tensor(
        minus_data,
        requires_grad=False
    )

    loss_plus = layer(plus).sum().data
    loss_minus = layer(minus).sum().data

    return (
        loss_plus - loss_minus
    ) / (2.0 * epsilon)


def test_input_gradient():
    layer = LayerNorm(3)

    x_data = [
        [
            [0.2, -0.4, 0.7],
            [0.9, 0.1, -0.3],
        ],
        [
            [-0.5, 0.8, 0.2],
            [0.4, -0.6, 0.3],
        ],
    ]

    x = Tensor(
        x_data,
        requires_grad=True
    )

    y = layer(x)

    loss = y.sum()

    loss.backward()

    assert x.grad is not None

    indices_to_check = [
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 2),
        (1, 0, 1),
        (1, 1, 0),
    ]

    for indices in indices_to_check:
        numerical = numerical_gradient_input(
            layer,
            x_data,
            indices
        )

        analytical = get_value(
            x.grad,
            indices
        )

        assert close(
            analytical,
            numerical,
            tolerance=2e-3
        ), (
            f"Input gradient mismatch at {indices}: "
            f"analytical={analytical}, "
            f"numerical={numerical}"
        )

    print("LayerNorm input numerical gradient: PASS")


def test_parameter_gradients():
    layer = LayerNorm(3)

    x = Tensor(
        [
            [
                [0.2, -0.4, 0.7],
                [0.9, 0.1, -0.3],
            ],
            [
                [-0.5, 0.8, 0.2],
                [0.4, -0.6, 0.3],
            ],
        ],
        requires_grad=True
    )

    y = layer(x)

    loss = y.sum()

    loss.backward()

    assert layer.gamma.tensor.grad is not None
    assert layer.beta.tensor.grad is not None

    assert len(layer.gamma.tensor.grad) == 3
    assert len(layer.beta.tensor.grad) == 3

    # For loss=sum(output), beta gradient is exactly the
    # number of normalized rows for every feature.
    assert layer.beta.tensor.grad == [
        4.0,
        4.0,
        4.0,
    ]

    print("LayerNorm parameter gradients: PASS")


def test_rank_2_and_rank_3():
    layer2 = LayerNorm(3)

    x2 = Tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ],
        requires_grad=True
    )

    y2 = layer2(x2)

    assert y2.shape == (2, 3)

    y2.sum().backward()

    assert x2.grad is not None
    assert x2.grad == [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ] or all(
        abs(value) < 1e-3
        for row in x2.grad
        for value in row
    )

    layer3 = LayerNorm(3)

    x3 = Tensor(
        [
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ],
            [
                [7.0, 8.0, 9.0],
                [10.0, 11.0, 12.0],
            ],
        ],
        requires_grad=True
    )

    y3 = layer3(x3)

    assert y3.shape == (2, 2, 3)

    y3.sum().backward()

    assert x3.grad is not None

    print("LayerNorm rank-2/rank-3: PASS")


if __name__ == "__main__":
    test_forward_shape()
    test_normalization()
    test_parameter_initialization()
    test_input_gradient()
    test_parameter_gradients()
    test_rank_2_and_rank_3()

    print("LAYERNORM TESTS PASSED")
