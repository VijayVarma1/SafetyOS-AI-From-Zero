from tensor.tensor import Tensor
from nn.layers import Linear


def close(a, b, tolerance=1e-4):
    return abs(a - b) <= tolerance


def flatten(data):
    if isinstance(data, list):
        result = []

        for item in data:
            result.extend(flatten(item))

        return result

    return [data]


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


def numerical_gradient_input(
        layer,
        x_data,
        indices,
        epsilon=1e-5,
):
    plus = Tensor(
        x_data,
        requires_grad=False
    )

    minus = Tensor(
        x_data,
        requires_grad=False
    )

    original = get_value(x_data, indices)

    set_value(
        plus.data,
        indices,
        original + epsilon
    )

    set_value(
        minus.data,
        indices,
        original - epsilon
    )

    loss_plus = layer(plus).sum().data
    loss_minus = layer(minus).sum().data

    return (
            loss_plus - loss_minus
    ) / (2.0 * epsilon)


def test_batch_linear_input_gradient():
    layer = Linear(
        2,
        3
    )

    x = Tensor(
        [
            [
                [0.2, -0.4],
                [0.7, 0.3],
            ],
            [
                [-0.5, 0.8],
                [0.1, -0.6],
            ],
        ],
        requires_grad=True
    )

    y = layer(x)

    assert y.shape == (
        2,
        2,
        3
    )

    loss = y.sum()

    loss.backward()

    assert x.grad is not None

    # Compare selected analytical gradients
    # against finite-difference gradients.
    test_indices = [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 0),
        (1, 1, 1),
    ]

    for indices in test_indices:

        numerical = numerical_gradient_input(
            layer,
            x.data,
            indices
        )

        analytical = get_value(
            x.grad,
            indices
        )

        assert close(
            analytical,
            numerical,
            tolerance=1e-3
        ), (
            f"Input gradient mismatch at "
            f"{indices}: "
            f"analytical={analytical}, "
            f"numerical={numerical}"
        )

    print(
        "Batched Linear input gradient check: PASS"
    )


def numerical_gradient_parameter(
        layer,
        parameter,
        indices,
        epsilon=1e-5,
):
    original = get_value(
        parameter.data,
        indices
    )

    set_value(
        parameter.data,
        indices,
        original + epsilon
    )

    plus_input = Tensor(
        [
            [
                [0.2, -0.4],
                [0.7, 0.3],
            ],
            [
                [-0.5, 0.8],
                [0.1, -0.6],
            ],
        ],
        requires_grad=False
    )

    loss_plus = layer(
        plus_input
    ).sum().data

    set_value(
        parameter.data,
        indices,
        original - epsilon
    )

    minus_input = Tensor(
        [
            [
                [0.2, -0.4],
                [0.7, 0.3],
            ],
            [
                [-0.5, 0.8],
                [0.1, -0.6],
            ],
        ],
        requires_grad=False
    )

    loss_minus = layer(
        minus_input
    ).sum().data

    set_value(
        parameter.data,
        indices,
        original
    )

    return (
            loss_plus - loss_minus
    ) / (2.0 * epsilon)


def test_batch_linear_parameter_gradients():
    layer = Linear(
        2,
        3
    )

    x = Tensor(
        [
            [
                [0.2, -0.4],
                [0.7, 0.3],
            ],
            [
                [-0.5, 0.8],
                [0.1, -0.6],
            ],
        ],
        requires_grad=True
    )

    y = layer(x)

    loss = y.sum()

    loss.backward()

    assert layer.weight.tensor.grad is not None
    assert layer.bias.tensor.grad is not None

    # ---------------------------------------------------------
    # Weight gradient checks
    # ---------------------------------------------------------

    weight_indices = [
        (0, 0),
        (0, 2),
        (1, 1),
    ]

    for indices in weight_indices:

        numerical = numerical_gradient_parameter(
            layer,
            layer.weight.tensor,
            indices
        )

        analytical = get_value(
            layer.weight.tensor.grad,
            indices
        )

        assert close(
            analytical,
            numerical,
            tolerance=1e-3
        ), (
            f"Weight gradient mismatch at "
            f"{indices}: "
            f"analytical={analytical}, "
            f"numerical={numerical}"
        )

    # ---------------------------------------------------------
    # Bias gradient checks
    # ---------------------------------------------------------

    bias_indices = [
        (0,),
        (1,),
        (2,),
    ]

    for indices in bias_indices:

        numerical = numerical_gradient_parameter(
            layer,
            layer.bias.tensor,
            indices
        )

        analytical = get_value(
            layer.bias.tensor.grad,
            indices
        )

        assert close(
            analytical,
            numerical,
            tolerance=1e-3
        ), (
            f"Bias gradient mismatch at "
            f"{indices}: "
            f"analytical={analytical}, "
            f"numerical={numerical}"
        )

    print(
        "Batched Linear parameter gradient check: PASS"
    )


def test_gradient_shapes():
    layer = Linear(
        2,
        3
    )

    x = Tensor(
        [
            [
                [0.2, -0.4],
                [0.7, 0.3],
            ],
            [
                [-0.5, 0.8],
                [0.1, -0.6],
            ],
        ],
        requires_grad=True
    )

    y = layer(x)

    loss = y.sum()

    loss.backward()

    assert x.grad is not None
    assert layer.weight.tensor.grad is not None
    assert layer.bias.tensor.grad is not None

    assert x.shape == (
        2,
        2,
        2
    )

    assert layer.weight.tensor.shape == (
        2,
        3
    )

    assert layer.bias.tensor.shape == (
        3,
    )

    assert len(x.grad) == 2
    assert len(x.grad[0]) == 2
    assert len(x.grad[0][0]) == 2

    assert len(layer.weight.tensor.grad) == 2
    assert len(layer.weight.tensor.grad[0]) == 3

    assert len(layer.bias.tensor.grad) == 3

    print(
        "Gradient shapes: PASS"
    )


if __name__ == "__main__":
    test_batch_linear_input_gradient()
    test_batch_linear_parameter_gradients()
    test_gradient_shapes()

    print(
        "BATCHED LINEAR NUMERICAL GRADIENT TESTS PASSED"
    )