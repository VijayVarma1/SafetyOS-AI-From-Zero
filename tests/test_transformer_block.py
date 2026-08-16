from tensor.tensor import Tensor
from transformer_block.block import TransformerBlock


def flatten(data):
    if isinstance(data, list):
        result = []

        for item in data:
            result.extend(flatten(item))

        return result

    return [data]


def is_finite(value):
    return value == value and abs(value) < float("inf")


def test_forward_shape():
    block = TransformerBlock(
        dimension=4,
        num_heads=2,
        mlp_dimension=8,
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

    y = block(x)

    assert y.shape == (2, 3, 4)

    print("Transformer block shape: PASS")


def test_forward_finite():
    block = TransformerBlock(
        dimension=4,
        num_heads=2,
        mlp_dimension=8,
        causal=True,
    )

    x = Tensor(
        [
            [
                [0.2, -0.4, 0.7, 0.3],
                [0.9, 0.1, -0.3, 0.5],
                [-0.5, 0.8, 0.2, -0.6],
            ],
        ],
        requires_grad=False,
    )

    y = block(x)

    values = flatten(y.data)

    assert len(values) == 12

    for value in values:
        assert is_finite(value)

    print("Transformer block finite output: PASS")


def test_backward():
    block = TransformerBlock(
        dimension=4,
        num_heads=2,
        mlp_dimension=8,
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

    y = block(x)

    loss = y.sum()

    loss.backward()

    assert x.grad is not None

    parameters = list(block.parameters())

    assert len(parameters) > 0

    for parameter in parameters:
        assert parameter.tensor is not None
        assert parameter.tensor.requires_grad
        assert parameter.tensor.grad is not None

    print("Transformer block backward: PASS")


def test_parameter_registration():
    block = TransformerBlock(
        dimension=4,
        num_heads=2,
        mlp_dimension=8,
        causal=True,
    )

    parameters = list(block.parameters())

    # Do not assume that register_parameter() creates attributes
    # with the registration names. The Module API's public contract
    # needed here is that trainable parameters are exposed through
    # parameters().
    assert len(parameters) > 0

    for parameter in parameters:
        assert parameter.tensor is not None
        assert parameter.tensor.requires_grad

    # Check that the actual trainable components exist on the block.
    assert block.norm1 is not None
    assert block.attention is not None
    assert block.norm2 is not None
    assert block.mlp_up is not None
    assert block.activation is not None
    assert block.mlp_down is not None

    # Verify the important subcomponents contain parameters.
    assert len(list(block.norm1.parameters())) > 0
    assert len(list(block.attention.parameters())) > 0
    assert len(list(block.norm2.parameters())) > 0
    assert len(list(block.mlp_up.parameters())) > 0
    assert len(list(block.mlp_down.parameters())) > 0

    print("Transformer block parameter registration: PASS")


if __name__ == "__main__":
    test_forward_shape()
    test_forward_finite()
    test_backward()
    test_parameter_registration()

    print("TRANSFORMER BLOCK TESTS PASSED")
