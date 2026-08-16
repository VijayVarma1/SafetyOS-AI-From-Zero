from tensor.tensor import Tensor
from language_model.model import LanguageModel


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
    model = LanguageModel(
        vocabulary_size=32,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=8,
        mlp_dimension=16,
        seed=7,
    )

    token_ids = [
        [1, 4, 7, 2],
        [3, 5, 6, 8],
    ]

    logits = model(token_ids)

    assert logits.shape == (2, 4, 32)

    print("Language model forward shape: PASS")


def test_forward_finite():
    model = LanguageModel(
        vocabulary_size=32,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=8,
        mlp_dimension=16,
        seed=7,
    )

    token_ids = [
        [1, 4, 7, 2],
        [3, 5, 6, 8],
    ]

    logits = model(token_ids)

    values = flatten(logits.data)

    assert len(values) == 2 * 4 * 32

    for value in values:
        assert is_finite(value)

    print("Language model finite output: PASS")


def test_backward():
    model = LanguageModel(
        vocabulary_size=32,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=8,
        mlp_dimension=16,
        seed=7,
    )

    token_ids = [
        [1, 4, 7, 2],
        [3, 5, 6, 8],
    ]

    logits = model(token_ids)

    loss = logits.sum()

    loss.backward()

    parameters = list(model.parameters())

    assert len(parameters) > 0

    for parameter in parameters:
        assert parameter.tensor is not None
        assert parameter.tensor.requires_grad
        assert parameter.tensor.grad is not None

    print("Language model backward: PASS")


def test_configuration():
    model = LanguageModel(
        vocabulary_size=32,
        dimension=8,
        num_heads=2,
        num_layers=2,
        context_length=16,
        mlp_dimension=32,
        seed=7,
    )

    config = model.configuration()

    assert config["architecture"] == (
        "SafetyOSZeroCausalTransformer"
    )

    assert config["vocabulary_size"] == 32
    assert config["dimension"] == 8
    assert config["num_heads"] == 2
    assert config["num_layers"] == 2
    assert config["context_length"] == 16
    assert config["mlp_dimension"] == 32

    print("Language model configuration: PASS")


def test_context_limit():
    model = LanguageModel(
        vocabulary_size=16,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=4,
        mlp_dimension=16,
        seed=7,
    )

    token_ids = [[1, 2, 3, 4, 5]]

    try:
        model(token_ids)
    except ValueError:
        print("Language model context limit: PASS")
        return

    raise AssertionError(
        "Expected ValueError when sequence exceeds context."
    )


if __name__ == "__main__":
    test_forward_shape()
    test_forward_finite()
    test_backward()
    test_configuration()
    test_context_limit()

    print("LANGUAGE MODEL TESTS PASSED")
