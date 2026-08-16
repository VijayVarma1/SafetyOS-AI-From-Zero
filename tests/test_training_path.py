from transformer.model import LanguageModel
from nn.loss import CrossEntropy


def test_complete_gradient_path():
    model = LanguageModel(
        vocabulary_size=50,
        embedding_size=8,
        heads=2,
        layers=1,
        context_length=8,
        hidden_size=16,
    )

    tokens = [1, 2, 3, 4]

    targets = [2, 3, 4, 5]

    logits = model(tokens)

    loss = CrossEntropy.forward(
        logits,
        targets,
    )

    assert loss.requires_grad

    loss.backward()

    gradients_found = 0

    for parameter in model.parameters():
        if parameter.grad is not None:
            gradients_found += 1

    assert gradients_found > 0

    print(
        "Parameters with gradients:",
        gradients_found,
    )

    print(
        "Loss:",
        loss.data,
    )


if __name__ == "__main__":
    test_complete_gradient_path()

    print(
        "COMPLETE TRAINING PATH PASSED"
    )