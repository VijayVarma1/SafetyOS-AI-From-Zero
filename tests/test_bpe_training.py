from tokenizer.bpe import BPETokenizer
from transformer.model import LanguageModel
from nn.optimizer import Adam
from nn.loss import CrossEntropy


CORPUS = """
Safety is important.
Safety protects people.
People follow safe practices.
Safe practices reduce incidents.
Safety means preventing harm.
People learn from incidents.
Safety is everyone's responsibility.
"""


def test_bpe_training_path():
    # ---------------------------------------------------------
    # Train OUR tokenizer
    # ---------------------------------------------------------

    tokenizer = BPETokenizer()

    tokenizer.train(
        CORPUS,
        vocabulary_size=320,
    )

    print(
        "Tokenizer vocabulary:",
        tokenizer.vocabulary_size,
    )

    # ---------------------------------------------------------
    # Encode OUR corpus
    # ---------------------------------------------------------

    tokens = tokenizer.encode(
        CORPUS
    )

    assert len(tokens) > 2

    # ---------------------------------------------------------
    # Create OUR model using OUR vocabulary
    # ---------------------------------------------------------

    model = LanguageModel(
        vocabulary_size=tokenizer.vocabulary_size,
        embedding_size=16,
        heads=2,
        layers=1,
        context_length=32,
        hidden_size=32,
    )

    optimizer = Adam(
        model.parameters(),
        learning_rate=0.003,
    )

    # ---------------------------------------------------------
    # One causal language-model training example
    # ---------------------------------------------------------

    context_length = 32

    inputs = tokens[
             :context_length
             ]

    targets = tokens[
              1:context_length + 1
              ]

    logits = model(inputs)

    assert logits.shape == (
        len(inputs),
        tokenizer.vocabulary_size,
    )

    loss = CrossEntropy.forward(
        logits,
        targets,
    )

    print(
        "Initial loss:",
        loss.data,
    )

    loss.backward()

    gradient_count = 0

    for parameter in model.parameters():
        if parameter.grad is not None:
            gradient_count += 1

    assert gradient_count > 0

    optimizer.step()

    print(
        "Parameters with gradients:",
        gradient_count,
    )

    print(
        "BPE → MODEL → LOSS → BACKWARD → ADAM PASSED"
    )


if __name__ == "__main__":
    test_bpe_training_path()