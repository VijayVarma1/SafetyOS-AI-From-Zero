from tokenizer.bpe import BPETokenizer
from transformer.model import LanguageModel


def create_tokenizer():
    tokenizer = BPETokenizer()

    tokenizer.train(
        """
        Safety is important.
        Safety protects people.
        People follow safe practices.
        """,
        vocabulary_size=300,
    )

    return tokenizer


def test_bpe_model_forward():
    tokenizer = create_tokenizer()

    model = LanguageModel(
        vocabulary_size=tokenizer.vocabulary_size,
        embedding_size=16,
        heads=2,
        layers=2,
        context_length=32,
        hidden_size=32,
    )

    tokens = tokenizer.encode(
        "Safety"
    )

    logits = model(tokens)

    assert logits.shape == (
        len(tokens),
        tokenizer.vocabulary_size,
    )

    print(
        "Vocabulary:",
        tokenizer.vocabulary_size,
    )

    print(
        "Input tokens:",
        len(tokens),
    )

    print(
        "Logits shape:",
        logits.shape,
    )


def test_invalid_token():
    tokenizer = create_tokenizer()

    model = LanguageModel(
        vocabulary_size=tokenizer.vocabulary_size,
        embedding_size=8,
        heads=2,
        layers=1,
        context_length=16,
        hidden_size=16,
    )

    try:
        model([tokenizer.vocabulary_size + 1])

    except ValueError:
        return

    raise AssertionError(
        "Invalid token was not rejected."
    )


if __name__ == "__main__":
    test_bpe_model_forward()
    test_invalid_token()

    print(
        "BPE → LANGUAGE MODEL TESTS PASSED"
    )