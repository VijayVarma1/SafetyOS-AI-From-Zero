from tokenizer.bpe import BPETokenizer
from training.batch import BatchLoader


def test_batch_loader():
    tokenizer = BPETokenizer()

    corpus = (
        "Safety is important. "
        "Safety protects people. "
        "People follow safe practices. "
        "Safety prevents incidents."
    )

    tokenizer.train(
        corpus,
        vocabulary_size=320,
    )

    tokens = tokenizer.encode(corpus)

    loader = BatchLoader(
        tokens=tokens,
        context_length=8,
        batch_size=4,
    )

    inputs, targets = loader.batch(0)

    assert len(inputs) == 4
    assert len(targets) == 4

    assert len(inputs[0]) == 8
    assert len(targets[0]) == 8

    for x, y in zip(inputs, targets):
        assert y[:-1] == x[1:]

    print(
        "Token count:",
        len(tokens),
    )

    print(
        "Examples:",
        len(loader),
    )

    print(
        "Batch size:",
        len(inputs),
    )


if __name__ == "__main__":
    test_batch_loader()

    print(
        "BATCH LOADER TESTS PASSED"
    )