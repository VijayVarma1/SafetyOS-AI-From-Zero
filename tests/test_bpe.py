import os
import tempfile

from tokenizer.bpe import BPETokenizer


def test_bpe_training():
    tokenizer = BPETokenizer()

    corpus = (
        "Safety Safety Safety "
        "Safety incident incident "
        "incident safety safety"
    )

    tokenizer.train(
        corpus,
        vocabulary_size=270,
    )

    assert tokenizer.vocabulary_size == 270

    tokens = tokenizer.encode(corpus)

    decoded = tokenizer.decode(tokens)

    assert decoded == corpus

    print(
        "BPE vocabulary:",
        tokenizer.vocabulary_size,
    )

    print(
        "Token count:",
        len(tokens),
    )


def test_special_tokens():
    tokenizer = BPETokenizer()

    tokenizer.train(
        "Safety Safety Safety",
        vocabulary_size=270,
    )

    tokens = tokenizer.encode(
        "Safety",
        add_bos=True,
        add_eos=True,
    )

    assert tokens[0] == tokenizer.BOS
    assert tokens[-1] == tokenizer.EOS

    assert tokenizer.decode(tokens) == "Safety"


def test_save_load():
    tokenizer = BPETokenizer()

    corpus = (
        "Safety is important. "
        "Safety protects people."
    )

    tokenizer.train(
        corpus,
        vocabulary_size=280,
    )

    original_tokens = tokenizer.encode(
        corpus
    )

    path = os.path.join(
        tempfile.gettempdir(),
        "safetyos_bpe_test.json",
    )

    tokenizer.save(path)

    loaded = BPETokenizer.load(path)

    loaded_tokens = loaded.encode(
        corpus
    )

    assert loaded_tokens == original_tokens

    assert (
            loaded.decode(loaded_tokens)
            == corpus
    )

    os.remove(path)


if __name__ == "__main__":
    test_bpe_training()
    test_special_tokens()
    test_save_load()

    print(
        "BPE TOKENIZER V2 TESTS PASSED"
    )