from tokenizer.tokenizer import Tokenizer


def test_ascii_encoding():
    tokenizer = Tokenizer()

    tokens = tokenizer.encode("hello")

    assert tokens == [
        104,
        101,
        108,
        108,
        111,
    ]


def test_decode():
    tokenizer = Tokenizer()

    tokens = tokenizer.encode("SafetyOS")

    text = tokenizer.decode(tokens)

    assert text == "SafetyOS"


def test_unicode_roundtrip():
    tokenizer = Tokenizer()

    text = "Safety सुरक्षा"

    tokens = tokenizer.encode(text)

    decoded = tokenizer.decode(tokens)

    assert decoded == text


def test_special_tokens():
    tokenizer = Tokenizer()

    tokens = tokenizer.encode(
        "hello",
        add_bos=True,
        add_eos=True,
    )

    assert tokens[0] == Tokenizer.BOS
    assert tokens[-1] == Tokenizer.EOS

    assert tokenizer.decode(tokens) == "hello"


def test_vocab_size():
    tokenizer = Tokenizer()

    assert tokenizer.VOCAB_SIZE == 259


if __name__ == "__main__":
    test_ascii_encoding()
    test_decode()
    test_unicode_roundtrip()
    test_special_tokens()
    test_vocab_size()

    print("TOKENIZER TESTS PASSED")