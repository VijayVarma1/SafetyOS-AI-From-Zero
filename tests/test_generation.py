import os
import tempfile

from tokenizer.tokenizer import Tokenizer
from transformer.model import LanguageModel
from training.checkpoint import (
    save_model,
    load_model,
)
from generation import generate


def create_model():
    return LanguageModel(
        vocabulary_size=Tokenizer.VOCAB_SIZE,
        embedding_size=8,
        heads=2,
        layers=1,
        context_length=16,
        hidden_size=16,
    )


def test_generation():
    tokenizer = Tokenizer()

    model = create_model()

    text = generate(
        model=model,
        tokenizer=tokenizer,
        prompt="Safety",
        max_new_tokens=8,
    )

    assert isinstance(text, str)

    assert text.startswith("Safety")

    print(
        "Generated:",
        repr(text),
    )


def test_native_model_format():
    model = create_model()

    path = os.path.join(
        tempfile.gettempdir(),
        "safetyos_zero_model.json",
    )

    save_model(
        model,
        path,
        training_step=123,
    )

    assert os.path.exists(path)

    loaded = load_model(path)

    original = model.parameters()
    restored = loaded.parameters()

    assert len(original) == len(restored)

    for first, second in zip(
            original,
            restored,
    ):
        assert first.data == second.data

    os.remove(path)


if __name__ == "__main__":
    test_generation()
    test_native_model_format()

    print(
        "GENERATION + NATIVE MODEL TESTS PASSED"
    )