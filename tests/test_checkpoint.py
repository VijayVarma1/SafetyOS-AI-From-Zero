import json
import os
import tempfile

from language_model.model import LanguageModel
from training.checkpoint import (
    FORMAT,
    save_model,
    load_model,
    save_checkpoint,
    load_checkpoint,
)


def flatten(data):
    if isinstance(data, list):
        result = []

        for item in data:
            result.extend(flatten(item))

        return result

    return [data]


def max_difference(a, b):
    values_a = flatten(a)
    values_b = flatten(b)

    assert len(values_a) == len(values_b)

    return max(
        abs(x - y)
        for x, y in zip(values_a, values_b)
    ) if values_a else 0.0


def test_save_and_load_model():
    model = LanguageModel(
        vocabulary_size=32,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=8,
        mlp_dimension=16,
        seed=11,
    )

    token_ids = [
        [1, 4, 7, 2],
        [3, 5, 6, 8],
    ]

    original_logits = model(token_ids)

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(
            directory,
            "safetyos_checkpoint.json",
        )

        save_model(
            model,
            path,
            training_step=42,
        )

        assert os.path.exists(path)

        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            artifact = json.load(file)

        assert artifact["format"] == FORMAT
        assert artifact["training"]["step"] == 42
        assert artifact["architecture"]["vocabulary_size"] == 32
        assert artifact["architecture"]["dimension"] == 8
        assert len(artifact["parameters"]) > 0

        loaded = load_model(path)

        loaded_logits = loaded(token_ids)

        difference = max_difference(
            original_logits.data,
            loaded_logits.data,
        )

        assert difference < 1e-12, (
            f"Reloaded model differs by {difference}"
        )

    print("Model save/load: PASS")


def test_checkpoint_in_place_load():
    source = LanguageModel(
        vocabulary_size=24,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=8,
        mlp_dimension=16,
        seed=17,
    )

    target = LanguageModel(
        vocabulary_size=24,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=8,
        mlp_dimension=16,
        seed=99,
    )

    token_ids = [
        [1, 2, 3, 4],
    ]

    source_logits = source(token_ids)

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(
            directory,
            "checkpoint.json",
        )

        save_checkpoint(
            source,
            path,
            training_step=7,
        )

        load_checkpoint(
            target,
            path,
        )

    target_logits = target(token_ids)

    difference = max_difference(
        source_logits.data,
        target_logits.data,
    )

    assert difference < 1e-12, (
        f"In-place checkpoint load differs by {difference}"
    )

    print("Checkpoint in-place load: PASS")


def test_parameter_shapes():
    model = LanguageModel(
        vocabulary_size=16,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=8,
        mlp_dimension=16,
        seed=5,
    )

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(
            directory,
            "shapes.json",
        )

        save_model(model, path)

        loaded = load_model(path)

        source = list(model.parameters())
        restored = list(loaded.parameters())

        assert len(source) == len(restored)

        for left, right in zip(source, restored):
            assert left.tensor.shape == right.tensor.shape

    print("Checkpoint parameter shapes: PASS")


if __name__ == "__main__":
    test_save_and_load_model()
    test_checkpoint_in_place_load()
    test_parameter_shapes()

    print("CHECKPOINT TESTS PASSED")
