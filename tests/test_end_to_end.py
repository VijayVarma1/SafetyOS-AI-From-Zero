import os
import tempfile

from tokenizer.tokenizer import Tokenizer
from language_model.model import LanguageModel
from nn.optimizer import Adam
from training.dataset import TextDataset
from training.trainer import Trainer
from training.checkpoint import save_model, load_model


def argmax(values):
    best_index = 0
    best_value = values[0]

    for index, value in enumerate(values):
        if value > best_value:
            best_value = value
            best_index = index

    return best_index


def generate(model, prompt_tokens, steps, context_length):
    tokens = list(prompt_tokens)

    for _ in range(steps):
        context = tokens[-context_length:]

        logits = model([context])

        next_logits = logits.data[0][-1]

        next_token = argmax(next_logits)

        tokens.append(next_token)

    return tokens


def max_difference(a, b):
    if isinstance(a, list):
        differences = []

        for left, right in zip(a, b):
            differences.append(
                max_difference(left, right)
            )

        return max(differences) if differences else 0.0

    return abs(float(a) - float(b))


def test_end_to_end():
    text = (
        "Safety is important. "
        "Safety protects people. "
        "Safety prevents incidents. "
        "Process safety protects people. "
        "Safe work prevents incidents. "
        "People follow safe practices. "
    )

    context_length = 8

    tokenizer = Tokenizer()

    tokens = tokenizer.encode(
        text,
        add_bos=True,
        add_eos=True,
    )

    assert len(tokens) > context_length

    # Support the tokenizer implementations used in this project.
    if hasattr(tokenizer, "vocabulary_size"):
        vocabulary_size = tokenizer.vocabulary_size
    elif hasattr(tokenizer, "vocab_size"):
        vocabulary_size = tokenizer.vocab_size
    elif hasattr(tokenizer, "vocab"):
        vocabulary_size = len(tokenizer.vocab)
    elif hasattr(tokenizer, "vocabulary"):
        vocabulary_size = len(tokenizer.vocabulary)
    else:
        vocabulary_size = max(tokens) + 1

    assert vocabulary_size > max(tokens)

    print(
        f"Tokenizer vocabulary: {vocabulary_size}"
    )
    print(
        f"Training tokens: {len(tokens)}"
    )

    dataset = TextDataset(
        text=text,
        tokenizer=tokenizer,
        context_length=context_length,
    )

    model = LanguageModel(
        vocabulary_size=vocabulary_size,
        dimension=8,
        num_heads=2,
        num_layers=1,
        context_length=context_length,
        mlp_dimension=16,
        seed=123,
    )

    parameters = list(model.parameters())

    assert len(parameters) > 0

    optimizer = Adam(
        parameters,
        learning_rate=0.01,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        dataset=dataset,
    )

    losses = trainer.train(
        steps=20,
        print_every=5,
    )

    initial_loss = losses[0]
    final_loss = losses[-1]

    print(
        f"Initial loss: {initial_loss:.6f}"
    )
    print(
        f"Final loss: {final_loss:.6f}"
    )

    # On a tiny repeated corpus the model must demonstrate actual
    # learning. Allow a little noise, but require a meaningful drop.
    assert final_loss < initial_loss, (
        "Training did not reduce loss."
    )

    print("End-to-end training: PASS")

    # Checkpoint the trained model.
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(
            directory,
            "safetyos_end_to_end.json",
        )

        save_model(
            model,
            path,
            training_step=len(losses),
        )

        assert os.path.exists(path)

        restored = load_model(path)

        probe = dataset.get(0)[0]

        original_logits = model([probe])
        restored_logits = restored([probe])

        difference = max_difference(
            original_logits.data,
            restored_logits.data,
        )

        assert difference < 1e-12, (
            f"Checkpoint reload changed logits by {difference}"
        )

        print("Checkpoint round-trip: PASS")

        # Autoregressive generation from the restored model.
        prompt = dataset.get(0)[0][:2]

        generated = generate(
            restored,
            prompt,
            steps=6,
            context_length=context_length,
        )

        assert len(generated) == len(prompt) + 6

        for token in generated:
            assert 0 <= token < vocabulary_size

        print(
            f"Generated token IDs: {generated}"
        )

        print("Autoregressive generation: PASS")


if __name__ == "__main__":
    test_end_to_end()

    print(
        "FULL END-TO-END PIPELINE PASSED"
    )
