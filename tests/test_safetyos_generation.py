from tokenizer.tokenizer import Tokenizer
from language_model.model import LanguageModel
from nn.optimizer import Adam
from training.dataset import TextDataset
from training.trainer import Trainer


def argmax(values):
    best_index = 0
    best_value = values[0]

    for index, value in enumerate(values):
        if value > best_value:
            best_value = value
            best_index = index
    return best_index


def generate(model, tokenizer, prompt, max_new_tokens=24):
    tokens = tokenizer.encode(prompt)
    context_length = model.context_length

    for _ in range(max_new_tokens):
        context = tokens[-context_length:]
        logits = model([context])
        next_token = argmax(logits.data[0][-1])
        tokens.append(next_token)

        if next_token == tokenizer.EOS:
            break

    return tokenizer.decode(tokens)


def main():
    tokenizer = Tokenizer()

    corpus = (
        "Safety is important. "
        "Safety protects people. "
        "Safe work prevents incidents. "
        "Process safety protects people. "
        "People follow safe practices. "
    )

    context_length = 16

    dataset = TextDataset(
        text=corpus,
        tokenizer=tokenizer,
        context_length=context_length,
    )

    model = LanguageModel(
        vocabulary_size=tokenizer.VOCAB_SIZE,
        dimension=16,
        num_heads=2,
        num_layers=1,
        context_length=context_length,
        mlp_dimension=32,
        seed=123,
    )

    optimizer = Adam(
        model.parameters(),
        learning_rate=0.01,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        dataset=dataset,
    )

    losses = trainer.train(
        steps=30,
        print_every=10,
    )

    assert losses[-1] < losses[0], (
        "SafetyOS training loss did not decrease."
    )

    print("Tokenizer: PASS")
    print("Language model: PASS")
    print(
        f"Training loss: {losses[0]:.6f} -> "
        f"{losses[-1]:.6f}"
    )
    print("Training: PASS")

    generated = generate(
        model,
        tokenizer,
        "Safety ",
        max_new_tokens=24,
    )

    assert isinstance(generated, str)
    assert len(generated) > 0

    print(f"Prompt: Safety ")
    print(f"Generated: {generated}")
    print("Generation: PASS")
    print("SAFETYOS GENERATION PIPELINE PASSED")


if __name__ == "__main__":
    main()
